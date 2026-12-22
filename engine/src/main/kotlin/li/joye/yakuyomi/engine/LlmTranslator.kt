package li.joye.yakuyomi.engine

import android.util.Log
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.delay
import kotlinx.coroutines.withContext
import kotlin.math.ceil
import kotlin.math.max
import li.joye.yakuyomi.engine.promptoptions.UNSUPPORTED
import li.joye.yakuyomi.engine.promptoptions.fromTranslator
import okhttp3.HttpUrl.Companion.toHttpUrlOrNull
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody
import okio.BufferedSink
import okio.ByteString
import okio.ByteString.Companion.encodeUtf8
import org.json.JSONArray
import org.json.JSONException
import org.json.JSONObject
import org.json.JSONTokener
import java.util.Locale
import java.util.concurrent.TimeUnit

/** The engine owns page retries. OkHttp must not independently resend a submitted translation. */
class TranslationPostBody internal constructor(val bytes: ByteString) : RequestBody() {
    override fun contentType() = "application/json; charset=utf-8".toMediaType()
    override fun contentLength() = bytes.size.toLong()
    override fun isOneShot() = true
    override fun writeTo(sink: BufferedSink) {
        sink.write(bytes)
    }
}

/** LLM 一次請求的 token 用量（OpenAI 相容 `usage`）。供統計：成本/用量只記 token，不計價。 */
data class Usage(val promptTokens: Int, val completionTokens: Int)

/**
 * 雲端 LLM 翻譯（OpenAI 相容）。參數見 [TranslatorConfig]（provider/model/base/lang/temp 皆可設定）。
 *
 * Region-aware prompt with JSON-escaped OCR input; output keeps the upstream <|i|> marker protocol.
 * Optional few-shot examples are validated and converted to the same input format.
 *   **語言對不寫死**：toLangName/fromLangName/sample* 全可設定（來源也可換 OCR 模型＝BYOM）。
 *   Invalid responses return an error for the entire batch; Pipeline preserves the source page for retry.
 *   Successful translations pass through optional [postProcess].
 * 此類只管「一頁」；跨頁批次與並發是呼叫端的事（fork 的 PageTranslator 以 Semaphore(pipelineDepth) 負責）。
 * cfg.batchSize / batchConcurrent 在引擎端**無消費者**、只是上游 config schema 的鏡射，見 [TranslatorConfig]。
 */
class LlmTranslator(
    private val apiKey: String,
    private val cfg: TranslatorConfig = TranslatorConfig(),
    private val postProcess: ((String) -> String)? = null,
) : PromptOptionsTranslator, AutoCloseable {

    // An arbitrary postProcess lambda cannot be identified safely from its class or toString().
    override val translationContext: TranslationContext? =
        if (postProcess == null) TranslationContext.fromTranslator(cfg) else null

    override fun contextForOptions(options: TranslationPromptOptions): TranslationContext? =
        when {
            options.isEmpty() -> translationContext
            postProcess == null -> TranslationContext.fromTranslator(cfg, options)
            else -> null
        }

    private val anyThinking = cfg.thinking || cfg.fallback?.thinking == true

    private val client = OkHttpClient.Builder()
        .addNetworkInterceptor { chain -> chain.proceed(chain.request()).withBounded503RetryAfter() }
        .connectTimeout(30, TimeUnit.SECONDS)
        .readTimeout(if (anyThinking) 300L else 120L, TimeUnit.SECONDS)
        .callTimeout(if (anyThinking) 330L else 150L, TimeUnit.SECONDS)
        .followRedirects(false)
        .followSslRedirects(false)
        .build()

    // newBuilder observers may share these resources; unrelated injected transports are not owned.
    private val ownedDispatcher = client.dispatcher
    private val ownedConnectionPool = client.connectionPool
    private val requestLifetime = OwnedCallLifetime(
        transportIsIdle = {
            // After the last logical lease no new call can enqueue. Check the queue first so an
            // existing queued-to-running transition cannot look idle between the two snapshots.
            ownedDispatcher.queuedCallsCount() == 0 && ownedDispatcher.runningCallsCount() == 0
        },
        releaseResources = ::releaseOwnedClient,
    )
    private val transportIdleCallback = Runnable { requestLifetime.transportBecameIdle() }

    init {
        ownedDispatcher.idleCallback = transportIdleCallback
    }

    @Volatile
    private var fallbackApiKey: String? = null

    internal fun setFallbackApiKey(key: String?) {
        fallbackApiKey = key
    }

    /** Reject new calls, let existing page requests finish, then release this client's resources. */
    override fun close() = requestLifetime.close()

    private fun releaseOwnedClient() {
        try {
            ownedConnectionPool.evictAll()
        } finally {
            try {
                // Graceful shutdown never interrupts a callback finishing on an OkHttp worker.
                ownedDispatcher.executorService.shutdown()
            } finally {
                if (ownedDispatcher.idleCallback === transportIdleCallback) ownedDispatcher.idleCallback = null
            }
        }
    }

    /**
     * 翻譯一頁的完整結果（含診斷 metadata）。**per-call** 回傳（非共享欄位）→ 跨頁併發時各頁拿自己的
     * usage/error/raw、互不覆蓋（見 [translateDetailed]）。
     */
    data class TranslateResult @JvmOverloads constructor(
        val translations: List<String>,
        val usage: Usage? = null,
        /** Non-null for transport, completion, or exact-ID validation failure. */
        val error: String? = null,
        /** 原始回應前段（診斷用）。 */
        val raw: String? = null,
        /** Safe request/protocol metadata for this call only. */
        val failure: ProcessingFailure? = null,
    )

    // —— 以下三個單值欄位只供**單執行緒**呼叫端（如 sandbox 診斷）用。★跨頁併發下會被別頁覆蓋 → race，
    //    併發路徑（[Pipeline]）**不讀這些**、改用 [translateDetailed] 的 per-call 回傳。 ——

    /** 最近一次失敗原因（診斷用；成功為 null）。★併發下會 race，見上。 */
    var lastError: String? = null
        private set

    /** 最近一次原始回應前段（診斷用）。★併發下會 race，見上。 */
    var lastRaw: String? = null
        private set

    /**
     * 翻譯一頁的所有 query → **per-call** [TranslateResult]（translations + usage + error + raw）。
     * 全程走區域變數、**不寫任何實例欄位** → 多頁併發呼叫互不干擾（跨頁流水線安全）。[Pipeline] 走這條。
     */
    internal fun canStartRequest(options: TranslationPromptOptions = TranslationPromptOptions.EMPTY): Boolean {
        if (!options.isEmpty() && postProcess != null) return false
        if (requestLifetime.isClosed) return false
        return runCatching {
            LlmProviders.validateLlmEndpointUrl(cfg.apiBase, cfg.provider, apiKey.isNotBlank())
        }.isSuccess
    }

    suspend fun translateDetailed(queries: List<String>): TranslateResult =
        translateDetailedWithReadings(queries, TranslationPromptOptions.EMPTY, emptyList())

    suspend fun translateDetailedWithOptions(
        queries: List<String>,
        options: TranslationPromptOptions,
    ): TranslateResult = translateDetailedWithReadings(queries, options, emptyList())

    internal suspend fun translateDetailedWithReadings(
        queries: List<String>,
        options: TranslationPromptOptions = TranslationPromptOptions.EMPTY,
        readingsByRegion: List<List<String>> = emptyList(),
    ): TranslateResult {
        if (!options.isEmpty() &&
            postProcess != null
        ) {
            return TranslateResult(queries, error = UNSUPPORTED)
        }
        if (queries.isEmpty()) return TranslateResult(emptyList())
        return try {
            val lease = checkNotNull(requestLifetime.begin()) { "Translation client is closed" }
            lease.use {
                val chunks = planTranslationChunks(queries)
                if (chunks.size == 1) {
                    val messages = buildMessages(queries, options, readingsByRegion)
                    val (raw, usage) = executeWithRetryAndFallback { ctx ->
                        requestOnce(
                            ctx.endpoint,
                            messages,
                            ctx.model,
                            if (ctx.seed > 0) ctx.params + ("seed" to ctx.seed) else ctx.params,
                            ctx.key,
                        )
                    }
                    val translations = parseClassifiedTranslations(
                        raw = raw,
                        count = queries.size,
                        postProcess = postProcess,
                        sources = queries,
                        targetLangName = cfg.toLangName,
                    )
                    TranslateResult(translations, usage, null, if (options.isEmpty()) raw.take(220) else null)
                } else {
                    val results = coroutineScope {
                        chunks.map { range ->
                            async {
                                val subQ = queries.subList(range.first, range.last + 1)
                                val subR = if (readingsByRegion.size == queries.size) {
                                    readingsByRegion.subList(range.first, range.last + 1)
                                } else {
                                    emptyList()
                                }
                                val messages = buildMessages(subQ, options, subR)
                                val (raw, usage) = executeWithRetryAndFallback { ctx ->
                                    requestOnce(
                                        ctx.endpoint,
                                        messages,
                                        ctx.model,
                                        if (ctx.seed > 0) ctx.params + ("seed" to ctx.seed) else ctx.params,
                                        ctx.key,
                                    )
                                }
                                val translations = parseClassifiedTranslations(
                                    raw = raw,
                                    count = subQ.size,
                                    postProcess = postProcess,
                                    sources = subQ,
                                    targetLangName = cfg.toLangName,
                                )
                                translations to usage
                            }
                        }.awaitAll()
                    }
                    val merged = ArrayList<String>(queries.size)
                    var pTok = 0
                    var cTok = 0
                    var anyUsage = false
                    for ((tr, u) in results) {
                        merged.addAll(tr)
                        if (u != null) {
                            anyUsage = true
                            pTok += u.promptTokens
                            cTok += u.completionTokens
                        }
                    }
                    TranslateResult(merged, if (anyUsage) Usage(pTok, cTok) else null, null, null)
                }
            }
        } catch (cancelled: CancellationException) {
            throw cancelled
        } catch (t: Exception) {
            // Provider error bodies and parser exceptions can reflect credentials or OCR text.
            val error = safeHttpError(translationFailureCause(t))
            runCatching { Log.e(TAG, "Translation failed; source retained: $error") }
            TranslateResult(queries, null, error, null, translationFailure(t))
        }
    }

    /** Aidoku V2 structured JSON page translation with chunking, seed retries, and optional fallback model. */
    internal suspend fun translateAidokuPage(
        segments: List<AidokuSegmentInput>,
        sourceLanguage: String = cfg.fromLangName,
        targetLanguage: String = cfg.toLangName,
        imageBase64Jpeg: String? = null,
        glossaryText: String? = null,
        filtersSFX: Boolean = true,
        filtersBackground: Boolean = true,
        collectsTerms: Boolean = false,
        customInstructions: String = AidokuTranslationProtocol.DEFAULT_INSTRUCTIONS,
        glossary: AidokuGlossary? = null,
        manualGlossary: Map<String, String> = emptyMap(),
    ): AidokuPageTranslateResult {
        if (segments.isEmpty()) return AidokuPageTranslateResult(emptyList())
        return try {
            val lease = checkNotNull(requestLifetime.begin()) { "Translation client is closed" }
            lease.use {
                val chunks = planTranslationChunks(segments.map { it.text })
                val results = coroutineScope {
                    chunks.map { range ->
                        async {
                            val sub = segments.subList(range.first, range.last + 1)
                            val expectedIds = sub.map { it.id }
                            val chunkGlossaryText = buildChunkGlossaryText(
                                chunkTexts = sub.map { it.text },
                                glossary = glossary,
                                manualGlossary = manualGlossary,
                                fallbackGlossaryText = glossaryText,
                            )
                            executeWithRetryAndFallback(aidokuMode = true) { ctx ->
                                val providerId = ctx.endpoint.host.lowercase(Locale.ROOT).let {
                                    if (it == "api.openai.com") "openai" else ctx.provider
                                }
                                val json = AidokuTranslationProtocol.buildRequestJson(
                                    model = ctx.model,
                                    provider = providerId,
                                    apiProtocol = ctx.apiProtocol,
                                    sourceLanguage = sourceLanguage,
                                    targetLanguage = targetLanguage,
                                    segments = sub,
                                    temperature = ctx.temperature,
                                    thinking = ctx.thinking,
                                    samplingSeed = ctx.seed,
                                    imageBase64Jpeg = imageBase64Jpeg,
                                    filtersSFX = filtersSFX,
                                    filtersBackground = filtersBackground,
                                    collectsTerms = collectsTerms,
                                    glossaryText = chunkGlossaryText,
                                    customInstructions = customInstructions,
                                    omitReasoning = ctx.omitReasoning,
                                )
                                val req = Request.Builder()
                                    .url(ctx.endpoint)
                                    .apply { if (ctx.key.isNotBlank()) header("Authorization", "Bearer ${ctx.key}") }
                                    .post(TranslationPostBody(json.encodeUtf8()))
                                    .build()
                                val raw = client.executeBounded(req)
                                val parsed = AidokuTranslationProtocol.parseResponse(
                                    responseBody = raw,
                                    apiProtocol = ctx.apiProtocol,
                                    expectedSegmentIds = expectedIds,
                                    classifiesRole = filtersSFX || filtersBackground,
                                    collectsTerms = collectsTerms,
                                )
                                parsed to parsed.usage
                            }.first
                        }
                    }.awaitAll()
                }
                val mergedSegs = ArrayList<AidokuTranslatedSegment>(segments.size)
                val mergedTerms = ArrayList<AidokuTerm>()
                var pTok = 0
                var cTok = 0
                var anyUsage = false
                for (r in results) {
                    mergedSegs.addAll(r.translations)
                    mergedTerms.addAll(r.terms)
                    r.usage?.let {
                        anyUsage = true
                        pTok += it.promptTokens
                        cTok += it.completionTokens
                    }
                }
                AidokuPageTranslateResult(
                    translations = mergedSegs,
                    terms = mergedTerms,
                    usage = if (anyUsage) Usage(pTok, cTok) else null,
                )
            }
        } catch (cancelled: CancellationException) {
            throw cancelled
        } catch (t: Exception) {
            val error = safeHttpError(translationFailureCause(t))
            runCatching { Log.e(TAG, "Aidoku translation failed; source retained: $error") }
            AidokuPageTranslateResult(
                translations = emptyList(),
                error = error,
                failure = translationFailure(t),
            )
        }
    }

    /**
     * [Translator] 介面實作：委派 [translateDetailed]，並把 metadata 回填單值診斷欄位（**單執行緒**呼叫端用）。
     * 併發路徑請直接呼叫 [translateDetailed] 拿 per-call 結果，別讀 [lastError]/[lastRaw]/[lastUsage]（會 race）。
     */
    override suspend fun translate(queries: List<String>): List<String> =
        translateWithOptions(queries, TranslationPromptOptions.EMPTY)

    override suspend fun translateWithOptions(queries: List<String>, options: TranslationPromptOptions): List<String> {
        val r = translateDetailedWithOptions(queries, options)
        lastRaw = r.raw
        lastError = r.error
        if (!options.isEmpty() && r.error != null) error(r.error)
        return r.translations
    }

    private fun buildMessages(
        queries: List<String>,
        options: TranslationPromptOptions,
        readingsByRegion: List<List<String>> = emptyList(),
    ): List<TranslationPrompt.Message> = TranslationPrompt.messages(queries, cfg, options, readingsByRegion)

    /**
     * Pure-Kotlin OpenAI-compatible request serializer (String / Boolean / Number / nested Map),
     * keeping wire request construction independent of Android org.json stubs for JVM testing.
     */
    private fun encodeRequestJson(
        model: String,
        messages: List<TranslationPrompt.Message>,
        params: Map<String, Any>,
    ): String = buildString {
        append('{')
        append("\"model\":")
        appendJsonString(model)
        append(",\"messages\":[")
        messages.forEachIndexed { index, message ->
            if (index > 0) append(',')
            append("{\"role\":")
            appendJsonString(message.role)
            append(",\"content\":")
            appendJsonString(message.content)
            append('}')
        }
        append("],\"stream\":false")
        params.forEach { (k, v) ->
            append(',')
            appendJsonString(k)
            append(':')
            appendJsonValue(v)
        }
        append('}')
    }

    private fun StringBuilder.appendJsonValue(value: Any) {
        when (value) {
            is String -> appendJsonString(value)
            is Boolean -> append(value)
            is Double -> {
                require(value.isFinite()) { "Non-finite JSON number" }
                append(value)
            }
            is Float -> {
                require(value.isFinite()) { "Non-finite JSON number" }
                append(value)
            }
            is Number -> append(value)
            is Map<*, *> -> {
                append('{')
                var first = true
                value.forEach { (k, v) ->
                    if (k != null && v != null) {
                        if (!first) append(',')
                        first = false
                        appendJsonString(k.toString())
                        append(':')
                        appendJsonValue(v)
                    }
                }
                append('}')
            }
            else -> appendJsonString(value.toString())
        }
    }

    private fun StringBuilder.appendJsonString(text: String) {
        append('"')
        var i = 0
        while (i < text.length) {
            val c = text[i]
            when {
                c == '"' -> append("\\\"")
                c == '\\' -> append("\\\\")
                c == '\b' -> append("\\b")
                c == '\u000C' -> append("\\f")
                c == '\n' -> append("\\n")
                c == '\r' -> append("\\r")
                c == '\t' -> append("\\t")
                c < ' ' -> append("\\u").append(c.code.toString(16).padStart(4, '0'))
                c.isHighSurrogate() && i + 1 < text.length && text[i + 1].isLowSurrogate() -> {
                    append(c)
                    append(text[i + 1])
                    i += 2
                    continue
                }
                c.isSurrogate() -> append("\\u").append(c.code.toString(16).padStart(4, '0'))
                else -> append(c)
            }
            i++
        }
        append('"')
    }

    /**
     * 回傳 (回應內容, token 用量)——per-call、不寫實例欄位（跨頁併發安全）。usage 缺欄/代理不回＝null。
     *
     * **思考參數自癒**（2026-09-04）：各家的「關思考」欄位與可用值改版頻繁（DeepSeek 退役 model、
     * Gemini 2.0 停役、Groq 停役、Gemini「thinking level MINIMAL 不支援」＝半年內第四次），
     * [LlmProviders.PARAM_RULES] 這種靜態表永遠追不上 ⇒ 收到 400 且 error body 指向思考參數時，
     * **脫掉思考參數重送一次**。代價＝該次請求用該模型的預設思考行為（可能較慢/較貴），
     * 但「能翻」遠優於「整章 400」。純參數協商、不改語意；只重試一次、避免無限退讓。
     */
    private data class AttemptContext(
        val endpoint: okhttp3.HttpUrl,
        val provider: String,
        val model: String,
        val key: String,
        val params: Map<String, Any>,
        val seed: Int,
        val temperature: Double,
        val thinking: Boolean,
        val apiProtocol: String,
        val omitReasoning: Boolean = false,
    )

    private suspend fun <T> executeWithRetryAndFallback(
        aidokuMode: Boolean = false,
        call: suspend (AttemptContext) -> Pair<T, Usage?>,
    ): Pair<T, Usage?> {
        val primaryUrl = LlmProviders.validateLlmEndpointUrl(cfg.apiBase, cfg.provider, apiKey.isNotBlank())
        val primaryModel = LlmProviders.migrateModel(cfg.provider, cfg.model).trim()
        val primaryProtocol = cfg.apiProtocol.ifBlank { "chat_completions" }
        val fb = cfg.fallback
        if (!aidokuMode && cfg.retryCount <= 0 && fb == null) {
            return withTranslationRequestFailure {
                val key = "${primaryUrl.scheme}://${primaryUrl.host}:${primaryUrl.port}${primaryUrl.encodedPath}|${cfg.provider}|$primaryModel|${cfg.thinking}"
                var params = LlmProviders.requestParams(cfg.provider, primaryModel, cfg.thinking, cfg.temperature)
                if (isThinkingRejected(key)) params = params - THINKING_KEYS
                var triedWithoutThinking = false
                val result = retryTransientTranslationRequest {
                    try {
                        call(
                            AttemptContext(
                                endpoint = primaryUrl,
                                provider = cfg.provider,
                                model = primaryModel,
                                key = apiKey,
                                params = params,
                                seed = 0,
                                temperature = cfg.temperature,
                                thinking = cfg.thinking,
                                apiProtocol = primaryProtocol,
                            ),
                        )
                    } catch (e: HttpStatusFailure) {
                        if (!e.thinkingRejected || params.keys.none { it in THINKING_KEYS }) throw e
                        params = params - THINKING_KEYS
                        triedWithoutThinking = true
                        runCatching { Log.w(TAG, "Thinking parameter rejected; retrying without it") }
                        call(
                            AttemptContext(
                                endpoint = primaryUrl,
                                provider = cfg.provider,
                                model = primaryModel,
                                key = apiKey,
                                params = params,
                                seed = 0,
                                temperature = cfg.temperature,
                                thinking = cfg.thinking,
                                apiProtocol = primaryProtocol,
                            ),
                        )
                    }
                }
                if (triedWithoutThinking) rememberThinkingRejected(key)
                result
            }
        }

        suspend fun attemptModel(
            provider: String,
            apiBase: String,
            rawModel: String,
            keyStr: String,
            temperature: Double,
            thinking: Boolean,
            apiProtocol: String,
            maxRetries: Int,
            autoSeedRetryOnUnusable: Boolean,
        ): Pair<T, Usage?> {
            val url = LlmProviders.validateLlmEndpointUrl(apiBase, provider, keyStr.isNotBlank())
            val model = LlmProviders.migrateModel(provider, rawModel).trim()
            val isOpenAiHost = url.host.equals("api.openai.com", ignoreCase = true) ||
                provider.equals("openai", ignoreCase = true)
            val cacheKey = "${url.scheme}://${url.host}:${url.port}${url.encodedPath}|$provider|$model|$thinking"
            var activeThinking = thinking
            var omitReasoning = false
            var params = LlmProviders.requestParams(provider, model, activeThinking, temperature)
            if (isThinkingRejected(cacheKey)) {
                if (aidokuMode) {
                    activeThinking = false
                    omitReasoning = true
                    params = LlmProviders.requestParams(provider, model, false, temperature)
                } else {
                    params = params - THINKING_KEYS
                }
            }
            var seed = 0
            var retryIdx = 0
            val effectiveMaxRetries = if (autoSeedRetryOnUnusable) maxOf(maxRetries, 1) else maxRetries
            while (true) {
                try {
                    return withTranslationRequestFailure {
                        try {
                            call(
                                AttemptContext(
                                    endpoint = url,
                                    provider = provider,
                                    model = model,
                                    key = keyStr,
                                    params = params,
                                    seed = seed,
                                    temperature = temperature,
                                    thinking = activeThinking,
                                    apiProtocol = apiProtocol,
                                    omitReasoning = omitReasoning,
                                ),
                            )
                        } catch (e: HttpStatusFailure) {
                            val canStripThinking = if (aidokuMode) {
                                !omitReasoning && (activeThinking || isOpenAiHost)
                            } else {
                                params.keys.any { it in THINKING_KEYS }
                            }
                            if (!e.thinkingRejected || !canStripThinking) throw e
                            if (aidokuMode) {
                                activeThinking = false
                                omitReasoning = true
                                params = LlmProviders.requestParams(provider, model, false, temperature)
                            } else {
                                params = params - THINKING_KEYS
                            }
                            rememberThinkingRejected(cacheKey)
                            runCatching { Log.w(TAG, "Thinking parameter rejected; retrying without it") }
                            call(
                                AttemptContext(
                                    endpoint = url,
                                    provider = provider,
                                    model = model,
                                    key = keyStr,
                                    params = params,
                                    seed = seed,
                                    temperature = temperature,
                                    thinking = activeThinking,
                                    apiProtocol = apiProtocol,
                                    omitReasoning = omitReasoning,
                                ),
                            )
                        }
                    }
                } catch (cancelled: CancellationException) {
                    throw cancelled
                } catch (err: Exception) {
                    val unusable = isUnusableReplyFailure(err)
                    val transient = isServerOrNetworkFailure(err)
                    val allowAutoSeedRetry = autoSeedRetryOnUnusable && maxRetries == 0 && unusable && retryIdx == 0
                    val retryAfterMs = (translationFailureCause(err) as? HttpStatusFailure)?.retryAfterMillis ?: 0L
                    val canRetry = when {
                        aidokuMode && maxRetries == 0 -> allowAutoSeedRetry
                        else -> (unusable || transient) && retryIdx < effectiveMaxRetries && retryAfterMs <= 10_000L
                    }
                    if (!canRetry) throw err
                    seed += 1
                    if (!unusable) {
                        val waitMs = if (aidokuMode) {
                            aidokuRetryDelayMs(err, retryIdx)
                        } else {
                            val cause = translationFailureCause(err)
                            if (cause is HttpStatusFailure && cause.retryAfterMillis > 0L) {
                                cause.retryAfterMillis.coerceIn(1000L, 10_000L)
                            } else {
                                1000L
                            }
                        }
                        if (waitMs > 0L) delay(waitMs)
                    }
                    retryIdx++
                }
            }
        }

        val primaryRetries = cfg.retryCount.coerceAtLeast(0)
        return try {
            attemptModel(
                provider = cfg.provider,
                apiBase = cfg.apiBase,
                rawModel = cfg.model,
                keyStr = apiKey,
                temperature = cfg.temperature,
                thinking = cfg.thinking,
                apiProtocol = primaryProtocol,
                maxRetries = primaryRetries,
                autoSeedRetryOnUnusable = aidokuMode && primaryRetries == 0 && fb == null,
            )
        } catch (cancelled: CancellationException) {
            throw cancelled
        } catch (err: Exception) {
            if (fb == null || !(isUnusableReplyFailure(err) || isServerOrNetworkFailure(err))) throw err
            val fbPreset = LlmProviders.byId(fb.provider)
            val fbProtocol = fb.apiProtocol.ifBlank { "chat_completions" }
            val fbBase = LlmProviders.endpointUrlOf(fbPreset, fb.apiBase, fbProtocol)
            val fbUrl = fbBase.trim().toHttpUrlOrNull()
            val sameOrigin = fbUrl != null &&
                primaryUrl.scheme == fbUrl.scheme &&
                primaryUrl.host == fbUrl.host &&
                primaryUrl.port == fbUrl.port
            val fbKey = fallbackApiKey ?: if (sameOrigin) apiKey else ""
            try {
                LlmProviders.validateLlmEndpointUrl(fbBase, fbPreset.id, fbKey.isNotBlank())
            } catch (_: Exception) {
                // Preserve the primary failure when the fallback endpoint is invalid.
                throw err
            }
            attemptModel(
                provider = fbPreset.id,
                apiBase = fbBase,
                rawModel = fb.model.ifBlank { fbPreset.defaultModel },
                keyStr = fbKey,
                temperature = fb.temperature,
                thinking = fb.thinking,
                apiProtocol = fbProtocol,
                maxRetries = fb.retryCount.coerceAtLeast(0),
                autoSeedRetryOnUnusable = false,
            )
        }
    }

    private suspend fun requestOnce(
        validatedUrl: okhttp3.HttpUrl,
        messages: List<TranslationPrompt.Message>,
        model: String,
        params: Map<String, Any>,
        bearerKey: String = apiKey,
    ): Pair<String, Usage?> = withContext(Dispatchers.IO) {
        val body = TranslationPostBody(encodeRequestJson(model, messages, params).encodeUtf8())
        val req = Request.Builder()
            .url(validatedUrl)
            .apply { if (bearerKey.isNotBlank()) header("Authorization", "Bearer $bearerKey") }
            .post(body)
            .build()
        val response = client.executeBounded(req)
        withInvalidTranslationResponse {
            val obj = parseLlmResponseObject(response)
            val usage = obj.optJSONObject("usage")?.let { u ->
                Usage(u.optInt("prompt_tokens", 0), u.optInt("completion_tokens", 0))
            }
            val choice = obj.getJSONArray("choices").getJSONObject(0)
            // Some compatible servers omit finish_reason or return null; an explicit non-stop reason is never complete.
            val finish = if (choice.isNull("finish_reason")) "" else choice.optString("finish_reason", "")
            requireCompleteTranslationResponse(finish)
            val message = choice.getJSONObject("message")
            require(message.isNull("refusal") || message.optString("refusal").isBlank()) { "Translation refused" }
            val content = extractMessageContent(message)
            content to usage
        }
    }

    private fun extractMessageContent(message: JSONObject): String {
        val raw = message.opt("content")
        if (raw == null || raw === JSONObject.NULL) {
            throw IllegalArgumentException("Missing translation content")
        }
        if (raw is String) return raw
        if (raw is JSONArray) {
            require(raw.length() > 0) { "Empty translation content parts" }
            val out = StringBuilder()
            var sawText = false
            for (i in 0 until raw.length()) {
                val part = raw.optJSONObject(i)
                    ?: throw IllegalArgumentException("Malformed translation content part")
                val type = part.opt("type") as? String
                    ?: throw IllegalArgumentException("Missing content part type")
                when (type) {
                    "text", "output_text" -> {
                        val chunk = part.opt("text") as? String
                            ?: throw IllegalArgumentException("Missing text in content part")
                        out.append(chunk)
                        sawText = true
                    }
                    "thinking", "reasoning" -> {
                        // Only leading reasoning parts are metadata, mirroring leading <think>.
                        require(!sawText) { "Reasoning part after translation text" }
                    }
                    else -> throw IllegalArgumentException("Unsupported translation content part")
                }
            }
            require(sawText) { "Missing text content part" }
            return out.toString()
        }
        throw IllegalArgumentException("Unsupported translation content type")
    }

    companion object {
        /**
         * Splits [queries] into balanced contiguous chunks respecting [maxSegments] and [maxSourceBytes]
         * (e.g., 33 segments -> `0..16`, `17..32`).
         */
        internal fun planTranslationChunks(
            queries: List<String>,
            maxSegments: Int = AidokuTranslationProtocol.MAXIMUM_SEGMENTS,
            maxSourceBytes: Int = AidokuTranslationProtocol.MAXIMUM_SOURCE_BYTES,
        ): List<IntRange> {
            if (queries.isEmpty()) return emptyList()
            val sizes = IntArray(queries.size) { queries[it].toByteArray(Charsets.UTF_8).size }
            val totalBytes = sizes.fold(0L) { acc, s -> acc + s }
            if (queries.size <= maxSegments && totalBytes <= maxSourceBytes.toLong()) {
                return listOf(0 until queries.size)
            }
            val minByCount = (queries.size + maxSegments - 1) / maxSegments
            val minByBytes = max(1, ceil(totalBytes.toDouble() / maxSourceBytes.toDouble()).toInt())
            var parts = max(minByCount, minByBytes).coerceAtMost(queries.size)
            while (parts < queries.size) {
                val fits = (0 until parts).all { p ->
                    val start = p * queries.size / parts
                    val end = (p + 1) * queries.size / parts
                    var bytes = 0L
                    for (i in start until end) bytes += sizes[i]
                    (end - start) <= maxSegments && bytes <= maxSourceBytes.toLong()
                }
                if (fits) break
                parts++
            }
            return (0 until parts).map { p ->
                val start = p * queries.size / parts
                val end = (p + 1) * queries.size / parts
                start until end
            }.filter { !it.isEmpty() }
        }

        internal fun buildChunkGlossaryText(
            chunkTexts: List<String>,
            glossary: AidokuGlossary?,
            manualGlossary: Map<String, String>,
            fallbackGlossaryText: String?,
        ): String? {
            if (glossary == null && manualGlossary.isEmpty()) {
                return fallbackGlossaryText?.takeIf { it.isNotBlank() }
            }
            val merged = LinkedHashMap<String, String>()
            glossary?.page(chunkTexts)?.forEach { term ->
                val src = term.source.trim()
                val tgt = term.target.trim()
                if (src.isNotEmpty() && tgt.isNotEmpty()) merged[src] = tgt
            }
            val manualNormalized = LinkedHashMap<String, Pair<String, String>>()
            manualGlossary.forEach { (rawSrc, rawTgt) ->
                val src = rawSrc.trim()
                val tgt = rawTgt.trim()
                if (src.isNotEmpty() && tgt.isNotEmpty()) {
                    manualNormalized[AidokuGlossary.normalized(src)] = src to tgt
                }
            }
            if (manualNormalized.isNotEmpty()) {
                val chunkNormalized = chunkTexts.joinToString("\n") { AidokuGlossary.normalized(it) }
                val iter = merged.entries.iterator()
                while (iter.hasNext()) {
                    val existing = iter.next()
                    if (AidokuGlossary.normalized(existing.key) in manualNormalized) {
                        iter.remove()
                    }
                }
                manualNormalized.forEach { (normKey, pair) ->
                    if (normKey.isNotEmpty() && chunkNormalized.contains(normKey)) {
                        merged[pair.first] = pair.second
                    }
                }
            }
            return if (merged.isEmpty()) null else merged.entries.joinToString("\n") { "${it.key}=${it.value}" }
        }

        private val TRANSIENT_DELAYS_MS = longArrayOf(1_000L, 3_000L)
        private val RATE_LIMIT_DELAYS_MS = longArrayOf(2_000L, 5_000L, 10_000L)

        internal fun aidokuRetryDelayMs(err: Throwable, attempt: Int): Long {
            val cause = translationFailureCause(err)
            if (attempt == 0 && (cause is java.net.SocketException || cause is java.io.EOFException)) return 0L
            if (cause is HttpStatusFailure && cause.status == 429) {
                if (cause.retryAfterMillis > 0L) {
                    return cause.retryAfterMillis.coerceIn(1_000L, 10_000L)
                }
                return RATE_LIMIT_DELAYS_MS[minOf(attempt.coerceAtLeast(0), RATE_LIMIT_DELAYS_MS.lastIndex)]
            }
            return TRANSIENT_DELAYS_MS[minOf(attempt.coerceAtLeast(0), TRANSIENT_DELAYS_MS.lastIndex)]
        }

        private fun isUnusableReplyFailure(err: Throwable): Boolean {
            val f = (err as? ClassifiedTranslationFailure)?.failure ?: return false
            return f.kind == FailureKind.INVALID_RESPONSE || f.kind == FailureKind.OUTPUT_LIMIT
        }

        private fun isServerOrNetworkFailure(err: Throwable): Boolean {
            val cause = translationFailureCause(err)
            return when (cause) {
                is HttpStatusFailure -> cause.status in setOf(408, 409, 425, 429) || cause.status in 500..599
                is java.io.InterruptedIOException, is java.net.SocketException, is java.net.UnknownHostException,
                is javax.net.ssl.SSLException, is java.io.IOException,
                -> true
                else -> false
            }
        }

        private const val TAG = "LlmTranslator"

        /** 所有 provider 用來「開/關思考」的頂層欄位名（見 [LlmProviders.PARAM_RULES]）。自癒重試時整組脫掉。 */
        private val THINKING_KEYS = setOf("reasoning_effort", "reasoning", "thinking", "enable_thinking")

        /**
         * 已知「送思考參數就 400」的 provider|model（自癒重試學到的）。process 級、跨頁跨引擎重建共用
         * ⇒ 一章只白花第一次那一發。不落磁碟：各家改版後重開 app 會重新探一次、自動恢復送思考參數。
         */
        private const val MAX_THINKING_REJECTED_ENTRIES = 128

        private val thinkingRejected = LinkedHashSet<String>()

        internal fun isThinkingRejected(key: String): Boolean = synchronized(thinkingRejected) {
            key in thinkingRejected
        }

        internal fun rememberThinkingRejected(key: String) = synchronized(thinkingRejected) {
            thinkingRejected.remove(key)
            while (thinkingRejected.size >= MAX_THINKING_REJECTED_ENTRIES) {
                val oldest = thinkingRejected.iterator()
                oldest.next()
                oldest.remove()
            }
            thinkingRejected.add(key)
        }

        /**
         * 這個 400 是不是「思考參數不被接受」？——比對各家實測訊息的共同字眼，寧可窄一點：
         * 誤判成是 ⇒ 白花一次請求；誤判成不是 ⇒ 回到原本的整章失敗（不會更糟）。
         * 實例：Gemini「Thinking level MINIMAL is not supported for this model」、
         * Groq「reasoning_effort is not supported with this model」、
         * OpenAI reasoning 模型對取樣參數的「Unsupported parameter」。
         */
        internal fun isThinkingParamRejection(msg: String): Boolean {
            if (!msg.startsWith("HTTP 400") && !msg.startsWith("HTTP 422")) return false
            val m = msg.lowercase(java.util.Locale.ROOT)
            val mentionsThinking = listOf("thinking", "reasoning").any { it in m }
            val mentionsUnsupported = listOf(
                "not supported",
                "unsupported",
                "not allowed",
                "not permitted",
                "unexpected",
                "invalid",
                "unrecognized",
                "unknown",
            ).any { it in m }
            return mentionsThinking && mentionsUnsupported
        }
    }
}

internal class JsonNestingTooDeepException : IllegalArgumentException("JSON nesting too deep")

internal fun parseLlmResponseObject(response: String): JSONObject {
    val json = response.removePrefix("\uFEFF").trimEnd(' ', '\t', '\r', '\n')
    checkJsonNestingDepth(json)
    // Some JSONTokener implementations use NUL as their end-of-input sentinel.
    if ('\u0000' in json) throw JSONException("Unexpected NUL in JSON response")
    val tokens = JSONTokener(json)
    val obj = JSONObject(tokens)
    if (tokens.more()) throw JSONException("Trailing data after JSON response")
    return obj
}

internal fun checkJsonNestingDepth(raw: String, maxDepth: Int = 64) {
    var depth = 0
    var inString = false
    var escaped = false
    for (i in 0 until raw.length) {
        val c = raw[i]
        if (inString) {
            if (escaped) {
                escaped = false
            } else if (c == '\\') {
                escaped = true
            } else if (c == '"') {
                inString = false
            }
        } else {
            when (c) {
                '"' -> inString = true
                '{', '[' -> {
                    depth++
                    if (depth > maxDepth) {
                        throw JsonNestingTooDeepException()
                    }
                }
                '}', ']' -> if (depth > 0) depth--
            }
        }
    }
}
