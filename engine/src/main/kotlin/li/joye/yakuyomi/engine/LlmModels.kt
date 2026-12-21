package li.joye.yakuyomi.engine

import android.util.Log
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import okhttp3.OkHttpClient
import okhttp3.Request
import org.json.JSONArray
import org.json.JSONException
import java.util.concurrent.TimeUnit

/** 一個可選模型（id＝送給 API 的字串；name＝顯示用，目前同 id）。 */
data class ModelInfo(val id: String, val name: String)

/**
 * 自動撈 provider 的可用模型清單（借鏡 nextai-translator `listModels`）。
 *
 * 由 fork 設定頁呼叫（填好 key 後按「抓取模型」）。**撈不到一律回空** → UI 退回「手動輸入 model id」：
 * 無 key / 端點不支援 / 網路錯 / 解析錯 都不拋、不擋使用者。所以「自動清單」是加分、不是前置條件。
 *
 * 兩種來源（[ModelSource]）：
 *  - OPENAI：`GET {modelsUrl}` 帶 `Authorization: Bearer` → `data[].id`（涵蓋 11+ OpenAI 相容 provider）。
 *  - GEMINI：`GET {modelsUrl}` with `x-goog-api-key` → `models[]` 濾 `generateContent` → name 去 `models/` 前綴。
 */
object LlmModels {

    class ListResult(val models: List<ModelInfo>, val failure: FailureKind? = null)

    private const val TAG = "LlmModels"
    private const val MAX_MODEL_ID_LENGTH = 256
    private const val MAX_DISCOVERED_MODELS = 4096

    private fun nonRedirectingClient(httpClient: OkHttpClient): OkHttpClient =
        if (httpClient === client || (!httpClient.followRedirects && !httpClient.followSslRedirects)) {
            httpClient
        } else {
            httpClient.newBuilder()
                .followRedirects(false)
                .followSslRedirects(false)
                .build()
        }

    private val client = OkHttpClient.Builder()
        .addNetworkInterceptor { chain -> chain.proceed(chain.request()).withBoundedRetryAfter() }
        .connectTimeout(15, TimeUnit.SECONDS)
        .readTimeout(20, TimeUnit.SECONDS)
        .callTimeout(30, TimeUnit.SECONDS)
        .followRedirects(false)
        .followSslRedirects(false)
        .build()

    /**
     * 最近一次 [list] 的失敗原因（成功 / 未呼叫 / 前置條件不足＝null）。
     *
     * [list] 的形狀不變（失敗一律回空清單、不拋、不擋使用者），但原本例外被整個吞掉 → 「抓取模型」失敗時
     * 使用者看不到原因（key 錯？端點不對？沒網路？）。把原因留在這，呼叫端要顯示就讀得到、不想理就無視。
     * Concurrent callers that need their own result use [listDetailed].
     */
    @Volatile
    var lastError: String? = null
        private set

    /**
     * @param modelsUrl 列模型端點（由 [LlmProviders.modelsUrlOf] 依 provider/base 解出）。
     * @param source    端點形狀。
     * @param apiKey    BYOK 金鑰。
     * @return 模型清單（已依 id 排序）；任何失敗回空清單。
     */
    suspend fun list(modelsUrl: String, source: ModelSource, apiKey: String): List<ModelInfo> =
        listDetailed(modelsUrl, source, apiKey).models

    suspend fun listDetailed(modelsUrl: String, source: ModelSource, apiKey: String): ListResult =
        listDetailed(modelsUrl, source, apiKey, client)

    internal suspend fun listDetailed(
        modelsUrl: String,
        source: ModelSource,
        apiKey: String,
        httpClient: OkHttpClient,
    ): ListResult =
        withContext(Dispatchers.IO) {
            lastError = null
            if (source == ModelSource.NONE || modelsUrl.isBlank()) {
                return@withContext ListResult(emptyList())
            }
            try {
                val safeClient = nonRedirectingClient(httpClient)
                val models = when (source) {
                    ModelSource.OPENAI -> fetchOpenAI(modelsUrl, apiKey, safeClient)
                    ModelSource.GEMINI -> fetchGemini(modelsUrl, apiKey, safeClient)
                    ModelSource.NONE -> emptyList()
                }
                ListResult(models)
            } catch (cancelled: CancellationException) {
                throw cancelled
            } catch (error: Error) {
                throw error
            } catch (t: Throwable) {
                // 例外照舊吞掉（回空清單＝退回手動輸入、不擋使用者），但原因留在 [lastError] 供 UI 顯示。
                lastError = safeHttpError(t)
                runCatching { Log.w(TAG, "列模型失敗（退回手動輸入）：$lastError") }
                val failure = if (t is JSONException || t is JsonNestingTooDeepException) {
                    FailureKind.INVALID_RESPONSE
                } else {
                    requestFailureKind(t)
                }
                ListResult(emptyList(), failure)
            }
        }

    /** OpenAI 相容：`data[].id`。 */
    private suspend fun fetchOpenAI(url: String, apiKey: String, httpClient: OkHttpClient): List<ModelInfo> {
        val validated = LlmProviders.validateLlmEndpointUrl(
            url,
            providerId = "custom",
            hasApiKey = apiKey.isNotBlank(),
            requireHttps = false,
        )
        val req = Request.Builder()
            .url(validated)
            .apply { if (apiKey.isNotBlank()) header("Authorization", "Bearer $apiKey") }
            .get()
            .build()
        val obj = parseLlmResponseObject(httpClient.executeBounded(req))
        return modelList(obj.getJSONArray("data"), ModelSource.OPENAI)
    }

    /** Gemini native：`models[]` 濾 `generateContent`、name 去 `models/`。 */
    private suspend fun fetchGemini(url: String, apiKey: String, httpClient: OkHttpClient): List<ModelInfo> {
        val validated = LlmProviders.validateLlmEndpointUrl(
            url,
            providerId = "custom",
            hasApiKey = apiKey.isNotBlank(),
            requireHttps = true,
        )
        val full = validated.newBuilder().setQueryParameter("pageSize", "1000").build()
        val req = Request.Builder().url(full)
            .apply { if (apiKey.isNotBlank()) header("x-goog-api-key", apiKey) }
            .get().build()
        val obj = parseLlmResponseObject(httpClient.executeBounded(req))
        if (!obj.has("models")) return emptyList()
        return modelList(obj.getJSONArray("models"), ModelSource.GEMINI)
    }

    private fun modelList(rows: JSONArray, source: ModelSource): List<ModelInfo> {
        val gemini = source == ModelSource.GEMINI
        val idField = if (gemini) "name" else "id"
        val ids = sortedSetOf<String>()
        var malformed = false
        for (i in 0 until rows.length()) {
            val row = rows.optJSONObject(i)
            if (gemini && row != null) {
                val methods = row.optJSONArray("supportedGenerationMethods") ?: continue
                if ((0 until methods.length()).none { methods.opt(it) == "generateContent" }) continue
            }
            val raw = row?.opt(idField) as? String
            val id = (if (gemini) raw?.substringAfterLast('/') else raw)?.trim()
            val validId = !id.isNullOrBlank() &&
                id.length <= MAX_MODEL_ID_LENGTH &&
                id.none { it < ' ' || it == '\u007F' }
            if (!validId) {
                malformed = true
            } else if (ids.size < MAX_DISCOVERED_MODELS) {
                ids.add(id)
            }
        }
        if (ids.isEmpty() && malformed) throw JSONException("No usable model identifiers")
        return ids.map { ModelInfo(it, it) }
    }
}
