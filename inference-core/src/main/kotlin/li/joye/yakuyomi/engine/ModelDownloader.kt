package li.joye.yakuyomi.engine

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.delay
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import okhttp3.Call
import okhttp3.Callback
import okhttp3.HttpUrl
import okhttp3.HttpUrl.Companion.toHttpUrl
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.Response
import org.json.JSONObject
import java.io.File
import java.io.IOException
import java.nio.ByteBuffer
import java.nio.channels.FileChannel
import java.nio.file.Files
import java.nio.file.LinkOption.NOFOLLOW_LINKS
import java.nio.file.StandardCopyOption
import java.nio.file.StandardOpenOption
import java.nio.file.attribute.BasicFileAttributes
import java.security.MessageDigest
import java.util.concurrent.TimeUnit

/** manifest（models.json）裡的一顆遠端模型。 */
data class RemoteModel(
    val role: String,   // manifest 的 role 字串（現有 detector／ocr／inpainter／charseg；引擎不寫死清單）
    val name: String,   // 落地檔名
    val url: String,
    val size: Long,
    val sha256: String,
)

/** 下載/驗證進度回報（reader 做 UI 用）。 */
sealed interface ModelProgress {
    val role: String
    val name: String
    data class Downloading(override val role: String, override val name: String, val bytes: Long, val total: Long) : ModelProgress
    data class Verifying(override val role: String, override val name: String) : ModelProgress
    data class Done(override val role: String, override val name: String) : ModelProgress
    data class Failed(override val role: String, override val name: String, val error: String) : ModelProgress
}

/**
 * 模型 hosted 下載 + sha256 驗證——BYOM 的「自動版」，與手動放檔**並存**（下載進同一個 models 資料夾，
 * 下游 :engine 的 `ModelSet` 解析不變）。引擎只管「抓 + 驗 + 落檔」；觸發時機、進度 UI、目標資料夾由 reader 決定
 * （對照 :engine 的 `LlmModels` 的引擎/fork 分法）。
 *
 * manifest（models.json）＝單一真理來源：列每顆模型的 url / size / sha256 / role，**版本化** ⇒ 雜湊永遠對得上
 * （解掉「權重更新 → checksum 誤判」的舊顧慮）。下載後逐顆 sha256 驗證＝確定抓到的跟發行版是同一份。
 *
 * 記憶體：下載與算雜湊都走 64KB 串流，**不把整顆模型讀進 JVM heap**（避開 512MB heap OOM，與模型載入同原則）。
 */
object ModelDownloader {

    /** 預設 manifest 位置（引擎 repo 公開後生效；reader 可覆寫成 release 資產或自架）。 */
    const val DEFAULT_MANIFEST_URL =
        "https://raw.githubusercontent.com/vaporlocomotive-dev/yomitori-engine/models-v6/models.json"

    private val client = OkHttpClient.Builder()
        .addNetworkInterceptor { chain ->
            validateUrlAsIo(chain.request().url)
            chain.proceed(chain.request()).withBoundedRetryAfter()
        }
        .connectTimeout(30, TimeUnit.SECONDS)
        .readTimeout(120, TimeUnit.SECONDS)
        .callTimeout(15, TimeUnit.MINUTES)
        .followSslRedirects(false)
        .build()

    internal fun Response.withBoundedRetryAfter(): Response {
        if (code != 503 && code != 408) return this
        val value = header("Retry-After") ?: return this
        if (value.length < 10 || value.toIntOrNull() != null || !value.all { it in '0'..'9' }) return this
        return newBuilder().header("Retry-After", Int.MAX_VALUE.toString()).build()
    }

    /** 撈 manifest → 模型清單。失敗拋例外（reader 接住顯示）。 */
    suspend fun fetchManifest(url: String = DEFAULT_MANIFEST_URL): List<RemoteModel> = fetchManifest(url, client)

    internal fun manifestClientFor(httpClient: OkHttpClient): OkHttpClient = httpClient.newBuilder()
        .callTimeout(30, TimeUnit.SECONDS)
        .readTimeout(20, TimeUnit.SECONDS)
        .followSslRedirects(false)
        .apply {
            if (httpClient !== client) {
                addNetworkInterceptor { chain ->
                    validateUrlAsIo(chain.request().url)
                    chain.proceed(chain.request())
                }
            }
        }
        .build()

    internal fun downloadClientFor(httpClient: OkHttpClient): OkHttpClient = if (httpClient === client) {
        httpClient
    } else {
        httpClient.newBuilder()
            .followSslRedirects(false)
            .addNetworkInterceptor { chain ->
                validateUrlAsIo(chain.request().url)
                chain.proceed(chain.request())
            }
            .build()
    }

    internal suspend fun fetchManifest(url: String, httpClient: OkHttpClient): List<RemoteModel> =
        withContext(Dispatchers.IO) {
            validateUrl(url)
            val manifestClient = manifestClientFor(httpClient)
            val req = Request.Builder().url(url).get().build()
            execute(manifestClient, req) { resp ->
                if (!resp.isSuccessful) throw RuntimeException("HTTP ${resp.code}")
                val source = resp.body.source()
                require(resp.body.contentLength() <= MAX_MANIFEST_BYTES) { "Model manifest too large" }
                source.request(MAX_MANIFEST_BYTES + 1)
                require(source.buffer.size <= MAX_MANIFEST_BYTES) { "Model manifest too large" }
                parseManifest(source.buffer.readUtf8())
            }
        }

    /** 解析 models.json（`{ version, models: [{role,name,url,size,sha256,...}] }`）。只給 [fetchManifest] 用。 */
    private fun parseManifest(json: String): List<RemoteModel> {
        val arr = JSONObject(json).getJSONArray("models")
        require(arr.length() in 1..MAX_MODELS) { "Invalid model count" }
        return (0 until arr.length()).map {
            val m = arr.getJSONObject(it)
            RemoteModel(
                role = m.getString("role"),
                name = m.getString("name"),
                url = m.getString("url"),
                size = m.getLong("size"),
                sha256 = m.getString("sha256").lowercase(),
            )
        }.also(::validateModels)
    }

    /**
     * 確保 [models] 都在 [destDir]：已存在且 size+sha256 相符的跳過，其餘下載後驗證。
     * 回傳 role→本機檔。任一顆失敗即拋例外（已下好的保留、壞檔刪除）。
     */
    suspend fun ensure(
        models: List<RemoteModel>,
        destDir: File,
        onProgress: (ModelProgress) -> Unit = {},
    ): Map<String, File> = ensure(models, destDir, client, onProgress)

    /**
     * Called synchronously after each verified file is published, including during cancellation.
     * For a family the observer runs between renames and must return for publication to continue.
     */
    suspend fun ensure(
        models: List<RemoteModel>,
        destDir: File,
        onFilePublished: (RemoteModel) -> Unit,
        onProgress: (ModelProgress) -> Unit,
    ): Map<String, File> = ensure(models, destDir, client, onFilePublished, onProgress)

    internal suspend fun ensure(
        models: List<RemoteModel>,
        destDir: File,
        httpClient: OkHttpClient,
        onProgress: (ModelProgress) -> Unit = {},
    ): Map<String, File> = ensure(models, destDir, httpClient, {}, onProgress)

    internal suspend fun ensure(
        models: List<RemoteModel>,
        destDir: File,
        httpClient: OkHttpClient,
        onFilePublished: (RemoteModel) -> Unit,
        onProgress: (ModelProgress) -> Unit,
    ): Map<String, File> = ensure(models, destDir, httpClient, ::sha256, onFilePublished, onProgress)

    internal suspend fun ensure(
        models: List<RemoteModel>,
        destDir: File,
        httpClient: OkHttpClient,
        hash: (File, () -> Unit) -> String,
        onFilePublished: (RemoteModel) -> Unit,
        onProgress: (ModelProgress) -> Unit,
        retryDelay: suspend (Int) -> Unit = { attempt -> delay(1_000L * attempt) },
    ): Map<String, File> = withContext(Dispatchers.IO) {
        validateModels(models)
        require(!Files.isSymbolicLink(destDir.toPath())) { "Model directory is a symbolic link" }
        require(destDir.isDirectory || destDir.mkdirs() || destDir.isDirectory) {
            "Cannot use model directory"
        }
        val root = destDir.canonicalFile
        val names = models.map { it.name }.toSet()
        val groups = models.groupBy { model -> familyParam(model.name, names) }
        withDestinationLock(root) {
            for ((param, group) in groups) {
                currentCoroutineContext().ensureActive()
                if (group.size == 1) {
                    val model = group.single()
                    ensureFile(model, childFile(root, model.name), httpClient, hash, onFilePublished, onProgress, retryDelay)
                } else {
                    ensureFamily(root, param, group, httpClient, hash, onFilePublished, onProgress, retryDelay)
                }
            }
        }
        models.associate { it.role to File(destDir, it.name) }
    }

    private fun familyParam(name: String, names: Set<String>): String {
        val direct = name.substringBeforeLast('.')
        if ((name.endsWith(".bin") || name.endsWith(".param")) && "$direct.bin" in names && "$direct.param" in names) {
            return "$direct.param"
        }
        val base = when {
            name.endsWith("_mixed.ncnn.param") -> name.removeSuffix("_mixed.ncnn.param")
            name.endsWith(".ncnn.bin") -> name.removeSuffix(".ncnn.bin")
            else -> return name
        }
        if ("${base}_mixed.ncnn.param" in names && "$base.ncnn.bin" in names) return "$base.ncnn.param"
        return name
    }

    private class DestinationLock {
        val mutex = Mutex()
        var users = 0
    }

    private val locks = mutableMapOf<File, DestinationLock>()

    private suspend fun withDestinationLock(root: File, block: suspend () -> Unit) {
        val lock = synchronized(locks) {
            locks.getOrPut(root) { DestinationLock() }.also { it.users++ }
        }
        try {
            lock.mutex.withLock { block() }
        } finally {
            synchronized(locks) { if (--lock.users == 0) locks.remove(root) }
        }
    }

    private fun childFile(dir: File, name: String): File = File(dir, name).also {
        require(!Files.exists(it.toPath(), NOFOLLOW_LINKS) || Files.isRegularFile(it.toPath(), NOFOLLOW_LINKS)) {
            "Invalid model file"
        }
    }

    private suspend fun matches(file: File, model: RemoteModel, hash: (File, () -> Unit) -> String): Boolean {
        val context = currentCoroutineContext()
        val path = file.toPath()
        val attrs = try {
            Files.readAttributes(path, BasicFileAttributes::class.java, NOFOLLOW_LINKS)
        } catch (_: IOException) {
            return false
        }
        return attrs.isRegularFile && !attrs.isSymbolicLink && attrs.size() == model.size &&
            hash(file) { context.ensureActive() } == model.sha256
    }

    private suspend fun ensureFile(
        model: RemoteModel,
        dest: File,
        client: OkHttpClient,
        hash: (File, () -> Unit) -> String,
        published: (RemoteModel) -> Unit,
        progress: (ModelProgress) -> Unit,
        retryDelay: suspend (Int) -> Unit = { attempt -> delay(1_000L * attempt) },
    ) {
        try {
            if (!matches(dest, model, hash)) downloadOne(model, dest, client, published, progress, retryDelay)
            currentCoroutineContext().ensureActive()
            progress(ModelProgress.Done(model.role, model.name))
        } catch (e: CancellationException) {
            throw e
        } catch (t: Throwable) {
            progress(ModelProgress.Failed(model.role, model.name, t.message ?: t.javaClass.simpleName))
            throw t
        }
    }

    private suspend fun ensureFamily(
        root: File,
        param: String,
        models: List<RemoteModel>,
        client: OkHttpClient,
        hash: (File, () -> Unit) -> String,
        published: (RemoteModel) -> Unit,
        progress: (ModelProgress) -> Unit,
        retryDelay: suspend (Int) -> Unit = { attempt -> delay(1_000L * attempt) },
    ) {
        val stage = File(root, UPDATE_PREFIX + param)
        val changed = mutableListOf<RemoteModel>()
        for (model in models) {
            currentCoroutineContext().ensureActive()
            if (matches(childFile(root, model.name), model, hash)) {
                currentCoroutineContext().ensureActive()
                progress(ModelProgress.Done(model.role, model.name))
            } else {
                check(stage.mkdir() || Files.isDirectory(stage.toPath(), NOFOLLOW_LINKS)) { "Invalid model staging directory" }
                for (file in stage.listFiles().orEmpty()) {
                    if (partialModelName(file.name) == model.name && !file.isDirectory) file.delete()
                }
                // Recheck any verified file left by an interrupted attempt against this manifest.
                ensureFile(model, childFile(stage, model.name), client, hash, {}, progress, retryDelay)
                changed += model
            }
        }

        currentCoroutineContext().ensureActive()
        if (changed.isNotEmpty()) {
            ModelFileAccess.withStableNames { publishFamily(root, stage, param, changed, models.any { it.name == param }, published) }
        }
        removeStage(stage)
    }

    private fun publishFamily(
        root: File,
        stage: File,
        param: String,
        changed: List<RemoteModel>,
        includesBase: Boolean,
        published: (RemoteModel) -> Unit,
    ) {
        val hidden = mutableListOf<Pair<File, File>>()
        var replaced = false
        val holdBase = includesBase && changed.size > 1 && changed.none { it.name == param }
        try {
            if (holdBase) {
                // Keep the base-name readiness signal hidden until the whole family is ready.
                val live = childFile(root, param)
                val staged = childFile(stage, param)
                atomicMove(live, staged)
                hidden.add(staged to live)
            }
            if (changed.any { it.name.endsWith(".bin") }) {
                for (model in changed.filter { it.name.endsWith(".param") }) {
                    val live = childFile(root, model.name)
                    if (live.exists()) {
                        val previous = childFile(stage, ".previous-" + model.name)
                        atomicMove(live, previous)
                        hidden.add(previous to live)
                    }
                }
            }
            val publishOrder = changed.sortedBy { model ->
                when {
                    model.name.endsWith(".bin") -> 0
                    model.name == param -> 2
                    else -> 1
                }
            }
            for (model in publishOrder) {
                atomicMove(childFile(stage, model.name), childFile(root, model.name))
                replaced = true
                published(model)
            }
            if (holdBase) atomicMove(childFile(stage, param), childFile(root, param))
        } catch (t: Throwable) {
            if (!replaced) {
                for ((previous, live) in hidden) {
                    try {
                        atomicMove(previous, live)
                    } catch (restoreError: IOException) {
                        t.addSuppressed(restoreError)
                    }
                }
            }
            throw t
        }
    }

    private const val UPDATE_PREFIX = ".yakuyomi-update-"

    /** Drop retry data for deleted or retired families when this process has no active writer for the directory. */
    fun discardStagedUpdates(dir: File, acceptsParam: (String) -> Boolean) {
        if (Files.isSymbolicLink(dir.toPath())) return
        synchronized(locks) {
            if (dir.canonicalFile in locks) return
            for (stage in dir.listFiles().orEmpty()) {
                if (stage.name.startsWith(UPDATE_PREFIX) && acceptsParam(stage.name.removePrefix(UPDATE_PREFIX))) {
                    removeStage(stage)
                }
            }
        }
    }

    private fun partialModelName(name: String): String? {
        if (!name.endsWith(".part")) return null
        val stem = name.removeSuffix(".part")
        val number = stem.substringAfterLast('.').removePrefix("-")
        if (number.isEmpty() || !number.all { it in '0'..'9' }) return null
        return stem.substringBeforeLast('.')
    }

    private fun removeStage(stage: File) {
        if (!Files.isDirectory(stage.toPath(), NOFOLLOW_LINKS)) return
        val param = stage.name.removePrefix(UPDATE_PREFIX)
        if (!param.endsWith(".param")) return
        val names = buildSet {
            add(param)
            add(param.removeSuffix(".param") + ".bin")
            if (param.endsWith(".ncnn.param")) add(param.removeSuffix(".ncnn.param") + "_mixed.ncnn.param")
        }
        for (file in stage.listFiles().orEmpty()) {
            val owned = file.name in names || partialModelName(file.name) in names || file.name == ".previous" ||
                (file.name.startsWith(".previous-") && file.name.removePrefix(".previous-") in names)
            if (owned && !file.isDirectory) file.delete()
        }
        stage.delete() // Succeeds only when empty, leaving other files untouched.
    }

    private fun atomicMove(from: File, to: File) {
        Files.move(from.toPath(), to.toPath(), StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING)
    }

    /** 串流下載到 `<name>.part` 再 rename（避免半成品被當完整檔；支援暫時性 IO 中斷後的 HTTP Range 續傳與重試）。 */
    private suspend fun downloadOne(
        m: RemoteModel,
        dest: File,
        httpClient: OkHttpClient,
        onFilePublished: (RemoteModel) -> Unit,
        onProgress: (ModelProgress) -> Unit,
        retryDelay: suspend (Int) -> Unit = { attempt -> delay(1_000L * attempt) },
    ) {
        val context = currentCoroutineContext()
        val downloadClient = downloadClientFor(httpClient)
        val total = m.size
        // Unique staging files avoid clobbering other attempts or following a preexisting symlink.
        val tmp = File.createTempFile("${dest.name}.", ".part", dest.parentFile)
        try {
            val digest = MessageDigest.getInstance("SHA-256")
            var acc = 0L
            var lastReport = 0L
            var forceRestart = false
            var attempt = 0
            while (acc < total) {
                context.ensureActive()
                val reqBuilder = Request.Builder().url(m.url).get()
                val requestingRange = acc > 0L && !forceRestart
                if (requestingRange) {
                    reqBuilder.header("Range", "bytes=$acc-${total - 1}")
                }
                try {
                    execute(downloadClient, reqBuilder.build()) { resp ->
                        val expectedOffset: Long
                        when {
                            requestingRange && resp.code == 206 -> {
                                parseValidPartialContentRange(
                                    headerValue = resp.header("Content-Range"),
                                    expectedStart = acc,
                                    expectedEnd = total - 1,
                                    expectedTotal = total,
                                )
                                val remaining = total - acc
                                val contentLength = resp.body.contentLength()
                                require(contentLength == -1L || contentLength == remaining) {
                                    "Partial model size mismatch"
                                }
                                expectedOffset = acc
                            }
                            resp.code == 200 -> {
                                val contentLength = resp.body.contentLength()
                                require(contentLength == -1L || contentLength == total) { "Model size mismatch" }
                                acc = 0L
                                lastReport = 0L
                                digest.reset()
                                expectedOffset = 0L
                            }
                            requestingRange && resp.code == 416 -> {
                                acc = 0L
                                lastReport = 0L
                                digest.reset()
                                forceRestart = true
                                return@execute
                            }
                            else -> throw RuntimeException("HTTP ${resp.code}")
                        }
                        forceRestart = false
                        val buf = ByteArray(1 shl 16)
                        resp.body.byteStream().use { input ->
                            openStagingChannelNoFollow(tmp, expectedOffset).use { channel ->
                                while (true) {
                                    context.ensureActive()
                                    val read = input.read(buf)
                                    if (read < 0) break
                                    require(acc + read <= total) { "Model exceeds declared size" }
                                    val byteBuffer = ByteBuffer.wrap(buf, 0, read)
                                    while (byteBuffer.hasRemaining()) {
                                        channel.write(byteBuffer)
                                    }
                                    digest.update(buf, 0, read)
                                    acc += read
                                    if (acc - lastReport >= (1 shl 20)) { // 每 ~1MB 回報
                                        onProgress(ModelProgress.Downloading(m.role, m.name, acc, total))
                                        lastReport = acc
                                    }
                                }
                            }
                        }
                        if (acc == expectedOffset && acc < total) {
                            throw IOException("Unexpected empty model response stream")
                        }
                    }
                    if (forceRestart) {
                        attempt++
                        if (attempt >= MAX_TRANSFER_ATTEMPTS) throw IOException("HTTP 416 after restart")
                        continue
                    }
                    if (acc < total) {
                        attempt++
                        if (attempt >= MAX_TRANSFER_ATTEMPTS) {
                            require(acc == total) { "Model size mismatch" }
                        }
                        retryDelay(attempt)
                    }
                } catch (e: CancellationException) {
                    throw e
                } catch (e: Error) {
                    throw e
                } catch (e: IllegalArgumentException) {
                    throw e
                } catch (e: IOException) {
                    attempt++
                    if (attempt >= MAX_TRANSFER_ATTEMPTS) throw e
                    retryDelay(attempt)
                }
            }
            require(acc == total) { "Model size mismatch" }
            onProgress(ModelProgress.Verifying(m.role, m.name))
            val got = digest.digest().joinToString("") { "%02x".format(it.toInt() and 0xff) }
            require(got == m.sha256) { "sha256 mismatch" }
            val stagedAttrs = Files.readAttributes(tmp.toPath(), BasicFileAttributes::class.java, NOFOLLOW_LINKS)
            require(stagedAttrs.isRegularFile && !stagedAttrs.isSymbolicLink && stagedAttrs.size() == total) {
                "Model size mismatch"
            }
            require(sha256(tmp) { context.ensureActive() } == m.sha256) { "sha256 mismatch" }
            context.ensureActive()
            // Validate before publication; failed transfers must leave the previous model intact.
            ModelFileAccess.withStableNames { atomicMove(tmp, dest) }
            onFilePublished(m)
        } finally {
            tmp.delete()
        }
    }

    private fun openStagingChannelNoFollow(tmp: File, expectedOffset: Long): FileChannel {
        val path = tmp.toPath()
        val attrs = Files.readAttributes(path, BasicFileAttributes::class.java, NOFOLLOW_LINKS)
        require(attrs.isRegularFile && !attrs.isSymbolicLink) { "Staging model file is not a regular file" }
        val channel = FileChannel.open(path, StandardOpenOption.WRITE, NOFOLLOW_LINKS)
        try {
            val currentSize = channel.size()
            if (expectedOffset > 0L) {
                require(currentSize >= expectedOffset) { "Staging model file truncated unexpectedly" }
                if (currentSize != expectedOffset) {
                    channel.truncate(expectedOffset)
                }
                channel.position(expectedOffset)
            } else {
                channel.truncate(0L)
                channel.position(0L)
            }
            return channel
        } catch (t: Throwable) {
            channel.close()
            throw t
        }
    }

    internal fun parseValidPartialContentRange(
        headerValue: String?,
        expectedStart: Long,
        expectedEnd: Long,
        expectedTotal: Long,
    ) {
        val raw = headerValue?.trim() ?: throw IllegalArgumentException("Missing Content-Range for HTTP 206")
        val match = CONTENT_RANGE_PATTERN.matchEntire(raw)
            ?: throw IllegalArgumentException("Invalid Content-Range for HTTP 206")
        val start = match.groupValues[1].toLongOrNull()
            ?: throw IllegalArgumentException("Invalid Content-Range start")
        val end = match.groupValues[2].toLongOrNull()
            ?: throw IllegalArgumentException("Invalid Content-Range end")
        val total = match.groupValues[3].toLongOrNull()
            ?: throw IllegalArgumentException("Invalid Content-Range total")
        require(start == expectedStart && end == expectedEnd && total == expectedTotal) {
            "Mismatched Content-Range for HTTP 206"
        }
    }

    internal fun validateModels(models: List<RemoteModel>) {
        require(models.size in 1..MAX_MODELS) { "Invalid model count" }
        require(models.map { it.name.lowercase() }.distinct().size == models.size) { "Duplicate model filename" }
        models.forEach { model ->
            require(model.name.length <= 128 && model.name.matches(Regex("[A-Za-z0-9][A-Za-z0-9_.-]*")) &&
                !model.name.contains("..")) { "Invalid model filename" }
            require(model.role.isNotBlank() && model.role.length <= 64) { "Invalid model role" }
            require(model.size in 1..MAX_MODEL_BYTES) { "Invalid model size" }
            require(model.sha256.matches(Regex("[a-f0-9]{64}"))) { "Invalid model checksum" }
            validateUrl(model.url)
        }
    }

    private fun validateUrl(value: String) {
        validateUrl(value.toHttpUrl())
    }

    private fun validateUrl(url: HttpUrl) {
        require(url.isHttps && url.username.isEmpty() && url.password.isEmpty() && url.fragment == null) {
            "Model URLs must use HTTPS without credentials or fragments"
        }
    }

    internal fun validateUrlAsIo(url: HttpUrl) {
        try {
            validateUrl(url)
        } catch (e: IllegalArgumentException) {
            throw IOException(e.message, e)
        }
    }

    private suspend fun <T> execute(httpClient: OkHttpClient, request: Request, block: (Response) -> T): T {
        currentCoroutineContext().ensureActive()
        val finished = CompletableDeferred<Result<T>>()
        val call = httpClient.newCall(request)
        call.enqueue(object : Callback {
            override fun onFailure(call: Call, e: IOException) {
                finished.complete(Result.failure(e))
            }

            override fun onResponse(call: Call, response: Response) {
                finished.complete(runCatching { response.use { block(it) } })
            }
        })
        try {
            return finished.await().getOrThrow()
        } finally {
            if (!finished.isCompleted) {
                call.cancel()
                // A response already writing a file must finish before this batch reports its terminal state.
                withContext(NonCancellable) { finished.join() }
            }
        }
    }

    private const val MAX_MANIFEST_BYTES = 1024L * 1024L
    private const val MAX_MODEL_BYTES = 1024L * 1024L * 1024L
    private const val MAX_MODELS = 64
    private const val MAX_TRANSFER_ATTEMPTS = 3
    private val CONTENT_RANGE_PATTERN = Regex("""bytes (\d+)-(\d+)/(\d+)""")

    /** 串流算 sha256（64KB buffer，不把整顆模型讀進 heap）。 */
    fun sha256(file: File): String = sha256(file) {}

    internal fun sha256(file: File, checkActive: () -> Unit): String {
        val path = file.toPath()
        require(Files.isRegularFile(path, NOFOLLOW_LINKS)) { "Invalid model file" }
        val md = MessageDigest.getInstance("SHA-256")
        Files.newInputStream(path, StandardOpenOption.READ, NOFOLLOW_LINKS).use { input ->
            val buf = ByteArray(1 shl 16)
            while (true) {
                checkActive()
                val read = input.read(buf)
                if (read < 0) break
                md.update(buf, 0, read)
            }
        }
        return md.digest().joinToString("") { "%02x".format(it.toInt() and 0xff) }
    }
}
