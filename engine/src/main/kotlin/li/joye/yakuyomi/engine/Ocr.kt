package li.joye.yakuyomi.engine

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Matrix
import android.graphics.Paint
import android.util.Log
import li.joye.yakuyomi.engine.OcrSelectionDiagnostics.EventType
import li.joye.yakuyomi.engine.OcrSelectionDiagnostics.InferRole
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.sync.Semaphore
import kotlinx.coroutines.sync.withPermit
import java.util.concurrent.locks.ReentrantReadWriteLock
import kotlin.concurrent.withLock
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * 48px CTC OCR（NCNN 後端）。
 *
 * ported from manga_translator/ocr/model_48px_ctc.py (+ ocr/common.py, utils/generic.py) @ d5a3eee
 *   裁切：sortPnts 定直/橫書 + get_transformed_region（findHomography→warpPerspective→48px 條，直書轉90°）
 *         此處用 Android Matrix.setPolyToPoly 取代 cv2 透視（§6）。
 *   前處理：(x-127.5)/127.5、NCHW、RGB。
 *   解碼：greedy CTC（blank=0、收合重複+去blank）→ 查字典。
 *   ignore_bubble（cfg.ignoreBubble，ported from utils/bubble.py）：跳過彩色/非氣泡 SFX 類文字。
 *   顏色 head 不採用（彩底太雜）；文字色改由 [Renderer] 取去字後背景亮度判黑/白。
 *
 * 推論只有 NCNN 一條路（[modelPath] 必須是 `.param`，parity/export_ocr_ncnn.py 轉出；ORT `.onnx` 路徑 2026-09-26 連同
 * ONNX Runtime 一起從引擎拔除——三顆模型全 NCNN）：
 *   · 寬度牆的繞法＝正弦位置編碼不烤進圖、當第二個輸入每條現算（[sinusoidalPe]，T=floor(W/4)−1），
 *     argmax／log_softmax 在 JNI 算完只回 idx+logp（[NcnnBackend.ocrCtc]），Kotlin 只做 CTC 收合（[ctcCollapse]）。
 *   · 精度＝混合精度優先：`<name>_mixed.ncnn.param`（backbone fp16、transformer+char_pred fp32，靠 per-layer featmask
 *     + 手插 Cast 層）與原 `<name>.ncnn.param` 共用同一份 `.bin`。[pickParam] 只在 fp16 storage 開且 CPU 有 asimdhp 時
 *     載 mixed，否則退回原 param（依 [OcrConfig.ncnnFp16Storage]／[OcrConfig.ncnnFp16Arith] 跑全 fp16 或 fp32）。
 *     真機 9 頁 242 行 A/B（真值 ORT fp32）：mixed 241、fp32 242、全 fp16 219（小假名讀錯）；mixed 比舊 ORT int8 快 ~23%。
 *   · 並發模式下 Net 以 1 緒建、逐條 forward 不進 ncnn 全域鎖（原因見 [NcnnBackend.ocrCtc]）。
 */
class Ocr(
    modelPath: String,
    private val dictionary: List<String>,
    private val cfg: OcrConfig,
    private val diagnostics: OcrSelectionDiagnostics?,
    ngramPath: String? = null,
) : OcrRecognizer, RuntimeInspectableOcr {

    /** Preserve the 4-argument diagnostic constructor signature verbatim. */
    constructor(
        modelPath: String,
        dictionary: List<String>,
        cfg: OcrConfig,
        diagnostics: OcrSelectionDiagnostics?,
    ) : this(modelPath, dictionary, cfg, diagnostics, null)

    /** Preserve the ordinary API without exposing the opt-in diagnostic collector in its signature. */
    constructor(
        modelPath: String,
        dictionary: List<String>,
        cfg: OcrConfig = OcrConfig(),
    ) : this(modelPath, dictionary, cfg, null, null)

    override val intentionalFilterContext: TranslationContext =
        TranslationContext.forOcrPolicy(cfg.ignoreBubble, cfg.horizontalContextPolicy, cfg.horizontalCropPolicy)

    /** 實際生效的精度組合："NCNN"（原 param：全 fp16／fp32 依 cfg）或 "NCNN-mixed"（無 adb 時由呼叫端寫進 log 確認）。 */
    val backend: String
    private val singleInputPpocrv6: Boolean
    private val languageModel: MangaNGram?
    private val ppocrDictionary: List<String>
    internal val isAidokuPpocrv6: Boolean get() = singleInputPpocrv6
    @Volatile
    private var ncnnHandle: Long = 0L
    private val handleLock = ReentrantReadWriteLock()
    // 並發模式：每行單緒（Net num_threads=1）、靠 N 行並發填核；序列模式：單行用滿 NUM_THREADS。
    private val threads = if (cfg.concurrent) 1 else NUM_THREADS
    // Instance-level semaphore so overlapping S1||S3 fragment reads and merged-line reads share one cap.
    private val ppocrSemaphore = Semaphore(cfg.concurrency.coerceAtLeast(1))

    init {
        require(modelPath.endsWith(".param")) {
            "OCR 模型只支援 NCNN `.param`（同名 `.ncnn.bin` 需在旁；ORT `.onnx` 路徑已拔除）：$modelPath"
        }
        require(dictionary.size in 1..NcnnBackend.OCR_MAX_VOCAB) {
            "OCR 字典大小無效：${dictionary.size}（允許 1..${NcnnBackend.OCR_MAX_VOCAB}）"
        }
        check(NcnnBackend.available) { "NCNN 原生庫未載入，無法 OCR" }
        // 兩份 param 共用同一份 .bin：不論給的是原版還是 _mixed，bin 都是「原版 param 去掉 .param 加 .bin」（與偵測／去字
        // 同一條命名規則：`<name>.ncnn.param` ↔ `<name>.ncnn.bin`）。路徑載入＝native 記憶體、不佔 JVM heap。
        val bin = baseParam(modelPath).removeSuffix(".param") + ".bin"
        // Resolve the lazy CPU capability probe before entering ModelFileAccess's short monitor.
        val cpuSupportsFp16 = NcnnBackend.cpuSupportsFp16
        lateinit var selected: Pair<String, Boolean>
        var hasIn1 = true
        ncnnHandle = NcnnBackend.createNetEx(
            selectParam = {
                selected = pickParam(modelPath)
                val (selectedParam, selectedMixed) = selected
                if (!selectedMixed && !java.io.File(selectedParam).exists()) {
                    // ModelSet 允許只有 mixed 版在場；但 mixed 的 Cast 層要 fp16 storage + asimdhp 才正確，條件不成立又沒原版可退
                    // → 與其載成垃圾（不 crash、OCR 全錯）不如明講。
                    error("缺 OCR 原版 param $selectedParam：只有 mixed 版、但目前不能用 mixed（ncnnMixed=${cfg.ncnnMixed} fp16Storage=${cfg.ncnnFp16Storage} cpuFp16=$cpuSupportsFp16）")
                }
                hasIn1 = paramDeclaresIn1Blob(selectedParam)
                selectedParam
            },
            binPath = bin,
            numThreads = threads,
            fp16Storage = cfg.ncnnFp16Storage,
            fp16Arith = cfg.ncnnFp16Arith,
        )
        singleInputPpocrv6 = !hasIn1
        ppocrDictionary = if (singleInputPpocrv6 && dictionary.size != AidokuResources.EXPECTED_PPOCRV6_DICT_SIZE &&
            dictionary.firstOrNull() == "<PAD>"
        ) {
            AidokuResources.ppocrv6Dictionary
        } else {
            dictionary
        }
        val (loadedBackend, loadedLm) = finishOcrConstruction(this) {
            val (param, mixed) = selected
            check(ncnnHandle != 0L) { "NCNN OCR 模型載入失敗：$param（bin=$bin）" }
            val variant = if (mixed) "NCNN-mixed" else "NCNN"
            val lmFile = if (singleInputPpocrv6) {
                ngramPath?.let { java.io.File(it) }?.takeIf(java.io.File::isFile)
                    ?: java.io.File(baseParam(modelPath)).parentFile
                        ?.resolve("manga_ngram_v03.bin")
                        ?.takeIf(java.io.File::isFile)
            } else {
                null
            }
            val lm = lmFile?.let(::tryLoadOptionalNGram)
            // 進診斷紀錄（fork 的 TraceLog 收 EngineTrace）：無 adb 也能確認產品實際載的是哪份 param／精度組合
            EngineTrace.log("ocr.load $variant ${java.io.File(param).name} ppocr=$singleInputPpocrv6 lm=${lm != null} threads=$threads fp16=${cfg.ncnnFp16Storage}/${cfg.ncnnFp16Arith} cpuFp16=$cpuSupportsFp16")
            Log.i(TAG, "NCNN ocr loaded $param (ppocr=$singleInputPpocrv6 lm=${lm != null} threads=$threads fp16 storage=${cfg.ncnnFp16Storage} arith=${cfg.ncnnFp16Arith} cpuFp16=$cpuSupportsFp16 mixed=$mixed)")
            variant to lm
        }
        backend = loadedBackend
        languageModel = loadedLm
    }

    /** Explicit observation of this component, not a replay of pickParam against today's files. */
    @EngineRuntimeDiagnosticsApi
    override fun runtimeDiagnostics(): OcrRuntimeSnapshot = handleLock.readLock().withLock {
        OcrRuntimeSnapshot(
            configuration = cfg.configurationDiagnostics(),
            variant = when (backend) {
                "NCNN" -> OcrRuntimeVariant.BASE
                "NCNN-mixed" -> OcrRuntimeVariant.MIXED
                else -> error("Unsupported OCR runtime backend")
            },
            requestedThreads = threads,
            alphabet = RuntimeAlphabetDigest.snapshot(dictionary),
            net = observeRuntimeNet(ncnnHandle),
        )
    }

    /** 給的是 `_mixed` 就還原成原版 param 路徑，否則原樣。 */
    private fun baseParam(given: String): String =
        if (given.endsWith(MIXED_SUFFIX)) given.removeSuffix(MIXED_SUFFIX) + ".ncnn.param" else given

    /**
     * 決定實際載哪份 param：`<name>.ncnn.param`（全域精度）或 `<name>_mixed.ncnn.param`（backbone fp16、transformer fp32，
     * parity/export_ocr_ncnn.py write_mixed_param）。兩份共用 `<name>.ncnn.bin`。
     * mixed 的前提＝[OcrConfig.ncnnMixed] 且 fp16 storage 開且 CPU 有 asimdhp：mixed param 裡的 Cast 層宣告「進來的是
     * fp16」，任一條件不成立時 conv 吐的是 fp32、Cast 會靜默讀成垃圾（不 crash、OCR 全錯）→ 一律退回原 param。
     * 給的是哪一份都行（sandbox A/B 會直接指 mixed）；回 (param 路徑, 是否 mixed)。
     */
    private fun pickParam(given: String): Pair<String, Boolean> {
        val base = baseParam(given)
        val mixedPath = base.removeSuffix(".ncnn.param").removeSuffix(".param") + MIXED_SUFFIX
        val canMixed = cfg.ncnnMixed && cfg.ncnnFp16Storage && NcnnBackend.cpuSupportsFp16
        val useMixed = canMixed && java.io.File(mixedPath).exists()
        if (given.endsWith(MIXED_SUFFIX) && !useMixed) {
            Log.w(TAG, "指定 mixed param 但條件不符（mixed=${cfg.ncnnMixed} fp16Storage=${cfg.ncnnFp16Storage} cpuFp16=${NcnnBackend.cpuSupportsFp16}），退回 $base")
        }
        return if (useMixed) mixedPath to true else base to false
    }

    /**
     * 對每條文字行做 OCR，就地填入 direction 與 text。右側白邊：橫書 [PAD_MARGIN]、旋轉後直書 32px，避免 CTC 截尾字。
     * [OcrConfig.concurrent]＝true：多行並發（小圖塊吃不滿 intra-op→改單緒、並發填核，見 init）；false：逐行序列（現狀）。
     * 批次 padding 已否決（寬度差→padding 浪費）；此處是「並發」（零 padding），與批次不同。
     */
    override suspend fun recognize(page: Bitmap, lines: List<TextLine>): Set<TextLine> =
        recognize(page, lines, cfg.useBicubic)

    suspend fun recognize(
        page: Bitmap,
        lines: List<TextLine>,
        bicubic: Boolean,
    ): Set<TextLine> {
        val context = currentCoroutineContext()
        return AnalysisRgb.acquire(page) { context.ensureActive() }.use { input ->
            recognizeAnalysis(input, lines.filter { isValidQuad(it.quad) }, bicubic)
        }
    }

    private fun isValidQuad(quad: List<Pt>): Boolean =
        quad.size == 4 && quad.all { it.x.isFinite() && it.y.isFinite() }

    /** Borrow a page-owned RGB view rather than scanning the same opaque page for every stage. */
    internal suspend fun recognizeAnalysis(
        input: AnalysisRgb,
        lines: List<TextLine>,
        bicubic: Boolean = cfg.useBicubic,
        siblingQuads: List<List<Pt>>? = null,
    ): Set<TextLine> = coroutineScope {
        if (singleInputPpocrv6) {
            return@coroutineScope recognizeAnalysisPpocr(input, lines)
        }
        val page = input.bitmap
        val call = diagnostics?.beginCall()
        val attempts = ocrRecoveryAttempts(cfg.stripPad, bicubic)
        val allQuads = siblingQuads ?: lines.map { it.quad }
        suspend fun recognizeLine(index: Int, line: TextLine): TextLine? {
            val trace = call?.line(index)
            val preexisting = line.text.isNotBlank()
            var acceptedProb = 0f
            val scratch = OcrLineScratch()
            if (trace == null) {
                val kept = recognizeWithRecovery(line, attempts) { attempt, checkIgnore ->
                    recognizeOne(page, line, attempt.bicubic, attempt.stripPad, checkIgnore, null, scratch) { prob ->
                        acceptedProb = prob
                    }
                }
                recoverSlantedReversedLine(page, line, kept, preexisting, acceptedProb, bicubic, null, scratch)
                recoverAxisAwareLine(page, line, kept, attempts, null, scratch)
                recoverOrthogonalLine(page, line, kept, null, scratch)
                recoverSiblingDeoverlapLine(page, line, allQuads, kept, null, scratch)
                recoverInvertedLine(page, line, kept, null, scratch)
                return if (kept) line else null
            }
            var kept = false
            var slantedReversed = false
            var axisRecovered = false
            var orthogonalRecovered = false
            var siblingRecovered = false
            var polarityRecovered = false
            var failure: Throwable? = null
            try {
                trace.captureInputGeometry(line.quad, line.score)
                kept = recognizeWithRecovery(line, attempts) { attempt, checkIgnore ->
                    trace.startAttempt(attempt.stripPad, attempt.bicubic)
                    val ignored = try {
                        recognizeOne(page, line, attempt.bicubic, attempt.stripPad, checkIgnore, trace, scratch) { prob ->
                            acceptedProb = prob
                        }
                    } catch (error: Throwable) {
                        trace.record {
                            trace.event(EventType.ATTEMPT_END, reason = "error", errorClass = error.javaClass.name)
                        }
                        throw error
                    }
                    trace.record {
                        trace.event(
                            EventType.ATTEMPT_END,
                            reason = when { ignored -> "ignored"; line.text.isNotBlank() -> "accepted"; else -> "blank" },
                            text = line.text, direction = line.direction, accepted = line.text.isNotBlank(),
                            intentionallyKept = ignored,
                        )
                    }
                    ignored
                }
                slantedReversed = recoverSlantedReversedLine(
                    page,
                    line,
                    kept,
                    preexisting,
                    acceptedProb,
                    bicubic,
                    trace,
                    scratch,
                )
                axisRecovered = recoverAxisAwareLine(page, line, kept, attempts, trace, scratch)
                orthogonalRecovered = recoverOrthogonalLine(page, line, kept, trace, scratch)
                siblingRecovered = recoverSiblingDeoverlapLine(page, line, allQuads, kept, trace, scratch)
                polarityRecovered = recoverInvertedLine(page, line, kept, trace, scratch)
                return if (kept) line else null
            } catch (error: Throwable) {
                failure = error
                throw error
            } finally {
                trace.record {
                    trace.event(
                        EventType.LINE_END,
                        reason = when {
                            failure != null -> "error"
                            kept -> "ignored"
                            slantedReversed -> "slanted-reverse-recovery"
                            axisRecovered -> "axis-aware-recovery"
                            orthogonalRecovered -> "orthogonal-orientation-recovery"
                            siblingRecovered -> "sibling-deoverlap-recovery"
                            polarityRecovered -> "polarity-agreement"
                            trace.attemptIndex < 0 -> "preexisting"
                            line.text.isNotBlank() -> "accepted"
                            else -> "exhausted"
                        },
                        text = line.text, direction = line.direction, accepted = line.text.isNotBlank(),
                        intentionallyKept = kept, errorClass = failure?.javaClass?.name,
                    )
                }
            }
        }
        var failure: Throwable? = null
        try {
            if (cfg.concurrent && lines.size > 1) {
                val sem = ppocrSemaphore
                lines.mapIndexed { index, line ->
                    async(Dispatchers.Default) { sem.withPermit { recognizeLine(index, line) } }
                }.awaitAll().filterNotNull().toSet()
            } else {
                lines.mapIndexedNotNull { index, line -> recognizeLine(index, line) }.toSet()
            }
        } catch (error: Throwable) {
            failure = error
            throw error
        } finally {
            call?.finish(failure)
        }
    }

    /**
     * 暖機：對空白 strip 跑一次 OCR，讓 NCNN 首次 forward 的一次性配置（blob／workspace allocator、共用 PE 表 lazy 建表）
     * 先在單緒做完。併發翻多頁前先呼叫一次；strip 內容不重要（只為觸發一次 forward）。
     * Normal return requires this warm-up forward to complete. Failures reach the lifetime owner,
     * which decides whether an ordinary failure permits a cold, serialized fallback.
     */
    override fun warmUp() {
        if (singleInputPpocrv6) {
            val w = 160
            val h = AidokuPpocrRecognizer.TARGET_HEIGHT
            val t = (w + 3) / 8
            val chw = FloatArray(3 * h * w)
            val topIds = IntArray(t * NcnnBackend.PPOCR_TOP_K)
            val topProbs = FloatArray(t * NcnnBackend.PPOCR_TOP_K)
            forwardPpocrTop4(chw, w, h, t, topIds, topProbs)
            return
        }
        val strip = Bitmap.createBitmap(160, cfg.textHeight, Bitmap.Config.ARGB_8888)
        try {
            infer(stripToChw(strip))
        } finally {
            strip.recycle()
        }
    }

    /**
     * Aidoku V2 Stage S3 line recognition on assembled [AidokuLine]s:
     * LPT (longest width first) scheduling across [OcrConfig.concurrency], exact BGR homography warp,
     * [NcnnBackend.ocrPpocrTop4], first-emission CTC collapse + [MangaNGram] visually-gated arbitration.
     */
    internal suspend fun recognizeAidokuLines(
        input: AnalysisRgb,
        lines: List<AidokuLine>,
    ): List<AidokuLine> = coroutineScope {
        if (lines.isEmpty()) return@coroutineScope emptyList()
        val page = input.bitmap
        val plans = Array(lines.size) { idx -> AidokuPpocrRecognizer.plan(lines[idx].polygon) }
        val order = lines.indices.filter { plans[it] != null }
            .sortedWith { a, b ->
                val wa = plans[a]!!.bucketWidth
                val wb = plans[b]!!.bucketWidth
                if (wa != wb) wb.compareTo(wa) else b.compareTo(a)
            }
        if (order.isEmpty()) return@coroutineScope emptyList()

        val reads = arrayOfNulls<AidokuPpocrRecognizer.DecodedRead>(lines.size)
        suspend fun runOne(index: Int) {
            currentCoroutineContext().ensureActive()
            val plan = plans[index] ?: return
            val tensor = AidokuPpocrRecognizer.prepareFromBitmap(page, plan) ?: return
            val topIds = IntArray(tensor.timeSteps * NcnnBackend.PPOCR_TOP_K)
            val topProbs = FloatArray(tensor.timeSteps * NcnnBackend.PPOCR_TOP_K)
            forwardPpocrTop4(tensor.chw, tensor.bucketWidth, AidokuPpocrRecognizer.TARGET_HEIGHT, tensor.timeSteps, topIds, topProbs)
            reads[index] = AidokuPpocrRecognizer.decodeTop4(
                topIds = topIds,
                topProbs = topProbs,
                timeSteps = tensor.timeSteps,
                dictionary = ppocrDictionary,
                languageModel = languageModel,
            )
        }

        if (cfg.concurrent && order.size > 1) {
            order.map { idx ->
                async(Dispatchers.Default) {
                    ppocrSemaphore.withPermit { runOne(idx) }
                }
            }.awaitAll()
        } else {
            for (idx in order) runOne(idx)
        }

        // Aidoku V2's S3 recognition floor is 0.30; lines in [0.30, cfg.minProb) still pass through
        // S3/S4 grouping so Pipeline can record them as OCR_PENDING (Partial) rather than dropping them.
        val minConf = kotlin.math.min(0.30, cfg.minProb.toDouble())
        val minLen = cfg.minTextLength.coerceAtLeast(0)
        val accepted = ArrayList<AidokuLine>(lines.size)
        for (i in lines.indices) {
            val read = reads[i] ?: continue
            if (read.text.isNotEmpty() && read.text.length >= minLen && read.confidence >= minConf) {
                accepted.add(
                    lines[i].copy(
                        text = read.text,
                        confidence = read.confidence.toFloat(),
                    ),
                )
            }
        }
        accepted
    }

    /** Reads a single Aidoku V2 polygon crop with per-character CTC emission spans (used for S4 ruby reread). */
    internal suspend fun recognizeAidokuCharacters(
        input: AnalysisRgb,
        polygon: List<Pt>,
    ): AidokuPpocrRecognizer.CharacterRead? {
        currentCoroutineContext().ensureActive()
        val plan = AidokuPpocrRecognizer.plan(polygon) ?: return null
        if (plan.resizedWidth <= 0) return null
        val tensor = AidokuPpocrRecognizer.prepareFromBitmap(input.bitmap, plan) ?: return null
        val topIds = IntArray(tensor.timeSteps * NcnnBackend.PPOCR_TOP_K)
        val topProbs = FloatArray(tensor.timeSteps * NcnnBackend.PPOCR_TOP_K)
        ppocrSemaphore.withPermit {
            forwardPpocrTop4(
                tensor.chw,
                tensor.bucketWidth,
                AidokuPpocrRecognizer.TARGET_HEIGHT,
                tensor.timeSteps,
                topIds,
                topProbs,
            )
        }
        return AidokuPpocrRecognizer.decodeTop4WithSpans(
            topIds = topIds,
            topProbs = topProbs,
            timeSteps = tensor.timeSteps,
            bucketWidth = tensor.bucketWidth,
            resizedWidth = tensor.resizedWidth,
            dictionary = ppocrDictionary,
            languageModel = languageModel,
            rotatedCounterClockwise = tensor.rotatedCounterClockwise,
        )
    }

    private suspend fun recognizeAnalysisPpocr(
        input: AnalysisRgb,
        lines: List<TextLine>,
    ): Set<TextLine> = coroutineScope {
        val page = input.bitmap
        val call = diagnostics?.beginCall()
        var failure: Throwable? = null
        try {
            suspend fun processLine(index: Int, line: TextLine): TextLine? {
                currentCoroutineContext().ensureActive()
                val trace = call?.line(index)
                var lineFailure: Throwable? = null
                var kept = false
                try {
                    trace?.captureInputGeometry(line.quad, line.score)
                    if (line.text.isNotBlank()) return null
                    trace?.startAttempt(0, true)
                    val plan = AidokuPpocrRecognizer.plan(line.quad)
                    if (plan != null) {
                        if (line.direction.isEmpty()) {
                            val b = AidokuRect.fromPoints(line.quad)
                            line.direction = if (b.height >= b.width) "v" else "h"
                        }
                        if (cfg.ignoreBubble in 1..50 && shouldIgnoreBubbleOnQuad(page, line.quad, cfg.ignoreBubble)) {
                            kept = true
                        } else {
                            val tensor = AidokuPpocrRecognizer.prepareFromBitmap(page, plan)
                            if (tensor != null) {
                                val topIds = IntArray(tensor.timeSteps * NcnnBackend.PPOCR_TOP_K)
                                val topProbs = FloatArray(tensor.timeSteps * NcnnBackend.PPOCR_TOP_K)
                                forwardPpocrTop4(
                                    tensor.chw,
                                    tensor.bucketWidth,
                                    AidokuPpocrRecognizer.TARGET_HEIGHT,
                                    tensor.timeSteps,
                                    topIds,
                                    topProbs,
                                )
                                val decoded = AidokuPpocrRecognizer.decodeTop4(
                                    topIds = topIds,
                                    topProbs = topProbs,
                                    timeSteps = tensor.timeSteps,
                                    dictionary = ppocrDictionary,
                                    languageModel = languageModel,
                                )
                                if (decoded.text.isNotBlank() &&
                                    decoded.text.length >= cfg.minTextLength &&
                                    decoded.confidence >= cfg.minProb.toDouble()
                                ) {
                                    line.text = decoded.text
                                }
                            }
                        }
                    }
                    trace?.record {
                        trace.event(
                            EventType.ATTEMPT_END,
                            reason = when {
                                kept -> "ignored"
                                line.text.isNotBlank() -> "accepted"
                                else -> "blank"
                            },
                            text = line.text,
                            direction = line.direction,
                            accepted = line.text.isNotBlank(),
                            intentionallyKept = kept,
                        )
                    }
                    return if (kept) line else null
                } catch (err: Throwable) {
                    lineFailure = err
                    trace?.record {
                        trace.event(EventType.ATTEMPT_END, reason = "error", errorClass = err.javaClass.name)
                    }
                    throw err
                } finally {
                    trace?.record {
                        trace.event(
                            EventType.LINE_END,
                            reason = when {
                                lineFailure != null -> "error"
                                kept -> "ignored"
                                trace.attemptIndex < 0 -> "preexisting"
                                line.text.isNotBlank() -> "accepted"
                                else -> "exhausted"
                            },
                            text = line.text,
                            direction = line.direction,
                            accepted = line.text.isNotBlank(),
                            intentionallyKept = kept,
                            errorClass = lineFailure?.javaClass?.name,
                        )
                    }
                }
            }

            if (cfg.concurrent && lines.size > 1) {
                val sem = ppocrSemaphore
                lines.mapIndexed { idx, line ->
                    async(Dispatchers.Default) { sem.withPermit { processLine(idx, line) } }
                }.awaitAll().filterNotNull().toSet()
            } else {
                lines.mapIndexedNotNull { idx, line -> processLine(idx, line) }.toSet()
            }
        } catch (err: Throwable) {
            failure = err
            throw err
        } finally {
            call?.finish(failure)
        }
    }

    private fun shouldIgnoreBubbleOnQuad(page: Bitmap, quad: List<Pt>, ignoreBubble: Int): Boolean {
        if (quad.isEmpty()) return false
        val x0 = floor(quad.minOf { it.x }).toInt().coerceIn(0, page.width - 1)
        val y0 = floor(quad.minOf { it.y }).toInt().coerceIn(0, page.height - 1)
        val x1 = ceil(quad.maxOf { it.x }).toInt().coerceIn(x0 + 1, page.width)
        val y1 = ceil(quad.maxOf { it.y }).toInt().coerceIn(y0 + 1, page.height)
        val w = x1 - x0
        val h = y1 - y0
        if (w < 4 || h < 4) return false
        val px = IntArray(w * h)
        page.getPixels(px, 0, w, x0, y0, w, h)
        return isIgnore(StripBuffer(px, w, h, grayscale = false), ignoreBubble)
    }

    private fun forwardPpocrTop4(
        chw: FloatArray,
        w: Int,
        h: Int,
        t: Int,
        topIds: IntArray,
        topProbs: FloatArray,
    ) {
        val rc = handleLock.readLock().withLock {
            check(ncnnHandle != 0L) { "OCR model is closed" }
            NcnnBackend.ocrPpocrTop4(
                handle = ncnnHandle,
                chw = chw,
                w = w,
                h = h,
                t = t,
                maxVocab = ppocrDictionary.size + 1,
                topIds = topIds,
                topProbs = topProbs,
                serialize = !cfg.concurrent,
            )
        }
        check(rc == t) {
            "NCNN OCR PP-OCRv6 forward failed: rc=$rc expectedT=$t w=$w h=$h vocab=${ppocrDictionary.size + 1}"
        }
    }

    private fun paramDeclaresIn1Blob(paramPath: String): Boolean {
        val f = java.io.File(paramPath)
        if (!f.isFile) return true
        return f.bufferedReader(Charsets.UTF_8).useLines { seq ->
            seq.take(32).any { line ->
                val trimmed = line.trim()
                trimmed.startsWith("Input ") && trimmed.split(Regex("\\s+")).contains("in1")
            }
        }
    }

    /**
     * Steeply slanted horizontal lines tilted past -45 degrees CCW are ordered as vertical
     * top-right to bottom-left by sortPnts and rotated upside down. Re-read only those elongated
     * ambiguous quads with the warped strip reversed 180 degrees.
     */
    private suspend fun recoverSlantedReversedLine(
        page: Bitmap,
        line: TextLine,
        intentionallyKept: Boolean,
        preexisting: Boolean,
        acceptedProb: Float,
        bicubic: Boolean,
        trace: OcrSelectionDiagnostics.LineTrace?,
        scratch: OcrLineScratch,
    ): Boolean {
        if (intentionallyKept || preexisting) return false
        if (canSkipReversedSlantedRead(line.text, acceptedProb, cfg.minProb)) return false
        val basePad = cfg.stripPad.coerceAtLeast(0)
        val quad = if (basePad > 0) expandQuad(line.quad, basePad, page.width, page.height) else line.quad
        val (ordered, isV) = sortPnts(quad)
        if (!isSlantedVerticalReverseCandidate(ordered, isV)) return false
        return recoverSlantedReversedOcr(line, intentionallyKept, preexisting, acceptedProb, cfg.minProb) {
            val candidate = TextLine(line.quad, line.score).apply { direction = line.direction }
            var prediction: OcrSlantedReverseCandidate? = null
            trace?.startSlantedReverseAttempt(basePad)
            try {
                recognizeOrderedQuad(
                    page = page,
                    line = candidate,
                    ordered = ordered,
                    isV = true,
                    stripPad = basePad,
                    bicubic = bicubic,
                    checkIgnore = false,
                    trace = trace,
                    invertSource = false,
                    reverseStrip = true,
                    scratch = scratch,
                ) { text, probability, sourceQuad ->
                    prediction = OcrSlantedReverseCandidate(text, candidate.direction, probability, sourceQuad)
                }
            } catch (error: Throwable) {
                trace?.record {
                    trace.event(EventType.ATTEMPT_END, reason = "error", errorClass = error.javaClass.name)
                }
                throw error
            }
            val observed = prediction
            val accepted = observed != null && shouldPreferReversedSlantedRead(
                originalText = line.text,
                originalProb = acceptedProb,
                reversedText = observed.text,
                reversedProb = observed.probability,
                minProbability = cfg.minProb,
            )
            trace?.record {
                trace.event(
                    EventType.ATTEMPT_END,
                    reason = if (accepted) "slanted-reverse-accepted" else "slanted-reverse-rejected",
                    text = observed?.text.orEmpty(),
                    direction = candidate.direction,
                    probabilityBits = observed?.probability?.toRawBits(),
                    accepted = accepted,
                    intentionallyKept = false,
                )
            }
            observed
        }
    }

    /** Only an exhausted line may receive one reading-axis-expanded crop attempt. */
    private suspend fun recoverAxisAwareLine(
        page: Bitmap,
        line: TextLine,
        intentionallyKept: Boolean,
        ordinaryAttempts: List<OcrAttempt>,
        trace: OcrSelectionDiagnostics.LineTrace?,
        scratch: OcrLineScratch,
    ): Boolean {
        if (intentionallyKept || line.text.isNotBlank()) return false
        val priorOrderedQuads = ordinaryAttempts.map { attempt ->
            val quad = if (attempt.stripPad > 0) {
                expandQuad(line.quad, attempt.stripPad, page.width, page.height)
            } else {
                line.quad
            }
            sortPnts(quad).first
        }
        val plan = buildAxisAwareRecoveryCrop(
            sourceQuad = line.quad,
            priorOrderedQuads = priorOrderedQuads,
            configuredStripPad = cfg.stripPad,
            pageWidth = page.width,
            pageHeight = page.height,
            orderQuad = ::sortPnts,
        ) ?: return false
        return recoverAxisAwareOcr(line, intentionallyKept, cfg.minProb) {
            val candidate = TextLine(line.quad, line.score).apply { direction = line.direction }
            var prediction: OcrAxisAwareCandidate? = null
            trace?.startAxisAwareAttempt(plan.readingPad)
            try {
                recognizeOrderedQuad(
                    page = page,
                    line = candidate,
                    ordered = plan.orderedQuad,
                    isV = plan.isVertical,
                    stripPad = plan.readingPad,
                    bicubic = true,
                    checkIgnore = false,
                    trace = trace,
                    invertSource = false,
                    scratch = scratch,
                ) { text, probability, sourceQuad ->
                    prediction = OcrAxisAwareCandidate(text, candidate.direction, probability, sourceQuad)
                }
            } catch (error: Throwable) {
                trace?.record {
                    trace.event(EventType.ATTEMPT_END, reason = "error", errorClass = error.javaClass.name)
                }
                throw error
            }
            val observed = prediction
            val accepted = observed != null &&
                acceptsAxisAwareOcrCandidate(observed, cfg.minProb) &&
                !isNearSquareRotationNoise(observed.text, line.quad)
            trace?.record {
                trace.event(
                    EventType.ATTEMPT_END,
                    reason = if (accepted) "axis-aware-accepted" else "axis-aware-rejected",
                    text = observed?.text.orEmpty(),
                    direction = candidate.direction,
                    probabilityBits = observed?.probability?.toRawBits(),
                    accepted = accepted,
                    intentionallyKept = false,
                )
            }
            observed
        }
    }

    /** Only an exhausted near-square line may receive one orthogonal-orientation crop attempt. */
    private suspend fun recoverOrthogonalLine(
        page: Bitmap,
        line: TextLine,
        intentionallyKept: Boolean,
        trace: OcrSelectionDiagnostics.LineTrace?,
        scratch: OcrLineScratch,
    ): Boolean {
        if (intentionallyKept || line.text.isNotBlank()) return false
        val plan = buildOrthogonalRecoveryCrop(
            sourceQuad = line.quad,
            configuredStripPad = cfg.stripPad,
            pageWidth = page.width,
            pageHeight = page.height,
            orderQuad = ::sortPnts,
        ) ?: return false
        return recoverOrthogonalOcr(line, intentionallyKept, cfg.minProb) {
            val candidate = TextLine(line.quad, line.score).apply { direction = line.direction }
            var prediction: OcrOrthogonalCandidate? = null
            val cropQuad = tightenOrthogonalCrossAxis(page, plan.orderedQuad, plan.isVertical, plan.stripPad)
            trace?.startOrthogonalAttempt(plan.stripPad)
            try {
                recognizeOrderedQuad(
                    page = page,
                    line = candidate,
                    ordered = cropQuad,
                    isV = plan.isVertical,
                    stripPad = plan.stripPad,
                    bicubic = true,
                    checkIgnore = false,
                    trace = trace,
                    invertSource = false,
                    scratch = scratch,
                ) { text, probability, sourceQuad ->
                    prediction = OcrOrthogonalCandidate(text, candidate.direction, probability, sourceQuad)
                }
            } catch (error: Throwable) {
                trace?.record {
                    trace.event(EventType.ATTEMPT_END, reason = "error", errorClass = error.javaClass.name)
                }
                throw error
            }
            val observed = prediction
            val accepted = observed != null && acceptsOrthogonalOcrCandidate(observed, cfg.minProb)
            trace?.record {
                trace.event(
                    EventType.ATTEMPT_END,
                    reason = if (accepted) "orthogonal-accepted" else "orthogonal-rejected",
                    text = observed?.text.orEmpty(),
                    direction = candidate.direction,
                    probabilityBits = observed?.probability?.toRawBits(),
                    accepted = accepted,
                    intentionallyKept = false,
                )
            }
            observed
        }
    }

    private fun tightenOrthogonalCrossAxis(
        page: Bitmap,
        ordered: List<Pt>,
        isV: Boolean,
        stripPad: Int,
    ): List<Pt> {
        val pw = page.width
        val ph = page.height
        if (pw < 2 || ph < 2 || ordered.size != 4 || ordered.any { !it.x.isFinite() || !it.y.isFinite() }) {
            return ordered
        }
        val x0 = floor(ordered.minOf { it.x }).toInt().coerceIn(0, pw - 1)
        val y0 = floor(ordered.minOf { it.y }).toInt().coerceIn(0, ph - 1)
        val x1 = ceil(ordered.maxOf { it.x }).toInt().coerceIn(0, pw - 1)
        val y1 = ceil(ordered.maxOf { it.y }).toInt().coerceIn(0, ph - 1)
        val rw = x1 - x0 + 1
        val rh = y1 - y0 + 1
        if (rw < 2 || rh < 2) return ordered
        val pixels = IntArray(rw * rh)
        page.getPixels(pixels, 0, rw, x0, y0, rw, rh)
        return tightenOrthogonalCrossAxisQuad(
            argbPixels = pixels,
            stride = rw,
            offsetX = x0,
            offsetY = y0,
            regionWidth = rw,
            regionHeight = rh,
            orderedQuad = ordered,
            isVertical = isV,
            stripPad = stripPad,
        )
    }

    /** Only an exhausted line overlapped by a same-direction sibling may receive one de-overlapped crop attempt. */
    private suspend fun recoverSiblingDeoverlapLine(
        page: Bitmap,
        line: TextLine,
        allQuads: List<List<Pt>>,
        intentionallyKept: Boolean,
        trace: OcrSelectionDiagnostics.LineTrace?,
        scratch: OcrLineScratch,
    ): Boolean {
        if (intentionallyKept || line.text.isNotBlank()) return false
        val plan = buildSiblingDeoverlapRecoveryCrop(
            sourceQuad = line.quad,
            siblingQuads = allQuads,
            configuredStripPad = cfg.stripPad,
            pageWidth = page.width,
            pageHeight = page.height,
            orderQuad = ::sortPnts,
        ) ?: return false
        return recoverSiblingDeoverlapOcr(line, intentionallyKept, cfg.minProb) {
            val candidate = TextLine(line.quad, line.score).apply { direction = line.direction }
            var prediction: OcrSiblingDeoverlapCandidate? = null
            trace?.startSiblingDeoverlapAttempt(plan.stripPad)
            try {
                recognizeOrderedQuad(
                    page = page,
                    line = candidate,
                    ordered = plan.orderedQuad,
                    isV = plan.isVertical,
                    stripPad = plan.stripPad,
                    bicubic = true,
                    checkIgnore = false,
                    trace = trace,
                    invertSource = false,
                    scratch = scratch,
                ) { text, probability, sourceQuad ->
                    prediction = OcrSiblingDeoverlapCandidate(text, candidate.direction, probability, sourceQuad)
                }
            } catch (error: Throwable) {
                trace?.record {
                    trace.event(EventType.ATTEMPT_END, reason = "error", errorClass = error.javaClass.name)
                }
                throw error
            }
            val observed = prediction
            val accepted = observed != null && acceptsSiblingDeoverlapOcrCandidate(observed, cfg.minProb)
            trace?.record {
                trace.event(
                    EventType.ATTEMPT_END,
                    reason = if (accepted) "sibling-deoverlap-accepted" else "sibling-deoverlap-rejected",
                    text = observed?.text.orEmpty(),
                    direction = candidate.direction,
                    probabilityBits = observed?.probability?.toRawBits(),
                    accepted = accepted,
                    intentionallyKept = false,
                )
            }
            observed
        }
    }

    /** Only an exhausted line may receive two high-confidence inverted-crop candidates. */
    private suspend fun recoverInvertedLine(
        page: Bitmap,
        line: TextLine,
        intentionallyKept: Boolean,
        trace: OcrSelectionDiagnostics.LineTrace?,
        scratch: OcrLineScratch,
    ): Boolean {
        if (intentionallyKept || line.text.isNotBlank()) return false
        return recoverInvertedOcr(line, intentionallyKept, cfg.stripPad, cfg.minProb) { pad ->
            val candidate = TextLine(line.quad, line.score).apply { direction = line.direction }
            var prediction: OcrPolarityCandidate? = null
            trace?.startInvertedAttempt(pad)
            try {
                recognizeOneFromSourceWithScratch(
                    page,
                    candidate,
                    true,
                    pad,
                    false,
                    trace,
                    true,
                    scratch = scratch,
                ) { text, probability, sourceQuad ->
                    prediction = OcrPolarityCandidate(text, candidate.direction, probability, sourceQuad)
                }
            } catch (error: Throwable) {
                trace?.record {
                    trace.event(EventType.ATTEMPT_END, reason = "error", errorClass = error.javaClass.name)
                }
                throw error
            }
            val observed = prediction
            trace?.record {
                trace.event(
                    EventType.ATTEMPT_END,
                    reason = if (observed != null && acceptsInvertedOcrCandidate(observed, cfg.minProb)) {
                        "polarity-qualified-awaiting-agreement"
                    } else {
                        "polarity-rejected"
                    },
                    text = observed?.text.orEmpty(), direction = candidate.direction,
                    probabilityBits = observed?.probability?.toRawBits(), accepted = false, intentionallyKept = false,
                )
            }
            observed
        }
    }

    /** 單行 OCR：裁切→前處理→CTC→填 text。thread-safe：只寫自己的 line、JNI forward 可並發（1 緒 Net 不進全域鎖）、其餘皆 local/唯讀。 */
    private suspend fun recognizeOne(
        page: Bitmap,
        line: TextLine,
        bicubic: Boolean,
        stripPad: Int,
        checkIgnore: Boolean,
        trace: OcrSelectionDiagnostics.LineTrace?,
        scratch: OcrLineScratch,
        onAcceptedProbability: ((Float) -> Unit)? = null,
    ): Boolean = recognizeOneFromSourceWithScratch(
        page,
        line,
        bicubic,
        stripPad,
        checkIgnore,
        trace,
        false,
        scratch = scratch,
        onAcceptedProbability = onAcceptedProbability,
        onPrediction = null,
    )

    private suspend fun recognizeOneFromSource(
        page: Bitmap,
        line: TextLine,
        bicubic: Boolean,
        stripPad: Int,
        checkIgnore: Boolean,
        trace: OcrSelectionDiagnostics.LineTrace?,
        invertSource: Boolean,
        onAcceptedProbability: ((Float) -> Unit)? = null,
        onPrediction: ((String, Float, List<Pt>) -> Unit)?,
    ): Boolean = recognizeOneFromSourceWithScratch(
        page = page,
        line = line,
        bicubic = bicubic,
        stripPad = stripPad,
        checkIgnore = checkIgnore,
        trace = trace,
        invertSource = invertSource,
        scratch = OcrLineScratch(),
        onAcceptedProbability = onAcceptedProbability,
        onPrediction = onPrediction,
    )

    private suspend fun recognizeOneFromSourceWithScratch(
        page: Bitmap,
        line: TextLine,
        bicubic: Boolean,
        stripPad: Int,
        checkIgnore: Boolean,
        trace: OcrSelectionDiagnostics.LineTrace?,
        invertSource: Boolean,
        scratch: OcrLineScratch,
        onAcceptedProbability: ((Float) -> Unit)? = null,
        onPrediction: ((String, Float, List<Pt>) -> Unit)?,
    ): Boolean {
        currentCoroutineContext().ensureActive()
        // ★ 先外擴、再 sortPnts：sortPnts 定的點序是 warp 要的，擴完才排才不會亂序（擴張本身不改直/橫書判定）。
        val quad = if (stripPad > 0) expandQuad(line.quad, stripPad, page.width, page.height) else line.quad
        val (ordered, isV) = sortPnts(quad)
        return recognizeOrderedQuad(
            page = page,
            line = line,
            ordered = ordered,
            isV = isV,
            stripPad = stripPad,
            bicubic = bicubic,
            checkIgnore = checkIgnore,
            trace = trace,
            invertSource = invertSource,
            scratch = scratch,
            onAcceptedProbability = onAcceptedProbability,
            onPrediction = onPrediction,
        )
    }

    private suspend fun recognizeOrderedQuad(
        page: Bitmap,
        line: TextLine,
        ordered: List<Pt>,
        isV: Boolean,
        stripPad: Int,
        bicubic: Boolean,
        checkIgnore: Boolean,
        trace: OcrSelectionDiagnostics.LineTrace?,
        invertSource: Boolean,
        reverseStrip: Boolean = false,
        scratch: OcrLineScratch,
        onAcceptedProbability: ((Float) -> Unit)? = null,
        onPrediction: ((String, Float, List<Pt>) -> Unit)?,
    ): Boolean {
        val context = currentCoroutineContext()
        context.ensureActive()
        line.direction = if (isV) "v" else "h"
        val strip = transformedStripFromSourceWithScratch(
            page = page,
            pts = ordered,
            isV = isV,
            th = cfg.textHeight,
            bicubic = bicubic,
            invertSource = invertSource,
            reverseStrip = reverseStrip,
            scratch = scratch,
        ) {
            context.ensureActive()
        }
        if (strip == null) {
            recordCrop(trace, ordered, stripPad, bicubic, line.direction, null, null)
            return false
        }
        recordCrop(trace, ordered, stripPad, bicubic, line.direction, strip.width, strip.height)
        if (checkIgnore && cfg.ignoreBubble in 1..50 && isIgnore(strip, cfg.ignoreBubble)) {
            return true
        }
        val (text, prob) = inferWithTerminalPunctuation(
            strip,
            isV,
            trace,
            allowVerticalWaveDash = !reverseStrip,
            scratch = scratch,
        )
        onPrediction?.invoke(text, prob, ordered)
        if (prob >= cfg.minProb &&
            !(onPrediction == null && isNearSquareRotationNoise(text, line.quad))
        ) {
            line.text = text // 低信心誤讀 → 丟
            if (text.isNotBlank()) onAcceptedProbability?.invoke(prob)
        }
        return false
    }

    private fun recordCrop(
        trace: OcrSelectionDiagnostics.LineTrace?,
        ordered: List<Pt>,
        stripPad: Int,
        bicubic: Boolean,
        direction: String,
        stripWidth: Int?,
        stripHeight: Int?,
    ) {
        trace?.record {
            trace.event(
                EventType.CROP, reason = if (stripWidth == null || stripHeight == null) "warp-null" else "warped",
                stripPad = stripPad, bicubic = bicubic, direction = direction,
                stripWidth = stripWidth, stripHeight = stripHeight,
                quadSha256 = OcrSelectionDiagnostics.floatBitsSha256(
                    FloatArray(ordered.size * 2) { index ->
                        if (index % 2 == 0) ordered[index / 2].x else ordered[index / 2].y
                    },
                ),
            )
        }
    }

    private class StripBuffer(
        val pixels: IntArray,
        val width: Int,
        val height: Int,
        val grayscale: Boolean,
    ) {
        fun cropWidth(newWidth: Int): StripBuffer {
            val out = IntArray(newWidth * height)
            for (y in 0 until height) {
                System.arraycopy(pixels, y * width, out, y * newWidth, newWidth)
            }
            return StripBuffer(out, newWidth, height, grayscale)
        }
    }

    /**
     * A small full stop can become an extra kana (or disappear) despite near-certain body tokens;
     * averaging CTC probabilities hides that weak terminal token. Only a detached, lower white
     * ring supplies punctuation evidence. Re-read its body and require exact prefix agreement,
     * so changing crop width cannot silently change a real は/ば/ぱ or any other body character.
     * Vertical/art/clipped/ambiguous marks retain the original model result.
     */
    private suspend fun inferWithTerminalPunctuation(
        strip: StripBuffer,
        isVertical: Boolean,
        trace: OcrSelectionDiagnostics.LineTrace?,
        allowVerticalWaveDash: Boolean = true,
        scratch: OcrLineScratch,
    ): Pair<String, Float> {
        currentCoroutineContext().ensureActive()
        // The rotated vertical strip needs more trailing CTC context: a real seven-kana line
        // lost its final い with 16px despite p>0.999, and retained it with 32px. This adds only
        // white tensor columns, never source pixels or inferred characters. Horizontal defaults to
        // guarded32 after paired native validation; explicit legacy16 remains available for rollback.
        val exactChwSize = trace != null
        val selected = if (isVertical) {
            trace?.contextRole(32)
            OcrContextPrediction(
                inferObserved(
                    stripBufferToChwWithMarginWithScratch(strip, 32, scratch, exactChwSize),
                    trace,
                    InferRole.PRIMARY,
                    32,
                ),
                32,
            )
        } else {
            inferHorizontalOcrContext(
                cfg.horizontalContextPolicy,
                strip.width,
                infer = { margin ->
                    val role = trace?.contextRole(margin) ?: InferRole.PRIMARY
                    inferObserved(
                        stripBufferToChwWithMarginWithScratch(strip, margin, scratch, exactChwSize),
                        trace,
                        role,
                        margin,
                    )
                },
                hasStemmedRing = {
                    val found = hasLowerTerminalRingWithUpperStem(strip.pixels, strip.width, strip.height)
                    trace?.stemEvaluated(found)
                    found
                },
            )
        }
        val original = selected.result
        trace?.record {
            val requested = if (isVertical) 32 else when (cfg.horizontalContextPolicy) {
                HorizontalOcrContextPolicy.LEGACY_16 -> 16
                HorizontalOcrContextPolicy.GUARDED_32 -> 32
                HorizontalOcrContextPolicy.GUARDED_48_DIAGNOSTIC -> 48
            }
            trace.event(
                EventType.CONTEXT,
                reason = when {
                    trace.contextCalls > 1 -> "stem-legacy16"
                    trace.firstMargin != requested -> "capacity-legacy16"
                    else -> "primary"
                },
                requestedMargin = requested, actualMargin = trace.firstMargin, selectedMargin = selected.rightMargin,
                stemEvaluation = trace.stemEvaluation, text = original.first, probabilityBits = original.second.toRawBits(),
            )
        }
        currentCoroutineContext().ensureActive()
        if (isVertical) {
            if (!allowVerticalWaveDash ||
                original.first.isEmpty() || original.second < cfg.minProb ||
                !OcrVerticalPunctuation.isCandidateText(original.first)
            ) {
                trace?.record {
                    trace.event(
                        EventType.TERMINAL,
                        reason = if (allowVerticalWaveDash) "vertical" else "vertical-reversed",
                        text = original.first,
                        probabilityBits = original.second.toRawBits(),
                    )
                }
                return original
            }
            return verifyVerticalWaveDash(strip, original, trace, scratch)
        }
        if (original.first.isEmpty() || original.first.endsWith("。") || original.second < cfg.minProb) {
            trace?.record {
                trace.event(
                    EventType.TERMINAL,
                    reason = when {
                        original.first.isEmpty() -> "empty"
                        original.first.endsWith("。") -> "already-full-stop"
                        else -> "low-probability"
                    },
                    text = original.first, probabilityBits = original.second.toRawBits(),
                )
            }
            return original
        }
        val pixels = strip.pixels
        val circle = OcrTerminalPunctuation.findCircle(pixels, strip.width, strip.height)
        if (circle == null) {
            trace?.record {
                trace.event(
                    EventType.TERMINAL, reason = "no-circle", text = original.first,
                    probabilityBits = original.second.toRawBits(),
                )
            }
            return original
        }
        val bodyStrip = if (circle.bodyEnd < strip.width) {
            strip.cropWidth(circle.bodyEnd)
        } else {
            // No column-wide cut: neighbouring glyphs may share the full stop's x coordinates.
            StripBuffer(
                OcrTerminalPunctuation.withoutCircle(pixels, circle),
                strip.width,
                strip.height,
                strip.grayscale,
            )
        }
        currentCoroutineContext().ensureActive()
        val body = inferObserved(
            stripBufferToChwWithMarginWithScratch(bodyStrip, selected.rightMargin, scratch, exactChwSize),
            trace,
            InferRole.BODY,
            selected.rightMargin,
        )
        currentCoroutineContext().ensureActive()
        if (body.second < cfg.minProb) {
            recordBodyDecision(trace, original, body, null, circle.bodyEnd, strip.width, "body-low-probability")
            return original
        }
        val corrected = OcrTerminalPunctuation.reconcile(original.first, body.first)
        if (corrected == null) {
            recordBodyDecision(trace, original, body, null, circle.bodyEnd, strip.width, "body-prefix-rejected")
            return original
        }
        EngineTrace.log("ocr.terminal-circle recovered width=${strip.width} bodyEnd=${circle.bodyEnd}")
        recordBodyDecision(trace, original, body, corrected, circle.bodyEnd, strip.width, "circle-corrected")
        return corrected to minOf(original.second, body.second)
    }

    private suspend fun verifyVerticalWaveDash(
        strip: StripBuffer,
        original: Pair<String, Float>,
        trace: OcrSelectionDiagnostics.LineTrace?,
        scratch: OcrLineScratch,
    ): Pair<String, Float> {
        val pixels = strip.pixels
        val parsed = OcrVerticalPunctuation.parseCandidate(original.first)
        val waveDash = parsed?.let {
            OcrVerticalPunctuation.findWaveDash(
                pixels,
                strip.width,
                strip.height,
                it.suffix,
                it.isKanaMisread,
            )
        }
        if (waveDash == null) {
            trace?.record {
                trace.event(
                    EventType.TERMINAL,
                    reason = "vertical-no-wave-dash",
                    text = original.first,
                    probabilityBits = original.second.toRawBits(),
                )
            }
            return original
        }
        val bodyStrip = if (waveDash.bodyEnd < strip.width) {
            strip.cropWidth(waveDash.bodyEnd)
        } else {
            StripBuffer(
                OcrVerticalPunctuation.withoutComponent(pixels, waveDash),
                strip.width,
                strip.height,
                strip.grayscale,
            )
        }
        currentCoroutineContext().ensureActive()
        val body = inferObserved(
            stripBufferToChwWithMarginWithScratch(bodyStrip, 32, scratch, trace != null),
            trace,
            InferRole.BODY,
            32,
        )
        currentCoroutineContext().ensureActive()
        if (body.second < cfg.minProb) {
            recordBodyDecision(
                trace,
                original,
                body,
                null,
                waveDash.bodyEnd,
                strip.width,
                "vertical-body-low-probability",
            )
            return original
        }
        val corrected = OcrVerticalPunctuation.reconcile(original.first, body.first)
        if (corrected == null) {
            recordBodyDecision(
                trace,
                original,
                body,
                null,
                waveDash.bodyEnd,
                strip.width,
                "vertical-body-prefix-rejected",
            )
            return original
        }
        EngineTrace.log("ocr.vertical-wave-dash recovered width=${strip.width} bodyEnd=${waveDash.bodyEnd}")
        recordBodyDecision(
            trace,
            original,
            body,
            corrected,
            waveDash.bodyEnd,
            strip.width,
            "vertical-wave-dash-corrected",
        )
        return corrected to minOf(original.second, body.second)
    }

    private fun recordBodyDecision(
        trace: OcrSelectionDiagnostics.LineTrace?,
        original: Pair<String, Float>,
        body: Pair<String, Float>,
        corrected: String?,
        bodyEnd: Int,
        stripWidth: Int,
        reason: String,
    ) {
        trace?.record {
            trace.event(
                EventType.TERMINAL, reason = reason, bodyMode = if (bodyEnd < stripWidth) "crop" else "remove-component",
                bodyEnd = bodyEnd, originalText = original.first, bodyText = body.first, correctedText = corrected,
                text = corrected ?: original.first,
                probabilityBits = (if (corrected == null) original.second else minOf(original.second, body.second)).toRawBits(),
            )
        }
    }

    /** 前處理好的一條：[chw]=[3,h,w]。 */
    private class Chw(val chw: FloatArray, val w: Int, val h: Int)

    /** Observation wraps, but never replaces or replays, the reflection-compatible infer(Chw). */
    private fun inferObserved(
        x: Chw,
        trace: OcrSelectionDiagnostics.LineTrace?,
        role: InferRole,
        margin: Int,
    ): Pair<String, Float> {
        val hash = trace.captureIfEnabled { OcrSelectionDiagnostics.floatBitsSha256(x.chw) }
        trace?.nativeStarted()
        val result = try {
            infer(x)
        } catch (error: Throwable) {
            trace?.record {
                trace.event(
                    EventType.INFER, role = role, actualMargin = margin, inputWidth = x.w, inputHeight = x.h,
                    chwSha256 = hash, reason = "error", errorClass = error.javaClass.name,
                )
            }
            throw error
        }
        trace?.nativeCompleted()
        trace?.record {
            trace.event(
                EventType.INFER, role = role, actualMargin = margin, inputWidth = x.w, inputHeight = x.h,
                chwSha256 = hash, reason = "completed", text = result.first, probabilityBits = result.second.toRawBits(),
            )
        }
        return result
    }

    /**
     * 一條 → (text, prob)。T=floor(W/4)−1（backbone 下採樣，parity 逐寬驗過），PE 用共用正弦表的前 T 列；JNI 回每時步
     * argmax+logp，這裡收合。超過模型 max_len 必須失敗，不能當空讀而把未翻頁標記完成。
     */
    private fun infer(x: Chw): Pair<String, Float> {
        checkedOcrInputWidth(x.w, 0)
        val t = x.w / 4 - 1
        if (t < 1) return "" to 0f
        val idx = IntArray(t)
        val logp = FloatArray(t)
        val rc = handleLock.readLock().withLock {
            NcnnBackend.ocrCtc(
                ncnnHandle,
                x.chw,
                x.w,
                x.h,
                PE,
                t,
                dictionary.size,
                idx,
                logp,
                serialize = threads > 1,
                emittedOnly = true,
            )
        }
        check(rc == t) { "NCNN OCR 失敗 rc=$rc（W=${x.w} T=$t）" }
        return ctcCollapse(idx, logp, t, dictionary)
    }

    /**
     * quad 四邊各外擴 [pad] px 供 OCR 裁切（[OcrConfig.stripPad]）：minAreaRect → w,h 各 +2*pad → corners → clamp 進圖內。
     * **只回新的點、不動 [TextLine.quad]** ⇒ 偵測框與去字遮罩（走 seg 筆畫）完全不受影響。
     * 對齊桌面 exp_pad.py:expand_quad（cv2.minAreaRect + boxPoints）。救「框太瘦把字切掉 → CTC 空讀 → 留原文不翻」。
     */
    private fun expandQuad(pts: List<Pt>, pad: Int, w: Int, h: Int): List<Pt> {
        val rect = Geometry.minAreaRect(pts) ?: return pts
        val legacy = rect.expand(pad.toFloat()).corners().map {
            Pt(it.x.coerceIn(0f, (w - 1).toFloat()), it.y.coerceIn(0f, (h - 1).toFloat()))
        }
        if (cfg.horizontalCropPolicy == HorizontalOcrCropPolicy.UNIFORM) return legacy
        // Explicit X4/Y2 diagnostics may change only configured4/attempt4 horizontal source crops.
        return selectHorizontalOcrCropQuad(
            pts, legacy, cfg.stripPad, pad, w, h, cfg.horizontalCropPolicy, ::sortPnts,
        )
    }

    /** 對齊 generic.py:sort_pnts —— 回傳排序後 4 點與是否直書。 */
    private fun sortPnts(quad: List<Pt>): Pair<List<Pt>, Boolean> {
        require(isValidQuad(quad)) { "OCR quad must contain four finite points (got ${quad.size})" }
        val n = quad.size
        var best0 = 0
        var best1 = 0
        // 16 對向量、取長度排序的第 8、10 名（長邊）
        val norms = FloatArray(n * n)
        for (i in 0 until n) for (j in 0 until n) {
            val vx = quad[i].x - quad[j].x
            val vy = quad[i].y - quad[j].y
            norms[i * n + j] = hypot(vx.toDouble(), vy.toDouble()).toFloat()
        }
        val order = (0 until n * n).sortedBy { norms[it] }
        best0 = order[8]
        best1 = order[10]
        var l0x = quad[best0 / n].x - quad[best0 % n].x
        var l0y = quad[best0 / n].y - quad[best0 % n].y
        val l1x = quad[best1 / n].x - quad[best1 % n].x
        val l1y = quad[best1 / n].y - quad[best1 % n].y
        if (l0x * l1x + l0y * l1y < 0f) { l0x = -l0x; l0y = -l0y }
        val sx = abs((l0x + l1x) / 2f)
        val sy = abs((l0y + l1y) / 2f)
        val isV = sx <= sy

        return if (isV) {
            val byY = quad.sortedBy { it.y }
            val first2 = listOf(byY[0], byY[1]).sortedBy { it.x }
            val last2 = listOf(byY[2], byY[3]).sortedBy { it.x }
            Pair(listOf(first2[0], first2[1], last2[1], last2[0]), true)
        } else {
            val byX = quad.sortedBy { it.x }
            val ls = listOf(byX[0], byX[1]).sortedBy { it.y } // 左：上、下
            val rs = listOf(byX[2], byX[3]).sortedBy { it.y } // 右：上、下
            Pair(listOf(ls[0], rs[0], rs[1], ls[1]), false)
        }
    }

    /** 對齊 generic.py:Quadrilateral.get_transformed_region。[bicubic]=true 時 warp 用手刻 bicubic 取樣。 */
    private fun transformedRegion(page: Bitmap, pts: List<Pt>, isV: Boolean, th: Int, bicubic: Boolean): Bitmap? =
        transformedRegionFromSource(page, pts, isV, th, bicubic, false, null)

    private fun transformedRegionFromSource(
        page: Bitmap,
        pts: List<Pt>,
        isV: Boolean,
        th: Int,
        bicubic: Boolean,
        invertSource: Boolean,
        checkActive: (() -> Unit)?,
    ): Bitmap? = transformedStripFromSourceWithScratch(
        page = page,
        pts = pts,
        isV = isV,
        th = th,
        bicubic = bicubic,
        invertSource = invertSource,
        reverseStrip = false,
        scratch = null,
        checkActive = checkActive,
    )?.let { Bitmap.createBitmap(it.pixels, it.width, it.height, Bitmap.Config.ARGB_8888) }

    private fun transformedStripFromSource(
        page: Bitmap,
        pts: List<Pt>,
        isV: Boolean,
        th: Int,
        bicubic: Boolean,
        invertSource: Boolean,
        reverseStrip: Boolean,
        checkActive: (() -> Unit)?,
    ): StripBuffer? = transformedStripFromSourceWithScratch(
        page = page,
        pts = pts,
        isV = isV,
        th = th,
        bicubic = bicubic,
        invertSource = invertSource,
        reverseStrip = reverseStrip,
        scratch = null,
        checkActive = checkActive,
    )

    private fun transformedStripFromSourceWithScratch(
        page: Bitmap,
        pts: List<Pt>,
        isV: Boolean,
        th: Int,
        bicubic: Boolean,
        invertSource: Boolean,
        reverseStrip: Boolean,
        scratch: OcrLineScratch?,
        checkActive: (() -> Unit)?,
    ): StripBuffer? {
        checkActive?.invoke()
        check(!invertSource || bicubic) { "Inverted OCR recovery requires bicubic source sampling" }
        val (w, h) = computeWarpStripSize(pts, isV, th, cfg.horizontalContextPolicy) ?: return null

        val src = floatArrayOf(
            pts[0].x, pts[0].y, pts[1].x, pts[1].y,
            pts[2].x, pts[2].y, pts[3].x, pts[3].y,
        )
        val dst = floatArrayOf(
            0f, 0f, (w - 1).toFloat(), 0f,
            (w - 1).toFloat(), (h - 1).toFloat(), 0f, (h - 1).toFloat(),
        )
        val m = scratch?.forwardMatrix ?: Matrix()
        m.reset()
        if (!m.setPolyToPoly(src, 0, dst, 0, 4)) return null

        if (bicubic) {
            val strip = bicubicWarpToStrip(page, m, w, h, pts, isV, invertSource, scratch, checkActive) ?: return null
            if (reverseStrip) strip.pixels.reverse()
            return strip
        }
        // Pixel-geometry poly warp must not inherit device/Canvas density scaling when page.density != DENSITY_DEFAULT.
        val region = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888).apply {
            density = Bitmap.DENSITY_NONE
        }.also {
            Canvas(it).apply {
                density = Bitmap.DENSITY_NONE
                drawBitmap(page, m, Paint(Paint.FILTER_BITMAP_FLAG))
            }
        }
        val finalBmp = if (!isV) {
            region
        } else {
            val rot = Matrix().apply { postRotate(-90f) }
            try {
                Bitmap.createBitmap(region, 0, 0, w, h, rot, false)
            } finally {
                region.recycle()
            }
        }
        return try {
            val outW = finalBmp.width
            val outH = finalBmp.height
            val pixels = IntArray(outW * outH)
            finalBmp.getPixels(pixels, 0, outW, 0, 0, outW, outH)
            if (reverseStrip) pixels.reverse()
            StripBuffer(pixels, outW, outH, isGrayscalePixels(pixels))
        } finally {
            finalBmp.recycle()
        }
    }

    private fun isGrayscalePixels(pixels: IntArray): Boolean {
        var colorDiff = 0
        for (p in pixels) {
            colorDiff = colorDiff or ((p xor (p ushr 8)) and 0xFFFF)
        }
        return colorDiff == 0
    }

    // ── 手刻 perspective bicubic warp（a=-0.75 cubic convolution）：逐位對齊 parity 驗證腳本 verify_handcubic(a=-0.75)
    //    → 517 字 / 100 行過信心門檻（vs 現行 bilinear 486/96），救回被 bilinear 縮放糊掉的小假名（含句尾否定→意思相反）。
    //    直書（isV=true）直接以無損 -90° 轉置座標寫入 out[(w - 1 - dx) * h + dy]，零中間 Bitmap 配置。
    private fun bicubicWarpToStrip(
        page: Bitmap,
        forward: Matrix,
        w: Int,
        h: Int,
        pts: List<Pt>,
        isV: Boolean,
        invertSource: Boolean,
        scratch: OcrLineScratch?,
        checkActive: (() -> Unit)?,
    ): StripBuffer? {
        val inv = scratch?.invMatrix ?: Matrix()
        inv.reset()
        if (!forward.invert(inv)) return null
        val iv = scratch?.invValues ?: FloatArray(9)
        inv.getValues(iv) // 3x3：sx=(iv0*dx+iv1*dy+iv2)/(iv6*dx+iv7*dy+iv8)、sy 同理（Android Matrix 透視同 cv2）
        // 只 crop quad 來源包圍盒（±2 容 4-tap）→ 一次 getPixels、省記憶體
        val pw = page.width
        val ph = page.height
        val x0 = (floor(pts.minOf { it.x }) - 2f).toInt().coerceIn(0, pw - 1)
        val y0 = (floor(pts.minOf { it.y }) - 2f).toInt().coerceIn(0, ph - 1)
        val x1 = (ceil(pts.maxOf { it.x }) + 2f).toInt().coerceIn(0, pw - 1)
        val y1 = (ceil(pts.maxOf { it.y }) + 2f).toInt().coerceIn(0, ph - 1)
        val cw = x1 - x0 + 1
        val ch = y1 - y0 + 1
        if (cw < 2 || ch < 2) return null
        val srcCount = cw * ch
        val src = scratch?.srcPixels(srcCount) ?: IntArray(srcCount)
        page.getPixels(src, 0, cw, x0, y0, cw, ch)
        var colorDiff = 0
        if (invertSource) {
            // AnalysisRgb has already composited transparent pixels over white. Invert before
            // interpolation/clamping; inverting the warped strip would change its pixels.
            for (row in 0 until ch) {
                if ((row and 15) == 0) checkActive?.invoke()
                val rowStart = row * cw
                for (column in 0 until cw) {
                    val index = rowStart + column
                    val p = src[index] xor 0x00FFFFFF
                    src[index] = p
                    colorDiff = colorDiff or ((p xor (p ushr 8)) and 0xFFFF)
                }
            }
        } else {
            for (index in 0 until srcCount) {
                val p = src[index]
                colorDiff = colorDiff or ((p xor (p ushr 8)) and 0xFFFF)
            }
        }
        val isGray = colorDiff == 0
        val iv0 = iv[0]
        val iv1 = iv[1]
        val iv2 = iv[2]
        val iv3 = iv[3]
        val iv4 = iv[4]
        val iv5 = iv[5]
        val iv6 = iv[6]
        val iv7 = iv[7]
        val iv8 = iv[8]
        val out = IntArray(w * h)
        val wM1 = w - 1
        for (dy in 0 until h) {
            if ((dy and 7) == 0) checkActive?.invoke()
            val ySx = iv1 * dy
            val ySy = iv4 * dy
            val yDen = iv7 * dy
            if (isV) {
                for (dx in 0 until w) {
                    val den = iv6 * dx + yDen + iv8
                    if (!den.isFinite() || abs(den) < 1e-6f) return null
                    val sx = (iv0 * dx + ySx + iv2) / den - x0
                    val sy = (iv3 * dx + ySy + iv5) / den - y0
                    if (!sx.isFinite() || !sy.isFinite()) return null
                    out[(wM1 - dx) * h + dy] = if (isGray) {
                        bicubicSampleGray(src, cw, ch, sx, sy)
                    } else {
                        bicubicSample(src, cw, ch, sx, sy)
                    }
                }
            } else {
                val rowOut = dy * w
                for (dx in 0 until w) {
                    val den = iv6 * dx + yDen + iv8
                    if (!den.isFinite() || abs(den) < 1e-6f) return null
                    val sx = (iv0 * dx + ySx + iv2) / den - x0
                    val sy = (iv3 * dx + ySy + iv5) / den - y0
                    if (!sx.isFinite() || !sy.isFinite()) return null
                    out[rowOut + dx] = if (isGray) {
                        bicubicSampleGray(src, cw, ch, sx, sy)
                    } else {
                        bicubicSample(src, cw, ch, sx, sy)
                    }
                }
            }
        }
        checkActive?.invoke()
        return if (isV) {
            StripBuffer(out, h, w, isGray)
        } else {
            StripBuffer(out, w, h, isGray)
        }
    }

    /** 灰階（R==G==B）專用 4×4 bicubic 取樣（a=-0.75）：單通道計算後打包 ARGB，與 [bicubicSample] 逐位元一致。 */
    private fun bicubicSampleGray(px: IntArray, cw: Int, ch: Int, sx: Float, sy: Float): Int {
        val fx = floor(sx).toInt()
        val fy = floor(sy).toInt()
        val maxX = cw - 1
        val maxY = ch - 1
        val wx0 = cubicWFast(sx - (fx - 1))
        val wx1 = cubicWFast(sx - fx)
        val wx2 = cubicWFast(sx - (fx + 1))
        val wx3 = cubicWFast(sx - (fx + 2))
        val cx0 = (fx - 1).coerceIn(0, maxX)
        val cx1 = fx.coerceIn(0, maxX)
        val cx2 = (fx + 1).coerceIn(0, maxX)
        val cx3 = (fx + 2).coerceIn(0, maxX)
        var r = 0f
        for (my in -1..2) {
            val wy = cubicWFast(sy - (fy + my))
            val rowBase = (fy + my).coerceIn(0, maxY) * cw
            var rr = 0f + wx0 * (px[rowBase + cx0] and 0xFF)
            rr += wx1 * (px[rowBase + cx1] and 0xFF)
            rr += wx2 * (px[rowBase + cx2] and 0xFF)
            rr += wx3 * (px[rowBase + cx3] and 0xFF)
            r += wy * rr
        }
        val v = r.roundToInt().coerceIn(0, 255)
        return (0xFF shl 24) or (v shl 16) or (v shl 8) or v
    }

    /** 對 [px]（cw×ch，ARGB）在 (sx,sy) 做 4×4 bicubic 取樣（a=-0.75、邊界 clamp、per-channel）。 */
    private fun bicubicSample(px: IntArray, cw: Int, ch: Int, sx: Float, sy: Float): Int {
        val fx = floor(sx).toInt()
        val fy = floor(sy).toInt()
        val maxX = cw - 1
        val maxY = ch - 1
        val wx0 = cubicWFast(sx - (fx - 1))
        val wx1 = cubicWFast(sx - fx)
        val wx2 = cubicWFast(sx - (fx + 1))
        val wx3 = cubicWFast(sx - (fx + 2))
        val cx0 = (fx - 1).coerceIn(0, maxX)
        val cx1 = fx.coerceIn(0, maxX)
        val cx2 = (fx + 1).coerceIn(0, maxX)
        val cx3 = (fx + 2).coerceIn(0, maxX)
        var r = 0f
        var g = 0f
        var b = 0f
        for (my in -1..2) {
            val wy = cubicWFast(sy - (fy + my))
            val rowBase = (fy + my).coerceIn(0, maxY) * cw
            val p0 = px[rowBase + cx0]
            val p1 = px[rowBase + cx1]
            val p2 = px[rowBase + cx2]
            val p3 = px[rowBase + cx3]
            var rr = 0f + wx0 * ((p0 shr 16) and 0xFF)
            rr += wx1 * ((p1 shr 16) and 0xFF)
            rr += wx2 * ((p2 shr 16) and 0xFF)
            rr += wx3 * ((p3 shr 16) and 0xFF)
            var gg = 0f + wx0 * ((p0 shr 8) and 0xFF)
            gg += wx1 * ((p1 shr 8) and 0xFF)
            gg += wx2 * ((p2 shr 8) and 0xFF)
            gg += wx3 * ((p3 shr 8) and 0xFF)
            var bb = 0f + wx0 * (p0 and 0xFF)
            bb += wx1 * (p1 and 0xFF)
            bb += wx2 * (p2 and 0xFF)
            bb += wx3 * (p3 and 0xFF)
            r += wy * rr
            g += wy * gg
            b += wy * bb
        }
        return (0xFF shl 24) or
            (r.roundToInt().coerceIn(0, 255) shl 16) or
            (g.roundToInt().coerceIn(0, 255) shl 8) or
            b.roundToInt().coerceIn(0, 255)
    }

    /** cubic convolution kernel（a=-0.75 預先展開常數）：|t|≤1 與 1<|t|<2 兩段，其餘 0。 */
    @Suppress("NOTHING_TO_INLINE")
    private inline fun cubicWFast(t: Float): Float {
        val x = abs(t)
        return if (x <= 1f) {
            (1.25f * x - 2.25f) * x * x + 1f
        } else if (x < 2f) {
            ((-0.75f * x + 3.75f) * x - 6f) * x + 3f
        } else {
            0f
        }
    }

    /**
     * Unsharp mask（原地銳化 [px]＝strip 的 ARGB 像素、[w]×[h]）：保留給診斷／反射測試直接驗證逐位元一致性。
     * 灰階輸入走單通道加速，與三通道逐位元一致。
     */
    private fun unsharp(px: IntArray, w: Int, h: Int) {
        val n = w * h
        if (n == 0) return
        val amount = 1.6f
        val k0 = 0.3434f
        val k1 = 0.2428f
        val k2 = 0.0855f
        val ch = FloatArray(n)
        val tmp = FloatArray(n)
        val w2 = 2 * w
        val hM1 = h - 1
        val hM2 = h - 2

        fun blurHorizontal() {
            if (w >= 5) {
                val wM1 = w - 1
                val wM2 = w - 2
                for (y in 0 until h) {
                    val row = y * w
                    val c0 = ch[row]
                    val c1 = ch[row + 1]
                    tmp[row] = k2 * c0 + k1 * c0 + k0 * c0 + k1 * c1 + k2 * ch[row + 2]
                    tmp[row + 1] = k2 * c0 + k1 * c0 + k0 * c1 + k1 * ch[row + 2] + k2 * ch[row + 3]
                    for (x in 2 until wM2) {
                        val rx = row + x
                        tmp[rx] = k2 * ch[rx - 2] + k1 * ch[rx - 1] +
                            k0 * ch[rx] + k1 * ch[rx + 1] + k2 * ch[rx + 2]
                    }
                    val cLast = ch[row + wM1]
                    val cPrev = ch[row + wM2]
                    tmp[row + wM2] = k2 * ch[row + w - 4] + k1 * ch[row + w - 3] +
                        k0 * cPrev + k1 * cLast + k2 * cLast
                    tmp[row + wM1] = k2 * ch[row + w - 3] + k1 * cPrev +
                        k0 * cLast + k1 * cLast + k2 * cLast
                }
            } else {
                val wM1 = w - 1
                for (y in 0 until h) {
                    val row = y * w
                    for (x in 0 until w) {
                        tmp[row + x] = k2 * ch[row + max(0, x - 2)] + k1 * ch[row + max(0, x - 1)] +
                            k0 * ch[row + x] + k1 * ch[row + min(wM1, x + 1)] + k2 * ch[row + min(wM1, x + 2)]
                    }
                }
            }
        }

        if (isGrayscalePixels(px)) {
            for (i in 0 until n) ch[i] = (px[i] and 0xFF).toFloat()
            blurHorizontal()
            for (y in 0 until h) {
                val row = y * w
                val rm2: Int
                val rm1: Int
                val rp1: Int
                val rp2: Int
                if (h >= 5 && y in 2 until hM2) {
                    rm2 = row - w2
                    rm1 = row - w
                    rp1 = row + w
                    rp2 = row + w2
                } else {
                    rm2 = max(0, y - 2) * w
                    rm1 = max(0, y - 1) * w
                    rp1 = min(hM1, y + 1) * w
                    rp2 = min(hM1, y + 2) * w
                }
                for (x in 0 until w) {
                    val blur = k2 * tmp[rm2 + x] + k1 * tmp[rm1 + x] + k0 * tmp[row + x] +
                        k1 * tmp[rp1 + x] + k2 * tmp[rp2 + x]
                    val i = row + x
                    val orig = ch[i]
                    val v = (orig + amount * (orig - blur)).coerceIn(0f, 255f).toInt()
                    px[i] = (px[i] and -0x1000000) or (v shl 16) or (v shl 8) or v
                }
            }
            return
        }

        var shift = 16
        while (shift >= 0) {
            for (i in 0 until n) ch[i] = ((px[i] shr shift) and 0xFF).toFloat()
            blurHorizontal()
            val clearMask = (0xFF shl shift).inv()
            for (y in 0 until h) {
                val row = y * w
                val rm2: Int
                val rm1: Int
                val rp1: Int
                val rp2: Int
                if (h >= 5 && y in 2 until hM2) {
                    rm2 = row - w2
                    rm1 = row - w
                    rp1 = row + w
                    rp2 = row + w2
                } else {
                    rm2 = max(0, y - 2) * w
                    rm1 = max(0, y - 1) * w
                    rp1 = min(hM1, y + 1) * w
                    rp2 = min(hM1, y + 2) * w
                }
                for (x in 0 until w) {
                    val blur = k2 * tmp[rm2 + x] + k1 * tmp[rm1 + x] + k0 * tmp[row + x] +
                        k1 * tmp[rp1 + x] + k2 * tmp[rp2 + x]
                    val i = row + x
                    val orig = ch[i]
                    val v = (orig + amount * (orig - blur)).coerceIn(0f, 255f).toInt()
                    px[i] = (px[i] and clearMask) or (v shl shift)
                }
            }
            shift -= 8
        }
    }

    private fun stripToChw(strip: Bitmap): Chw = stripToChwWithMargin(strip, PAD_MARGIN)

    private fun stripToChwWithMargin(strip: Bitmap, rightMargin: Int): Chw {
        val sw = strip.width
        val h = strip.height
        val px = IntArray(sw * h)
        strip.getPixels(px, 0, sw, 0, 0, sw, h)
        return stripBufferToChwWithMarginWithScratch(StripBuffer(px, sw, h, isGrayscalePixels(px)), rightMargin, null, true)
    }

    /**
     * 將 [strip] 轉成 CHW[3,h,w]（不改動 [strip.pixels]，避免汙染後續句號/波浪號像素驗證）。
     * 當 [cfg.ocrUnsharp] 開啟且 [strip.grayscale] 為真時，只算單通道 5-tap Gaussian unsharp 並同時寫入 R/G/B，與三通道逐位元一致。
     */
    private fun stripBufferToChwWithMargin(strip: StripBuffer, rightMargin: Int): Chw =
        stripBufferToChwWithMarginWithScratch(strip, rightMargin, null, true)

    private fun stripBufferToChwWithMarginWithScratch(
        strip: StripBuffer,
        rightMargin: Int,
        scratch: OcrLineScratch?,
        exactChwSize: Boolean,
    ): Chw {
        val sw = strip.width
        val h = strip.height
        val w = checkedOcrInputWidth(sw, rightMargin)
        val px = strip.pixels
        val area = h * w
        val area2 = 2 * area
        val chw = scratch?.chw(3 * area, exactChwSize) ?: FloatArray(3 * area)
        val lut = OCR_NORM_LUT
        val padRight = sw < w
        if (!cfg.ocrUnsharp || sw * h == 0) {
            if (strip.grayscale) {
                for (y in 0 until h) {
                    val inRow = y * sw
                    val rRow = y * w
                    val gRow = area + rRow
                    val bRow = area2 + rRow
                    for (x in 0 until sw) {
                        val f = lut[px[inRow + x] and 0xFF]
                        chw[rRow + x] = f
                        chw[gRow + x] = f
                        chw[bRow + x] = f
                    }
                    if (padRight) {
                        chw.fill(1f, rRow + sw, rRow + w)
                        chw.fill(1f, gRow + sw, gRow + w)
                        chw.fill(1f, bRow + sw, bRow + w)
                    }
                }
            } else {
                for (y in 0 until h) {
                    val inRow = y * sw
                    val rRow = y * w
                    val gRow = area + rRow
                    val bRow = area2 + rRow
                    for (x in 0 until sw) {
                        val p = px[inRow + x]
                        chw[rRow + x] = lut[(p shr 16) and 0xFF]
                        chw[gRow + x] = lut[(p shr 8) and 0xFF]
                        chw[bRow + x] = lut[p and 0xFF]
                    }
                    if (padRight) {
                        chw.fill(1f, rRow + sw, rRow + w)
                        chw.fill(1f, gRow + sw, gRow + w)
                        chw.fill(1f, bRow + sw, bRow + w)
                    }
                }
            }
            return Chw(chw, w, h)
        }

        val n = sw * h
        val amount = 1.6f
        val k0 = 0.3434f
        val k1 = 0.2428f
        val k2 = 0.0855f
        val ch = scratch?.unsharpCh(n) ?: FloatArray(n)
        val tmp = scratch?.unsharpTmp(n) ?: FloatArray(n)
        val sw2 = 2 * sw
        val hM1 = h - 1
        val hM2 = h - 2

        fun blurHorizontal() {
            if (sw >= 5) {
                val wM1 = sw - 1
                val wM2 = sw - 2
                for (y in 0 until h) {
                    val row = y * sw
                    val c0 = ch[row]
                    val c1 = ch[row + 1]
                    tmp[row] = k2 * c0 + k1 * c0 + k0 * c0 + k1 * c1 + k2 * ch[row + 2]
                    tmp[row + 1] = k2 * c0 + k1 * c0 + k0 * c1 + k1 * ch[row + 2] + k2 * ch[row + 3]
                    for (x in 2 until wM2) {
                        val rx = row + x
                        tmp[rx] = k2 * ch[rx - 2] + k1 * ch[rx - 1] +
                            k0 * ch[rx] + k1 * ch[rx + 1] + k2 * ch[rx + 2]
                    }
                    val cLast = ch[row + wM1]
                    val cPrev = ch[row + wM2]
                    tmp[row + wM2] = k2 * ch[row + sw - 4] + k1 * ch[row + sw - 3] +
                        k0 * cPrev + k1 * cLast + k2 * cLast
                    tmp[row + wM1] = k2 * ch[row + sw - 3] + k1 * cPrev +
                        k0 * cLast + k1 * cLast + k2 * cLast
                }
            } else {
                val wM1 = sw - 1
                for (y in 0 until h) {
                    val row = y * sw
                    for (x in 0 until sw) {
                        tmp[row + x] = k2 * ch[row + max(0, x - 2)] + k1 * ch[row + max(0, x - 1)] +
                            k0 * ch[row + x] + k1 * ch[row + min(wM1, x + 1)] + k2 * ch[row + min(wM1, x + 2)]
                    }
                }
            }
        }

        if (strip.grayscale) {
            for (i in 0 until n) ch[i] = (px[i] and 0xFF).toFloat()
            blurHorizontal()
            for (y in 0 until h) {
                val row = y * sw
                val rm2: Int
                val rm1: Int
                val rp1: Int
                val rp2: Int
                if (h >= 5 && y in 2 until hM2) {
                    rm2 = row - sw2
                    rm1 = row - sw
                    rp1 = row + sw
                    rp2 = row + sw2
                } else {
                    rm2 = max(0, y - 2) * sw
                    rm1 = max(0, y - 1) * sw
                    rp1 = min(hM1, y + 1) * sw
                    rp2 = min(hM1, y + 2) * sw
                }
                val rRow = y * w
                val gRow = area + rRow
                val bRow = area2 + rRow
                for (x in 0 until sw) {
                    val blur = k2 * tmp[rm2 + x] + k1 * tmp[rm1 + x] + k0 * tmp[row + x] +
                        k1 * tmp[rp1 + x] + k2 * tmp[rp2 + x]
                    val orig = ch[row + x]
                    val v = (orig + amount * (orig - blur)).coerceIn(0f, 255f).toInt()
                    val f = lut[v]
                    chw[rRow + x] = f
                    chw[gRow + x] = f
                    chw[bRow + x] = f
                }
                if (padRight) {
                    chw.fill(1f, rRow + sw, rRow + w)
                    chw.fill(1f, gRow + sw, gRow + w)
                    chw.fill(1f, bRow + sw, bRow + w)
                }
            }
        } else {
            var channel = 0
            var shift = 16
            while (shift >= 0) {
                for (i in 0 until n) ch[i] = ((px[i] shr shift) and 0xFF).toFloat()
                blurHorizontal()
                val channelBase = channel * area
                for (y in 0 until h) {
                    val row = y * sw
                    val rm2: Int
                    val rm1: Int
                    val rp1: Int
                    val rp2: Int
                    if (h >= 5 && y in 2 until hM2) {
                        rm2 = row - sw2
                        rm1 = row - sw
                        rp1 = row + sw
                        rp2 = row + sw2
                    } else {
                        rm2 = max(0, y - 2) * sw
                        rm1 = max(0, y - 1) * sw
                        rp1 = min(hM1, y + 1) * sw
                        rp2 = min(hM1, y + 2) * sw
                    }
                    val outRow = channelBase + y * w
                    for (x in 0 until sw) {
                        val blur = k2 * tmp[rm2 + x] + k1 * tmp[rm1 + x] + k0 * tmp[row + x] +
                            k1 * tmp[rp1 + x] + k2 * tmp[rp2 + x]
                        val orig = ch[row + x]
                        val v = (orig + amount * (orig - blur)).coerceIn(0f, 255f).toInt()
                        chw[outRow + x] = lut[v]
                    }
                    if (padRight) {
                        chw.fill(1f, outRow + sw, outRow + w)
                    }
                }
                channel++
                shift -= 8
            }
        }
        return Chw(chw, w, h)
    }

    /** SFX/非氣泡文字判定（ported from utils/bubble.py:is_ignore @ d5a3eee）：邊框混色（非乾淨氣泡底）或彩色 → 跳過。 */
    private fun isIgnore(strip: StripBuffer, ignoreBubble: Int): Boolean {
        val w = strip.width
        val h = strip.height
        if (w < 4 || h < 4) return false
        val px = strip.pixels
        fun dark(i: Int): Boolean {
            val p = px[i]
            return 0.299f * ((p shr 16) and 0xFF) + 0.587f * ((p shr 8) and 0xFF) + 0.114f * (p and 0xFF) < 127f
        }
        var black = 0
        var total = 0
        for (y in 0..1) for (x in 0 until w) { if (dark(y * w + x)) black++; total++ }
        for (y in h - 2 until h) for (x in 0 until w) { if (dark(y * w + x)) black++; total++ }
        for (y in 2 until h - 2) for (x in 0..1) { if (dark(y * w + x)) black++; total++ }
        for (y in 2 until h - 2) for (x in w - 2 until w) { if (dark(y * w + x)) black++; total++ }
        val ratio = if (total > 0) black.toDouble() / total * 100 else 0.0
        if (ratio >= ignoreBubble && ratio <= 100 - ignoreBubble) return true
        return checkColor(px)
    }

    /** 彩色文字判定（ported from utils/bubble.py:check_color）：>10 個非灰階像素 → True。 */
    private fun checkColor(px: IntArray): Boolean {
        var n = 0
        for (p in px) {
            val r = (p shr 16) and 0xFF
            val g = (p shr 8) and 0xFF
            val b = p and 0xFF
            val gray = 0.299 * r + 0.587 * g + 0.114 * b
            val dr = r - gray
            val dg = g - gray
            val db = b - gray
            if (dr * dr + dg * dg + db * db > 100) { n++; if (n > 10) return true }
        }
        return false
    }

    override fun close() {
        handleLock.writeLock().withLock {
            val h = ncnnHandle
            if (h == 0L) return
            ncnnHandle = 0L
            NcnnBackend.releaseNet(h)
        }
    }

    /** Per-line sequential scratch holder avoiding transient allocations across OCR attempts/recoveries. */
    private class OcrLineScratch {
        val forwardMatrix = Matrix()
        val invMatrix = Matrix()
        val invValues = FloatArray(9)
        private var srcPixelsBuf = IntArray(0)
        private var unsharpChBuf = FloatArray(0)
        private var unsharpTmpBuf = FloatArray(0)
        private var chwBuf = FloatArray(0)

        fun srcPixels(need: Int): IntArray =
            if (srcPixelsBuf.size >= need) srcPixelsBuf else IntArray(need).also { srcPixelsBuf = it }

        fun unsharpCh(need: Int): FloatArray =
            if (unsharpChBuf.size >= need) unsharpChBuf else FloatArray(need).also { unsharpChBuf = it }

        fun unsharpTmp(need: Int): FloatArray =
            if (unsharpTmpBuf.size >= need) unsharpTmpBuf else FloatArray(need).also { unsharpTmpBuf = it }

        fun chw(need: Int, exactSize: Boolean): FloatArray =
            when {
                exactSize -> FloatArray(need)
                chwBuf.size >= need -> chwBuf
                else -> FloatArray(need).also { chwBuf = it }
            }
    }

    companion object {
        private const val TAG = "Ocr"
        private const val NUM_THREADS = 4
        private const val BLANK = 0
        private const val PAD_MARGIN = 16  // 每條右側白邊：讓 CTC 有 context、不截尾字
        private const val D_MODEL = 320   // transformer 寬度（PE 列寬）
        private const val PE_ROWS = OCR_MAX_TIME_STEPS // 上游 PositionalEncoding(max_len=2048)
        private const val MIXED_SUFFIX = "_mixed.ncnn.param"

        /** 共用的正弦位置表（[PE_ROWS]×[D_MODEL]，模型第二個輸入 `in1` 的來源），第一次用到才算。 */
        private val PE: FloatArray by lazy { sinusoidalPe(PE_ROWS) }
        private val OCR_NORM_LUT = FloatArray(256) { (it - 127.5f) / 127.5f }

        /**
         * 正弦位置編碼（model_48px_ctc.py:PositionalEncoding 逐式照抄）：pe[t,2i]=sin(t·div_i)、pe[t,2i+1]=cos(t·div_i)、
         * div_i=exp(2i·(−ln 10000/320))。回 [rows×320] row-major。parity fixture（ocr/strip0_pe.bin）逐值對過。
         */
        internal fun sinusoidalPe(rows: Int): FloatArray {
            val pe = FloatArray(rows * D_MODEL)
            val half = D_MODEL / 2
            val div = DoubleArray(half) { i -> Math.exp((2 * i) * (-Math.log(10000.0) / D_MODEL)) }
            for (t in 0 until rows) {
                val base = t * D_MODEL
                for (i in 0 until half) {
                    val a = t * div[i]
                    pe[base + 2 * i] = Math.sin(a).toFloat()
                    pe[base + 2 * i + 1] = Math.cos(a).toFloat()
                }
            }
            return pe
        }

        /**
         * greedy CTC 收合（對齊 decode_ctc_top1）：[idx]=每時步 argmax、[logp]=該時步 top-1 log_softmax；
         * blank=0、與前一時步相同者收掉，留下的字查 [dictionary]（`<SP>`→空白）；prob＝exp(留下字的 logp 平均)。
         * idx／logp 由 JNI（[NcnnBackend.ocrCtc]：逐時步 argmax + top-1 log_softmax）算；JVM parity 測試拿 fixture 的逐時步值直接餵這裡。
         */
        internal fun ctcCollapse(idx: IntArray, logp: FloatArray, t: Int, dictionary: List<String>): Pair<String, Float> {
            require(t in 0..OCR_MAX_TIME_STEPS && t <= idx.size && t <= logp.size) {
                "CTC 輸入長度無效：t=$t idx=${idx.size} logp=${logp.size}"
            }
            require(dictionary.size in 1..NcnnBackend.OCR_MAX_VOCAB) {
                "OCR 字典大小無效：${dictionary.size}（允許 1..${NcnnBackend.OCR_MAX_VOCAB}）"
            }
            val sb = StringBuilder()
            var last = BLANK
            var logpSum = 0.0
            var nChars = 0
            for (ti in 0 until t) {
                val best = idx[ti]
                check(best in dictionary.indices) {
                    "CTC 類別索引超出字典範圍：step=$ti idx=$best dictionarySize=${dictionary.size}"
                }
                val stepLogp = logp[ti]
                check(stepLogp.isFinite()) { "CTC 信心值非有限：step=$ti logp=$stepLogp" }
                if (best != last && best != BLANK) {
                    val ch = dictionary[best]
                    sb.append(if (ch == "<SP>") " " else ch)
                    logpSum += stepLogp
                    nChars++
                }
                last = best
            }
            val prob = if (nChars > 0) Math.exp(logpSum / nChars).toFloat() else 0f
            return sb.toString() to prob
        }
    }
}

/** A constructor that throws cannot hand its native handle to the factory's resource owner. */
internal inline fun <T> finishOcrConstruction(owner: AutoCloseable, setup: () -> T): T {
    try {
        return setup()
    } catch (failure: Throwable) {
        try {
            owner.close()
        } catch (cleanup: Throwable) {
            if (cleanup !== failure) failure.addSuppressed(cleanup)
        }
        throw failure
    }
}

internal fun tryLoadOptionalNGram(file: java.io.File): MangaNGram? =
    try {
        MangaNGram.fromFile(file)
    } catch (e: IllegalArgumentException) {
        runCatching { Log.w("YakuyomiOcr", "Ignoring invalid optional OCR LM ${file.name}: ${e.message}") }
        EngineTrace.log("ocr.lm.failed ${file.name} IllegalArgumentException")
        null
    } catch (e: java.io.IOException) {
        runCatching { Log.w("YakuyomiOcr", "Ignoring unreadable optional OCR LM ${file.name}: ${e.message}") }
        EngineTrace.log("ocr.lm.failed ${file.name} IOException")
        null
    }
