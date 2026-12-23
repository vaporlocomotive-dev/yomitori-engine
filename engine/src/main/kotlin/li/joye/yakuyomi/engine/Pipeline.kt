package li.joye.yakuyomi.engine

import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.Typeface
import android.util.Log
import java.util.IdentityHashMap
import java.util.concurrent.atomic.AtomicReference
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.hypot
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Deferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import li.joye.yakuyomi.engine.promptoptions.UNSUPPORTED
import li.joye.yakuyomi.engine.promptoptions.translate
import li.joye.yakuyomi.engine.promptoptions.translateDetailed
import li.joye.yakuyomi.engine.promptoptions.translationContext

/**
 * 單頁翻譯結果（§11：成功才覆蓋+marker、略過不覆蓋、失敗不覆蓋待重試）。
 * 引擎只回結果，不碰檔案——覆蓋/marker/resume 由呼叫端（下載 worker）依此處理（§3、§12.6）。
 */
sealed interface PageResult {
    /** 成功：可覆蓋原檔 + 寫「已翻譯」marker。 */
    data class Translated(val page: Bitmap, val stats: PageStats, val analysis: PageAnalysis? = null) : PageResult

    /** Rendered safe groups; unread groups remain original and MUST NOT acquire a done marker. */
    data class Partial(val page: Bitmap, val stats: PageStats, val analysis: PageAnalysis) : PageResult

    /**
     * No text or all regions intentionally kept; there is no rendered output to replace the input.
     * Storage callers may restore a preserved source and commit this new final analysis when
     * explicitly reanalyzing a previous translated display.
     * When present, analysis owns its raw mask and explicit final progress; the caller must release it.
     */
    data class Skipped(val reason: String, val stats: PageStats, val analysis: PageAnalysis? = null) : PageResult

    /** 出錯（網路/429 重試後仍失敗/例外）：保留原圖、**不標記**、之後可重試。 */
    data class Failed @JvmOverloads constructor(
        val reason: String,
        val failure: ProcessingFailure? = null,
    ) : PageResult
}

/**
 * 重繪素材（給「最低成本切換去字方法」用）：seg 文字遮罩 + regions（含 quad/角度/onArt/源文/譯文）。
 * 原圖由呼叫端持有（translatePage 的輸入）、去字方法由呼叫端決定，故不在此。
 * 序列化/落地（含 mask 轉文字塞 json）由呼叫端（reader）負責。
 */
data class PageAnalysis(val mask: Bitmap, val regions: List<TextRegion>, val progress: PageProgress? = null)

/** 逐階段計時與計數（除錯/效能用）。 */
data class PageStats(
    val lines: Int,
    val regions: Int,
    val kept: Int,
    val detectMs: Long,
    val ocrMs: Long,
    val translateMs: Long,
    val inpaintMs: Long,
    val renderMs: Long,
    val wallMs: Long = 0, // Elapsed time, including orchestration between stages.
    val promptTokens: Int = 0, // 本頁 LLM 請求的 prompt token（無 LLM/代理不回＝0）。供統計：用量只記、不計價。
    val completionTokens: Int = 0, // 本頁 LLM 請求的 completion token。
) {
    /** 各階段純計算時間之和（不含重疊修正）；實際耗時看 [wallMs]。 */
    val totalMs: Long get() = detectMs + ocrMs + translateMs + inpaintMs + renderMs
}

/**
 * 引擎主 pipeline：單頁 偵測→OCR→分群→翻譯→過濾→去字→排版。
 * 順序對齊 manga_translator.py 主流程（§5 順序＝第一層）；orchestration＝第二層。
 *
 * A page is committed only after complete translation validation and successful inpainting/rendering.
 * Filtered regions retain their source pixels; only translated regions are erased and rendered.
 * Cancellation propagates to callers. Native inference stops at the next stage boundary.
 *
 * 模型由呼叫端建好傳入；本類不碰檔案、不管跨頁批次。
 * Partial progress is immutable and caller-persisted. Resume reuses detection geometry and only
 * recognizes unread lines; final targets are rendered again from the caller's preserved original.
 * **生命週期**：[close] 會收掉傳入的 detector/ocr/inpainter 的原生 session ——
 * 走 [Yakuyomi.create] 時這三顆由工廠建、歸本 pipeline 所有，`use { }` 即可。
 * Factory-created LLM resources are owned too; close drains already started page requests before
 * releasing their pool and executor. Public component construction always borrows its translator.
 * 進階：若你注入「想重用、共享」的元件，請自己管生命週期、別呼叫本 [close]（否則會把共享元件一起關掉）。
 */
class Pipeline(
    private val detector: Detector,
    private val ocr: OcrRecognizer,
    private val translator: Translator?, // null＝不翻譯（純偵測/OCR 除錯用）
    private val inpainter: Inpainter,
    private val cfg: EngineConfig = EngineConfig(),
    private val typeface: Typeface? = null,
) : PromptOptionsTranslationEngine {

    private var ownedLlmTranslator: LlmTranslator? = null
    private var translatorOwnershipTaken = false
    private var ownedLayoutDetector: AidokuLayoutDetector? = null
    private var layoutDetectorOwnershipTaken = false

    /** Only Yakuyomi.create may adopt its freshly created translator, before publishing this object. */
    internal fun takeOwnershipOfTranslator(created: LlmTranslator?) {
        check(!translatorOwnershipTaken) { "Factory translator ownership was already established" }
        check(translator === created) { "Only this Pipeline's factory translator can be adopted" }
        ownedLlmTranslator = created
        translatorOwnershipTaken = true
    }

    /** Only Yakuyomi.create may adopt its freshly created S1 RF-DETR layout detector. */
    internal fun takeOwnershipOfLayoutDetector(created: AidokuLayoutDetector?) {
        check(!layoutDetectorOwnershipTaken) { "Factory layout detector ownership was already established" }
        ownedLayoutDetector = created
        layoutDetectorOwnershipTaken = true
    }

    override val translationContext: TranslationContext? = TranslationContext.forPipeline(
        translator?.translationContext,
        ocr.intentionalFilterContext,
        cfg.translator.filterText,
        inpainter.bboxPad,
        cfg.readingDirection,
    )

    /** Current actual components only. No new session, forward, model-file read or translator payload. */
    @EngineRuntimeDiagnosticsApi
    override fun runtimeDiagnostics(): EngineRuntimeSnapshot = EngineRuntimeSnapshot(
        detector = detector.runtimeDiagnostics(),
        ocr = ocr.runtimeDiagnosticsIfSupported(),
        inpainter = inpainter.runtimeDiagnostics(),
        render = cfg.render.configurationDiagnostics(),
        translatorPresent = translator != null,
    )

    override suspend fun translatePage(page: Bitmap): PageResult =
        processPage(page, null, TranslationPromptOptions.EMPTY, cfg.readingDirection, null)

    override suspend fun resumePage(original: Bitmap, analysis: PageAnalysis): PageResult =
        processPage(original, analysis, TranslationPromptOptions.EMPTY, cfg.readingDirection, null)

    override fun contextForOptions(options: TranslationPromptOptions): TranslationContext? =
        contextForOptions(options, cfg.readingDirection)

    /**
     * Context for a call that supplies an effective per-call [readingDirection] distinct from
     * [EngineConfig.readingDirection]. Saved-context guards must compare the direction actually
     * passed to [translatePageWithReadingDirection] / [resumePageWithReadingDirection].
     */
    fun contextForOptions(
        options: TranslationPromptOptions,
        readingDirection: AidokuReadingDirection,
    ): TranslationContext? {
        if (options.isEmpty() && readingDirection == cfg.readingDirection) return translationContext
        return try {
            TranslationContext.forPipeline(
                translator?.translationContext(options),
                ocr.intentionalFilterContext,
                cfg.translator.filterText,
                inpainter.bboxPad,
                readingDirection,
            )
        } catch (cancelled: CancellationException) {
            throw cancelled
        } catch (_: Exception) {
            null
        }
    }

    override suspend fun translatePageWithOptions(page: Bitmap, options: TranslationPromptOptions) =
        processPage(page, null, options, cfg.readingDirection, null)

    override suspend fun resumePageWithOptions(
        original: Bitmap,
        analysis: PageAnalysis,
        options: TranslationPromptOptions,
    ) =
        processPage(original, analysis, options, cfg.readingDirection, null)

    suspend fun translatePageWithReadingDirection(
        page: Bitmap,
        options: TranslationPromptOptions = TranslationPromptOptions.EMPTY,
        readingDirection: AidokuReadingDirection = cfg.readingDirection,
    ): PageResult = processPage(page, null, options, readingDirection, null)

    suspend fun resumePageWithReadingDirection(
        original: Bitmap,
        analysis: PageAnalysis,
        options: TranslationPromptOptions = TranslationPromptOptions.EMPTY,
        readingDirection: AidokuReadingDirection = cfg.readingDirection,
    ): PageResult = processPage(original, analysis, options, readingDirection, null)

    suspend fun translatePageWithReadingDirection(
        page: Bitmap,
        options: TranslationPromptOptions = TranslationPromptOptions.EMPTY,
        readingDirection: AidokuReadingDirection = cfg.readingDirection,
        glossary: AidokuGlossary?,
    ): PageResult = processPage(page, null, options, readingDirection, glossary)

    suspend fun resumePageWithReadingDirection(
        original: Bitmap,
        analysis: PageAnalysis,
        options: TranslationPromptOptions = TranslationPromptOptions.EMPTY,
        readingDirection: AidokuReadingDirection = cfg.readingDirection,
        glossary: AidokuGlossary?,
    ): PageResult = processPage(original, analysis, options, readingDirection, glossary)

    @OptIn(InternalEngineApi::class)
    private suspend fun processPage(
        callerPage: Bitmap,
        previous: PageAnalysis?,
        options: TranslationPromptOptions = TranslationPromptOptions.EMPTY,
        readingDirection: AidokuReadingDirection = cfg.readingDirection,
        glossary: AidokuGlossary? = null,
    ): PageResult {
        currentCoroutineContext().ensureActive()
        if (callerPage.width <= 0 || callerPage.height <= 0) {
            return PageResult.Failed("Page dimensions must be positive")
        }
        if (previous != null && !isWithinPagePixelBudget(callerPage.width, callerPage.height)) {
            return PageResult.Failed("Page exceeds the 64 megapixel processing limit")
        }
        if (!options.isEmpty() && contextForOptions(options) == null) return PageResult.Failed(UNSUPPORTED)
        val tWall = System.currentTimeMillis()
        var stage = "detect"
        val page = if (previous == null) AidokuImagePixelCap.downscaled(callerPage) else callerPage
        val ownsWorkPage = page !== callerPage
        var mask: Bitmap? = null
        var cleaned: Bitmap? = null
        var rendered: Bitmap? = null
        var sourceRgb: AnalysisRgb? = null
        val speculativeBitmap = AtomicReference<Bitmap?>()
        val speculativeMask = AtomicReference<Bitmap?>()
        var transferRequested = false
        var transferred = false
        return try {
            val result = coroutineScope {
                val context = currentCoroutineContext()
                context.ensureActive()
                fun ensureMaskOrBlank(): Bitmap = mask ?: Bitmap.createBitmap(
                    page.width,
                    page.height,
                    Bitmap.Config.ARGB_8888,
                ).apply { eraseColor(Color.BLACK) }.also { mask = it }
                // Reject an invalid journal before transparency can allocate a full-page RGB copy.
                val savedProgress = previous?.let { saved ->
                    stage = "resume"
                    requireNotNull(saved.progress) { "Saved analysis has no resumable OCR progress" }.also { progress ->
                        progress.validateFor(page.width, page.height)
                        require(progress.hasPending) { "Saved OCR progress contains no pending regions" }
                        require(
                            !saved.mask.isRecycled && saved.mask.width == page.width &&
                                saved.mask.height == page.height,
                        ) {
                            "Saved OCR mask does not match original"
                        }
                    }
                }
                val input = AnalysisRgb.acquire(page, maxPixels = MAX_PAGE_PIXELS) {
                    context.ensureActive()
                }.also { sourceRgb = it }
                var detectMs = 0L
                var initialOcrMs = 0L
                val regions: List<TextRegion>
                val previousStates: List<RegionState>?
                val intentionallyKept = mutableSetOf<TextLine>()
                var aidokuLayout: List<AidokuLayoutRegion> = emptyList()
                var aidokuBlocks: List<AidokuBlock>? = null
                var aidokuKeptBackgroundBlocks: List<AidokuBlock> = emptyList()
                val regionReadings = IdentityHashMap<TextRegion, List<String>>()
                val useAidokuV2 = previous == null &&
                    (ownedLayoutDetector != null || (ocr is Ocr && ocr.isAidokuPpocrv6))
                val usePureAidokuS6S7 = AidokuPipelineSupport.shouldUsePureAidokuS6S7(
                    hasLayoutDetector = ownedLayoutDetector != null,
                    hasMaskUnet = inpainter.hasMaskUnet,
                    inpainterMethod = cfg.inpainter.method,
                )
                val pageBands = if (previous == null && useAidokuV2) {
                    AidokuTallPage.bands(input.bitmap) { context.ensureActive() }
                } else if (previous != null && usePureAidokuS6S7) {
                    AidokuTallPage.bands(input.bitmap) { context.ensureActive() }
                } else {
                    listOf(0 until page.height)
                }

                if (previous == null) {
                    if (useAidokuV2) {
                        val layoutEngine = ownedLayoutDetector
                        val linesOnly = inpainter.hasMaskUnet && !detector.isLegacyDualOutput()
                        val allLayout = ArrayList<AidokuLayoutRegion>()
                        val allBlocks = ArrayList<AidokuBlock>()
                        var totalDetectedLines = 0
                        var blockIdCursor = 0
                        var orderCursor = 0
                        var lineIdCursor = 0
                        val tFrontStart = System.currentTimeMillis()
                        var accDetectMs = 0L
                        var accOcrMs = 0L

                        for (band in pageBands) {
                            context.ensureActive()
                            val y0 = band.first
                            val bh = band.last - band.first + 1
                            val isSingleBand = pageBands.size == 1 && y0 == 0 && bh == page.height
                            val bandBmp = if (isSingleBand) {
                                input.bitmap
                            } else {
                                Bitmap.createBitmap(input.bitmap, 0, y0, page.width, bh).apply {
                                    density = input.bitmap.density
                                }
                            }
                            try {
                                val bandInput = if (isSingleBand) input else AnalysisRgb.acquire(bandBmp)
                                try {
                                    coroutineScope {
                                        val bandW = bandBmp.width.toDouble()
                                    val bandH = bandBmp.height.toDouble()
                                    val tDet = System.currentTimeMillis()
                                    val overlapS1S3 = layoutEngine != null && linesOnly && ocr is Ocr && ocr.isAidokuPpocrv6
                                    val bandLayout: List<AidokuLayoutRegion>
                                    val detectedLines: List<TextLine>
                                    var grayPrecomputed: AidokuGrayRaster? = null
                                    var speculativeS3: Deferred<Result<List<AidokuLine>>>? = null

                                    if (overlapS1S3) {
                                        val layoutJob = async(Dispatchers.Default) {
                                            layoutEngine.detectAnalysis(bandInput) { context.ensureActive() }
                                        }
                                        val grayJob = async(Dispatchers.Default) {
                                            AidokuGrayRaster.fromAnalysisRgb(bandInput) { context.ensureActive() }
                                        }
                                        detectedLines = detector.detectLinesOnlyAnalysis(bandInput)
                                        accDetectMs += System.currentTimeMillis() - tDet
                                        context.ensureActive()
                                        if (detectedLines.isEmpty()) {
                                            layoutJob.cancel()
                                            grayJob.cancel()
                                            return@coroutineScope
                                        }
                                        val frags = detectedLines.mapIndexed { idx, ln -> AidokuLine.fromTextLine(idx, ln) }
                                        if (frags.isNotEmpty()) {
                                            speculativeS3 = async(Dispatchers.Default) {
                                                try {
                                                    Result.success(ocr.recognizeAidokuLines(bandInput, frags))
                                                } catch (cancelled: CancellationException) {
                                                    throw cancelled
                                                } catch (e: Exception) {
                                                    Result.failure(e)
                                                }
                                            }
                                        }
                                        bandLayout = layoutJob.await()
                                        grayPrecomputed = grayJob.await()
                                        context.ensureActive()
                                        totalDetectedLines += detectedLines.size

                                        stage = "ocr"
                                        val tOcr = System.currentTimeMillis()
                                        val assembled = AidokuLineAssembly.assemble(frags, bandLayout)
                                        val knownKeys = frags.map { AidokuPipelineSupport.polygonKey(it.polygon) }.toHashSet()
                                        val restLines = assembled.filter { AidokuPipelineSupport.polygonKey(it.polygon) !in knownKeys }
                                        val restReadJob = async(Dispatchers.Default) {
                                            if (restLines.isEmpty()) emptyList() else ocr.recognizeAidokuLines(bandInput, restLines)
                                        }
                                        val specOutcome = speculativeS3?.await()
                                        val restReads = restReadJob.await()
                                        val specLines = specOutcome?.getOrNull() ?: if (specOutcome != null) {
                                            val fallbackLines = assembled.filter { AidokuPipelineSupport.polygonKey(it.polygon) in knownKeys }
                                            if (fallbackLines.isEmpty()) emptyList() else ocr.recognizeAidokuLines(bandInput, fallbackLines)
                                        } else {
                                            emptyList()
                                        }
                                        val recognized = AidokuPipelineSupport.mergeSpeculativeS3Reads(assembled, specLines, restReads)
                                        context.ensureActive()
                                        val keptByGate = AidokuLineKeep.filter(recognized, bandLayout, bandW, bandH)
                                        val refinedLines = AidokuLineBoxes.refine(
                                            lines = keptByGate,
                                            fragments = frags,
                                            layout = bandLayout,
                                            gray = grayPrecomputed,
                                            pageWidth = bandW,
                                            pageHeight = bandH,
                                        )
                                        context.ensureActive()
                                        val groupedBlocks = AidokuGrouping.group(
                                            lines = refinedLines,
                                            layout = bandLayout,
                                            pageWidth = bandW,
                                            pageHeight = bandH,
                                            raster = grayPrecomputed,
                                            direction = readingDirection,
                                        )
                                        val classifiedBlocks = AidokuGrouping.mergeColumns(
                                            blocks = AidokuRoleFilter.classify(groupedBlocks, bandLayout),
                                            raster = grayPrecomputed,
                                            pageWidth = bandW,
                                            pageHeight = bandH,
                                            layout = bandLayout,
                                            direction = readingDirection,
                                        )
                                        val rubyRefinedBlocks = if (classifiedBlocks.any { it.readings.isNotEmpty() }) {
                                            val rubyMinConf = minOf(0.30, cfg.ocr.minProb.toDouble())
                                            AidokuGrouping.rereadRuby(
                                                blocks = classifiedBlocks,
                                                lines = refinedLines,
                                                minConfidence = rubyMinConf,
                                            ) { polygon -> ocr.recognizeAidokuCharacters(bandInput, polygon) }
                                        } else {
                                            classifiedBlocks
                                        }
                                        val withInterior = if (usePureAidokuS6S7) {
                                            AidokuInterior.apply(rubyRefinedBlocks, grayPrecomputed, bandW, bandH, bandLayout)
                                        } else {
                                            rubyRefinedBlocks
                                        }
                                        accOcrMs += System.currentTimeMillis() - tOcr
                                        allLayout.addAll(bandLayout.map { AidokuPipelineSupport.offsetLayoutY(it, y0.toDouble()) })
                                        for (blk in withInterior) {
                                            allBlocks.add(
                                                AidokuPipelineSupport.offsetBlockY(
                                                    block = blk,
                                                    dy = y0.toDouble(),
                                                    idOffset = blockIdCursor,
                                                    orderOffset = orderCursor,
                                                    lineIdOffset = lineIdCursor,
                                                ),
                                            )
                                        }
                                        lineIdCursor += (withInterior.flatMap { it.erasableLines }.maxOfOrNull { it.id }?.coerceAtLeast(-1) ?: -1) + 1
                                        blockIdCursor += (withInterior.maxOfOrNull { it.id } ?: -1) + 1
                                        orderCursor += (withInterior.maxOfOrNull { it.readingOrder } ?: -1) + 1
                                    } else {
                                        val (lay, detLines) = if (linesOnly) {
                                            if (layoutEngine != null) {
                                                val layoutJob = async(Dispatchers.Default) {
                                                    layoutEngine.detectAnalysis(bandInput) { context.ensureActive() }
                                                }
                                                val detJob = async(Dispatchers.Default) {
                                                    detector.detectLinesOnlyAnalysis(bandInput)
                                                }
                                                layoutJob.await() to detJob.await()
                                            } else {
                                                emptyList<AidokuLayoutRegion>() to detector.detectLinesOnlyAnalysis(bandInput)
                                            }
                                        } else {
                                            val detMaskRef = AtomicReference<Bitmap?>(null)
                                            try {
                                                val (lRes, detection) = if (layoutEngine != null) {
                                                    coroutineScope {
                                                        val layoutJob = async(Dispatchers.Default) {
                                                            layoutEngine.detectAnalysis(bandInput) { context.ensureActive() }
                                                        }
                                                        val detJob = async(Dispatchers.Default) {
                                                            detector.detectAnalysis(bandInput).also { det ->
                                                                detMaskRef.set(det.textMask)
                                                            }
                                                        }
                                                        layoutJob.await() to detJob.await()
                                                    }
                                                } else {
                                                    emptyList<AidokuLayoutRegion>() to detector.detectAnalysis(bandInput).also { det ->
                                                        detMaskRef.set(det.textMask)
                                                    }
                                                }
                                                val ownedMask = detMaskRef.getAndSet(null) ?: detection.textMask
                                                if (isSingleBand) {
                                                    mask = ownedMask
                                                } else {
                                                    ownedMask.recycle()
                                                }
                                                lRes to detection.lines
                                            } finally {
                                                detMaskRef.getAndSet(null)?.recycle()
                                            }
                                        }
                                        bandLayout = lay
                                        detectedLines = detLines
                                        accDetectMs += System.currentTimeMillis() - tDet
                                        context.ensureActive()
                                        totalDetectedLines += detectedLines.size
                                        if (detectedLines.isEmpty()) return@coroutineScope

                                        stage = "ocr"
                                        val tOcr = System.currentTimeMillis()
                                        val detectedFragments = detectedLines.mapIndexed { idx, ln ->
                                            AidokuLine.fromTextLine(idx, ln)
                                        }
                                        val assembled = AidokuLineAssembly.assemble(detectedFragments, bandLayout)
                                        val gray = AidokuGrayRaster.fromAnalysisRgb(bandInput) { context.ensureActive() }
                                        val recognized = recognizeAidokuLinesWithRecognizer(bandInput, assembled)
                                        context.ensureActive()
                                        val keptByGate = AidokuLineKeep.filter(recognized, bandLayout, bandW, bandH)
                                        val refinedLines = AidokuLineBoxes.refine(
                                            lines = keptByGate,
                                            fragments = detectedFragments,
                                            layout = bandLayout,
                                            gray = gray,
                                            pageWidth = bandW,
                                            pageHeight = bandH,
                                        )
                                        context.ensureActive()
                                        val groupedBlocks = AidokuGrouping.group(
                                            lines = refinedLines,
                                            layout = bandLayout,
                                            pageWidth = bandW,
                                            pageHeight = bandH,
                                            raster = gray,
                                            direction = readingDirection,
                                        )
                                        val classifiedBlocks = AidokuGrouping.mergeColumns(
                                            blocks = AidokuRoleFilter.classify(groupedBlocks, bandLayout),
                                            raster = gray,
                                            pageWidth = bandW,
                                            pageHeight = bandH,
                                            layout = bandLayout,
                                            direction = readingDirection,
                                        )
                                        val rubyRefinedBlocks = if (ocr is Ocr &&
                                            ocr.isAidokuPpocrv6 &&
                                            classifiedBlocks.any { it.readings.isNotEmpty() }
                                        ) {
                                            val rubyMinConf = minOf(0.30, cfg.ocr.minProb.toDouble())
                                            AidokuGrouping.rereadRuby(
                                                blocks = classifiedBlocks,
                                                lines = refinedLines,
                                                minConfidence = rubyMinConf,
                                            ) { polygon -> ocr.recognizeAidokuCharacters(bandInput, polygon) }
                                        } else {
                                            classifiedBlocks
                                        }
                                        val withInterior = if (usePureAidokuS6S7) {
                                            AidokuInterior.apply(rubyRefinedBlocks, gray, bandW, bandH, bandLayout)
                                        } else {
                                            rubyRefinedBlocks
                                        }
                                        accOcrMs += System.currentTimeMillis() - tOcr
                                        allLayout.addAll(bandLayout.map { AidokuPipelineSupport.offsetLayoutY(it, y0.toDouble()) })
                                        for (blk in withInterior) {
                                            allBlocks.add(
                                                AidokuPipelineSupport.offsetBlockY(
                                                    block = blk,
                                                    dy = y0.toDouble(),
                                                    idOffset = blockIdCursor,
                                                    orderOffset = orderCursor,
                                                    lineIdOffset = lineIdCursor,
                                                ),
                                            )
                                        }
                                        lineIdCursor += (withInterior.flatMap { it.erasableLines }.maxOfOrNull { it.id }?.coerceAtLeast(-1) ?: -1) + 1
                                        blockIdCursor += (withInterior.maxOfOrNull { it.id } ?: -1) + 1
                                        orderCursor += (withInterior.maxOfOrNull { it.readingOrder } ?: -1) + 1
                                    }
                                    }
                                } finally {
                                    if (!isSingleBand) bandInput.close()
                                }
                            } finally {
                                if (!isSingleBand) bandBmp.recycle()
                            }
                        }

                        aidokuLayout = allLayout
                        detectMs = accDetectMs
                        if (totalDetectedLines == 0) {
                            val progress = PageProgress(page.width, page.height, emptyList(), noTextDetected = true)
                                .also { it.validateFor(page.width, page.height) }
                            val analysis = PageAnalysis(ensureMaskOrBlank(), emptyList(), progress)
                            currentCoroutineContext().ensureActive()
                            transferRequested = true
                            return@coroutineScope PageResult.Skipped(
                                "No text detected",
                                PageStats(0, 0, 0, detectMs, 0, 0, 0, 0, wallMs = System.currentTimeMillis() - tWall),
                                analysis,
                            )
                        }

                        val (backgroundGhosts, settledBlocks) = if (usePureAidokuS6S7) {
                            val bg = allBlocks.filter { it.role == AidokuRole.BACKGROUND }
                            val active = allBlocks.filter { it.role != AidokuRole.BACKGROUND }
                            bg to active
                        } else {
                            val settledArtBlocks = settleAidokuBlocksCore(
                                blocks = allBlocks,
                                layout = aidokuLayout,
                                page = input.bitmap,
                            )
                            val bg = settledArtBlocks.filter { it.role == AidokuRole.BACKGROUND }
                            val active = applyIgnoreBubbleFilter(
                                blocks = settledArtBlocks.filter { it.role != AidokuRole.BACKGROUND },
                                page = input.bitmap,
                                ignoreBubble = cfg.ocr.ignoreBubble,
                            )
                            bg to active
                        }
                        initialOcrMs = accOcrMs.coerceAtLeast(System.currentTimeMillis() - tFrontStart - detectMs)

                        if (settledBlocks.isEmpty()) {
                            val progress = PageProgress(page.width, page.height, emptyList(), noTextDetected = true)
                                .also { it.validateFor(page.width, page.height) }
                            val analysis = PageAnalysis(ensureMaskOrBlank(), emptyList(), progress)
                            currentCoroutineContext().ensureActive()
                            transferRequested = true
                            return@coroutineScope PageResult.Skipped(
                                "No text detected",
                                PageStats(
                                    totalDetectedLines,
                                    0,
                                    0,
                                    detectMs,
                                    initialOcrMs,
                                    0,
                                    0,
                                    0,
                                    wallMs = System.currentTimeMillis() - tWall,
                                ),
                                analysis,
                            )
                        }

                        aidokuKeptBackgroundBlocks = backgroundGhosts
                        aidokuBlocks = settledBlocks
                        val builtRegions = ArrayList<TextRegion>(settledBlocks.size)
                        for (blk in settledBlocks) {
                            val translatable = if (usePureAidokuS6S7 && cfg.translator.aidokuProtocol) {
                                blk.sourceText.isNotBlank()
                            } else {
                                isAidokuBlockTranslatable(blk)
                            }
                            val reg = aidokuBlockToTextRegion(
                                block = blk,
                                pageWidth = page.width,
                                pageHeight = page.height,
                                translatable = translatable,
                                minProb = cfg.ocr.minProb,
                            )
                            if (!translatable ||
                                (
                                    !(usePureAidokuS6S7 && cfg.translator.aidokuProtocol) &&
                                        ((reg.x1 - reg.x0) < 8f || (reg.y1 - reg.y0) < 8f)
                                    )
                            ) {
                                reg.preserveOriginal = true
                                intentionallyKept += reg.lines
                            }
                            if (blk.readings.isNotEmpty()) {
                                regionReadings[reg] = blk.readings
                            }
                            builtRegions.add(reg)
                        }
                        regions = builtRegions
                        previousStates = null
                    } else {
                        val tDet = System.currentTimeMillis()
                        val detection = detector.detectAnalysis(input)
                        mask = detection.textMask
                        detectMs = System.currentTimeMillis() - tDet
                        currentCoroutineContext().ensureActive()
                        if (detection.lines.isEmpty()) {
                            val progress = PageProgress(page.width, page.height, emptyList(), noTextDetected = true)
                                .also { it.validateFor(page.width, page.height) }
                            val analysis = PageAnalysis(requireNotNull(mask), emptyList(), progress)
                            currentCoroutineContext().ensureActive()
                            transferRequested = true
                            return@coroutineScope PageResult.Skipped(
                                "No text detected",
                                PageStats(0, 0, 0, detectMs, 0, 0, 0, 0, wallMs = System.currentTimeMillis() - tWall),
                                analysis,
                            )
                        }
                        stage = "ocr"
                        val tOcr = System.currentTimeMillis()
                        intentionallyKept += recognizeAnalysis(input, detection.lines)
                        currentCoroutineContext().ensureActive()
                        val groupingContext = currentCoroutineContext()
                        val readGroupingRow: (Int, Int, IntArray) -> Unit = { x, y, row ->
                            input.bitmap.getPixels(row, 0, row.size, x, y, row.size, 1)
                        }
                        val readGroupingRect: (Int, Int, Int, Int, IntArray) -> Unit = { x, y, w, h, dst ->
                            input.bitmap.getPixels(dst, 0, w, x, y, w, h)
                        }
                        val checkGroupingActive = { groupingContext.ensureActive() }
                        val grouped = markIntentionallyKeptForGrouping(
                            Grouping.group(detection.lines),
                            intentionallyKept,
                        )
                        val polaritySplit = splitOppositePolarityRegions(
                            grouped,
                            page.width,
                            page.height,
                            // Polarity and enclosure use the same original-source white view as detection and OCR.
                            readArgbRow = readGroupingRow,
                            checkActive = checkGroupingActive,
                            readArgbRect = readGroupingRect,
                        )
                        val balloonRefined = refineVerticalBalloonGroups(
                            polaritySplit,
                            page.width,
                            page.height,
                            // Enclosure uses the same original-source white view as detection and OCR.
                            // Raw hidden RGB would otherwise split columns inside a transparent balloon.
                            readArgbRow = readGroupingRow,
                            checkActive = checkGroupingActive,
                            readArgbRect = readGroupingRect,
                        )
                        regions = suppressAttachedFuriganaRegions(balloonRefined, inpainter.bboxPad)
                        previousStates = null
                        // Include the initial grouping cost in recognition, as before.
                        initialOcrMs = System.currentTimeMillis() - tOcr
                    }
                } else {
                    val progress = requireNotNull(savedProgress)
                    // Borrowed mask and mutable analysis stay caller-owned even on failure/cancellation.
                    mask =
                        requireNotNull(previous.mask.copy(Bitmap.Config.ARGB_8888, false)) {
                            "Could not copy saved OCR mask"
                        }
                    regions = progress.toTextRegionsUnchecked()
                    previousStates = progress.regions.map { it.state }
                    progress.regions.zip(regions).forEach { (saved, region) ->
                        saved.lines.zip(region.lines).forEach { (line, live) ->
                            if (line.intentionallyKept) intentionallyKept += live
                        }
                    }
                }
                val lines = regions.flatMap { it.lines }
                stage = "ocr"
                val tOcr = System.currentTimeMillis()
                val retryRegions = if (previousStates == null) {
                    regions
                } else {
                    regions.filterIndexed { index, _ ->
                        previousStates[index] == RegionState.OCR_PENDING
                    }
                }
                if (previousStates != null) {
                    val unread = retryRegions.flatMap { it.lines }.filter {
                        it.text.isBlank() &&
                            it !in intentionallyKept
                    }
                    intentionallyKept += recognizeAnalysis(input, unread, siblingQuads = lines.map { it.quad })
                }
                currentCoroutineContext().ensureActive()
                val selection = selectOcrRegions(retryRegions, intentionallyKept)
                val textRegions = selection.ready
                val ocrMs = initialOcrMs + System.currentTimeMillis() - tOcr
                stage = "translate"
                val tTr = System.currentTimeMillis()
                var usage: Usage? = null
                val sources = textRegions.map { it.sourceText }
                val regionIndexByRef = IdentityHashMap<TextRegion, Int>(regions.size)
                regions.forEachIndexed { idx, reg -> regionIndexByRef[reg] = idx }
                val readySet = textRegions.toSet()
                val eligibleFlags = BooleanArray(regions.size) { idx ->
                    val r = regions[idx]
                    r in readySet && (previousStates == null || previousStates[idx] == RegionState.OCR_PENDING)
                }
                val canStartTranslation = translator !is LlmTranslator || translator.canStartRequest(options)
                val speculativeStyleJob: Deferred<List<AidokuBlock>?>? =
                    if (usePureAidokuS6S7 && aidokuBlocks != null && translator != null && sources.isNotEmpty() && canStartTranslation) {
                        val blocksSnap = aidokuBlocks
                        async(Dispatchers.Default) {
                            try {
                                AidokuStyle.estimate(
                                    rgbSource = AidokuBitmapRgbSource(input.bitmap),
                                    blocks = blocksSnap,
                                    checkActive = { context.ensureActive() },
                                )
                            } catch (cancelled: CancellationException) {
                                throw cancelled
                            } catch (_: Exception) {
                                null
                            }
                        }
                    } else {
                        null
                    }
                val speculative: SpeculativeInpaint? = if (translator != null && sources.isNotEmpty() && canStartTranslation) {
                    val predictedErased = if (usePureAidokuS6S7 && aidokuBlocks != null) {
                        AidokuPipelineSupport.predictAidokuErasedFlags(aidokuBlocks, aidokuLayout, eligibleFlags)
                    } else {
                        predictedSpeculativeErasedMask(regions, previousStates, selection)
                    }
                    if (predictedErased.any { it }) {
                        val clones = regions.mapIndexed { index, region ->
                            cloneRegionForSpeculativeInpaint(region, preserveOriginal = !predictedErased[index])
                        }
                        val blocksSnapshot = aidokuBlocks
                            ?: if (previous != null && inpainter.hasMaskUnet) {
                                regions.mapIndexed { idx, reg -> textRegionToAidokuBlock(idx, reg) }
                            } else {
                                null
                            }
                        val fallbackMaskForInpaint = if (blocksSnapshot == null) ensureMaskOrBlank() else null
                        val layoutSnapshot = aidokuLayout
                        val backgroundGhostsSnapshot = aidokuKeptBackgroundBlocks
                        val job = async(Dispatchers.Default) {
                            val specCtx = currentCoroutineContext()
                            val tIp = System.currentTimeMillis()
                            try {
                                if (usePureAidokuS6S7 && blocksSnapshot != null) {
                                    val erasedB = blocksSnapshot.filterIndexed { idx, _ -> predictedErased[idx] }
                                    val keptB = blocksSnapshot.filterIndexed { idx, _ -> !predictedErased[idx] } +
                                        backgroundGhostsSnapshot
                                    val (s6Bmp, cleanedBmp) = if (pageBands.size > 1) {
                                        AidokuPipelineSupport.runAidokuS6S7Banded(
                                            inpainter = inpainter,
                                            page = page,
                                            input = input,
                                            erasedBlocks = erasedB,
                                            keptBlocks = keptB,
                                            layout = layoutSnapshot,
                                            regions = clones,
                                            bands = pageBands,
                                            checkActive = { specCtx.ensureActive() },
                                        )
                                    } else {
                                        val pair = inpainter.buildAidokuTightAndDilatedMasks(
                                            input = input,
                                            erasedBlocks = erasedB,
                                            keptBlocks = keptB,
                                            layout = layoutSnapshot,
                                            checkActive = { specCtx.ensureActive() },
                                        )
                                        speculativeMask.set(pair.tightBitmap)
                                        val outBmp = inpainter.inpaintAidokuDirectAot(
                                            page = page,
                                            input = input,
                                            maskBytes = pair.dilatedBytes,
                                            regions = clones,
                                            checkActive = { specCtx.ensureActive() },
                                        )
                                        pair.tightBitmap to outBmp
                                    }
                                    speculativeMask.set(s6Bmp)
                                    speculativeBitmap.set(cleanedBmp)
                                    SpeculativeOutcome(cleanedBmp, System.currentTimeMillis() - tIp, null)
                                } else {
                                    val (effectiveMask, extraAllow) = if (blocksSnapshot != null) {
                                        val erasedB = blocksSnapshot.filterIndexed { idx, _ -> predictedErased[idx] }
                                        val keptB = blocksSnapshot.filterIndexed { idx, _ -> !predictedErased[idx] } +
                                            backgroundGhostsSnapshot
                                        val (s6Bmp, refinedErased) = inpainter.buildAidokuMask(
                                            input = input,
                                            erasedBlocks = erasedB,
                                            keptBlocks = keptB,
                                            layout = layoutSnapshot,
                                            checkActive = { specCtx.ensureActive() },
                                        )
                                        speculativeMask.set(s6Bmp)
                                        val extra = buildAidokuExtraAllow(
                                            regions = clones,
                                            erasedFlags = predictedErased,
                                            blocksSnapshot = blocksSnapshot,
                                            refinedErased = refinedErased,
                                            pageW = page.width,
                                            pageH = page.height,
                                        )
                                        s6Bmp to extra
                                    } else {
                                        requireNotNull(fallbackMaskForInpaint) to emptyMap()
                                    }
                                    val bmp = inpainter.inpaintAnalysis(
                                        page = page,
                                        input = input,
                                        regions = clones,
                                        textMask = effectiveMask,
                                        extraAllowByRegion = extraAllow,
                                    )
                                    // Publish immediately before returning so cancellation at await() cannot leak bmp.
                                    speculativeBitmap.set(bmp)
                                    SpeculativeOutcome(bmp, System.currentTimeMillis() - tIp, null)
                                }
                            } catch (cancelled: CancellationException) {
                                throw cancelled
                            } catch (error: Exception) {
                                // Contain ordinary inpaint exceptions so they never cancel sibling translation
                                // or invert "translate" failure precedence. Fatal Errors still propagate.
                                SpeculativeOutcome(null, System.currentTimeMillis() - tIp, error)
                            }
                        }
                        SpeculativeInpaint(clones, predictedErased, job)
                    } else {
                        null
                    }
                } else {
                    null
                }
                var speculativeConsumed = false
                try {
                    val resumeAidokuBlocks: List<AidokuBlock>? =
                        if (aidokuBlocks == null &&
                            previous != null &&
                            cfg.translator.aidokuProtocol &&
                            translator is LlmTranslator &&
                            sources.isNotEmpty()
                        ) {
                            regions.mapIndexed { idx, reg -> textRegionToAidokuBlock(idx, reg) }
                        } else {
                            null
                        }
                    val protocolBlocks = aidokuBlocks ?: resumeAidokuBlocks
                    val useAidokuProtocol = cfg.translator.aidokuProtocol &&
                        translator is LlmTranslator &&
                        protocolBlocks != null &&
                        sources.isNotEmpty()
                    var settledAidokuBlocks: List<AidokuBlock>? = aidokuBlocks
                    var pendingGlossaryTerms: List<AidokuTerm>? = null
                    val aidokuUntranslatedIndices = HashSet<Int>()
                    val translations = if (sources.isEmpty()) {
                        emptyList()
                    } else if (useAidokuProtocol) {
                        val blocksLocal = checkNotNull(protocolBlocks)
                        val isFreshAidokuPass = aidokuBlocks != null
                        val readyIndices = textRegions.mapNotNull { regionIndexByRef[it] }
                        val pageW = page.width.toDouble().coerceAtLeast(1.0)
                        val pageH = page.height.toDouble().coerceAtLeast(1.0)
                        val segInputs = readyIndices.map { rIdx ->
                            val blk = blocksLocal[rIdx]
                            val clamped = blk.bounds.intersectOrEmpty(AidokuRect.fromXYWH(0.0, 0.0, pageW, pageH))
                            val norm = doubleArrayOf(
                                (clamped.minX / pageW).coerceIn(0.0, 1.0),
                                (clamped.minY / pageH).coerceIn(0.0, 1.0),
                                (clamped.width / pageW).coerceIn(0.0, 1.0),
                                (clamped.height / pageH).coerceIn(0.0, 1.0),
                            )
                            AidokuSegmentInput(
                                id = "v2-block-${blk.id}",
                                text = blk.sourceText,
                                bounds = norm,
                                readings = blk.readings,
                            )
                        }
                        val imgB64 = if (cfg.translator.sendPageImage) {
                            AidokuTranslationProtocol.encodePageJpeg(input.bitmap)?.let {
                                android.util.Base64.encodeToString(it, android.util.Base64.NO_WRAP)
                            }
                        } else {
                            null
                        }
                        val manualGlossary = if (options.glossary.isNotEmpty()) {
                            LinkedHashMap<String, String>(options.glossary.size).apply {
                                for (entry in options.glossary) {
                                    put(entry.source, entry.target)
                                }
                            }
                        } else {
                            emptyMap()
                        }
                        val extraGuidance = buildList {
                            if (options.styleNote.isNotBlank()) add(options.styleNote.trim())
                            for (entry in options.glossary) {
                                if (entry.note.isNotBlank()) add("${entry.source}: ${entry.note.trim()}")
                            }
                        }
                        val customInstructions = if (extraGuidance.isEmpty()) {
                            AidokuTranslationProtocol.DEFAULT_INSTRUCTIONS
                        } else {
                            AidokuTranslationProtocol.DEFAULT_INSTRUCTIONS + " " + extraGuidance.joinToString("; ")
                        }
                        val aidokuRes = translator.translateAidokuPage(
                            segments = segInputs,
                            sourceLanguage = cfg.translator.fromLangName,
                            targetLanguage = cfg.translator.toLangName,
                            imageBase64Jpeg = imgB64,
                            glossaryText = null,
                            filtersSFX = isFreshAidokuPass,
                            filtersBackground = isFreshAidokuPass,
                            collectsTerms = glossary != null,
                            customInstructions = customInstructions,
                            glossary = glossary,
                            manualGlossary = manualGlossary,
                        )
                        if (aidokuRes.error != null) {
                            runCatching { Log.e(TAG, "$stage failed: ${aidokuRes.error}") }
                            return@coroutineScope PageResult.Failed(
                                "$stage: ${aidokuRes.error}",
                                aidokuRes.failure ?: ProcessingFailure(
                                    ProcessingStage.TRANSLATE,
                                    FailureKind.UNKNOWN,
                                ),
                            )
                        }
                        usage = aidokuRes.usage
                        if (glossary != null) {
                            pendingGlossaryTerms = AidokuGlossary.markReadTerms(
                                aidokuRes.terms,
                                readyIndices.map { blocksLocal[it] },
                            )
                        }
                        val byId = aidokuRes.translations.associateBy { it.id }
                        val updatedBlocks = blocksLocal.toMutableList()
                        val outList = ArrayList<String>(textRegions.size)
                        for (i in textRegions.indices) {
                            val rIdx = readyIndices[i]
                            val origBlk = blocksLocal[rIdx]
                            val seg = checkNotNull(byId["v2-block-${origBlk.id}"]) {
                                "Missing Aidoku translation for v2-block-${origBlk.id}"
                            }
                            val applied = AidokuTranslationProtocol.applyBlockReply(origBlk, seg, cfg.translator.toLangName)
                            updatedBlocks[rIdx] = applied
                            if (applied.translation == null) {
                                aidokuUntranslatedIndices.add(rIdx)
                            }
                            outList.add(applied.translation ?: origBlk.sourceText)
                        }
                        if (isFreshAidokuPass) {
                            settledAidokuBlocks = updatedBlocks
                        }
                        outList
                    } else {
                        when (translator) {
                            is LlmTranslator -> translator.translateDetailedWithReadings(
                                queries = sources,
                                options = options,
                                readingsByRegion = textRegions.map { regionReadings[it].orEmpty() },
                            ).let { result ->
                                if (result.error != null) {
                                    runCatching { Log.e(TAG, "$stage failed: ${result.error}") }
                                    return@coroutineScope PageResult.Failed(
                                        "$stage: ${result.error}",
                                        result.failure ?: ProcessingFailure(
                                            ProcessingStage.TRANSLATE,
                                            FailureKind.UNKNOWN,
                                        ),
                                    )
                                }
                                usage = result.usage
                                result.translations
                            }
                            null -> sources
                            else -> translator.translate(sources, options)
                        }
                    }
                    withInvalidTranslationResponse {
                        check(translations.size == sources.size && translations.all { it.hasTranslationContent() }) {
                            "Incomplete translation: expected ${sources.size} usable results, received ${translations.size}"
                        }
                    }
                    textRegions.forEachIndexed { i, region ->
                        val guarded = if (aidokuBlocks != null && !useAidokuProtocol) {
                            AidokuTranslationLengthCap.capped(
                                AidokuReplyGuard.decodingLeakedEscapes(translations[i], source = region.sourceText),
                                sourceText = region.sourceText,
                            )
                        } else {
                            translations[i]
                        }
                        region.translatedText = guarded
                        val rIdx = regionIndexByRef[region]
                        if (rIdx != null && !useAidokuProtocol && settledAidokuBlocks != null) {
                            val list = settledAidokuBlocks.toMutableList()
                            list[rIdx] = list[rIdx].copy(translation = guarded)
                            settledAidokuBlocks = list
                        }
                    }
                    if ((usePureAidokuS6S7 || useAidokuProtocol) && aidokuBlocks != null && settledAidokuBlocks != null) {
                        settledAidokuBlocks = AidokuPipelineSupport.settlePostTranslation(
                            output = settledAidokuBlocks,
                            interior = aidokuBlocks,
                            layout = aidokuLayout,
                            borderArtifactCheck = { blk -> isSpikyBorderDotDashArtifact(input.bitmap, blk) },
                            ignoreBubbleCheck = { blk ->
                                cfg.ocr.ignoreBubble in 1..50 &&
                                    shouldIgnoreBlockByBubbleColor(input.bitmap, blk.bounds, cfg.ocr.ignoreBubble)
                            },
                        )
                    }
                    currentCoroutineContext().ensureActive()
                    val translateMs = System.currentTimeMillis() - tTr
                    val kept = if (translator != null) {
                        val baseKept = if (useAidokuProtocol && usePureAidokuS6S7) {
                            val re = cfg.translator.filterText?.takeIf { it.isNotEmpty() }?.let {
                                runCatching { Regex(it) }.getOrNull()
                            }
                            textRegions.filter { reg ->
                                val t = reg.translatedText.trim()
                                t.isNotEmpty() && (re == null || !re.containsMatchIn(t))
                            }
                        } else {
                            TextFilter.apply(textRegions, cfg.translator.filterText)
                        }
                        val settledLocal = settledAidokuBlocks
                        if ((usePureAidokuS6S7 || useAidokuProtocol) && settledLocal != null) {
                            baseKept.filter { reg ->
                                val rIdx = regionIndexByRef[reg] ?: return@filter true
                                val blk = settledLocal[rIdx]
                                blk.role != AidokuRole.BACKGROUND &&
                                    blk.translation != null &&
                                    !AidokuRoleFilter.keepsSource(blk)
                            }
                        } else if (useAidokuProtocol && aidokuUntranslatedIndices.isNotEmpty()) {
                            baseKept.filter { reg ->
                                val rIdx = regionIndexByRef[reg] ?: return@filter true
                                rIdx !in aidokuUntranslatedIndices
                            }
                        } else {
                            baseKept
                        }
                    } else {
                        textRegions
                    }
                    val states = resolvedRegionStates(regions, previousStates, selection, kept.toSet())
                    regions.forEachIndexed { index, region ->
                        region.preserveOriginal = states[index] != RegionState.TRANSLATED
                    }
                    val translatedCount = states.count { it == RegionState.TRANSLATED }
                    val hasPending = states.any { it == RegionState.OCR_PENDING }
                    val progress = PageProgress.capture(page.width, page.height, regions, states, intentionallyKept)
                    // A resumed journal needs final progress even when every newly resolved group was
                    // intentionally kept. Returning Skipped would leave its old pending state open.
                    if (translatedCount == 0 && !hasPending && previous == null) {
                        currentCoroutineContext().ensureActive()
                        if (glossary != null) {
                            pendingGlossaryTerms?.let(glossary::record)
                        }
                        val skippedAnalysis = PageAnalysis(ensureMaskOrBlank(), regions, progress)
                        currentCoroutineContext().ensureActive()
                        transferRequested = true
                        return@coroutineScope PageResult.Skipped(
                            "All regions intentionally kept",
                            PageStats(
                                lines.size,
                                regions.size,
                                0,
                                detectMs,
                                ocrMs,
                                translateMs,
                                0,
                                0,
                                wallMs = System.currentTimeMillis() - tWall,
                                promptTokens = usage?.promptTokens ?: 0,
                                completionTokens = usage?.completionTokens ?: 0,
                            ),
                            skippedAnalysis,
                        )
                    }

                    var inpaintMs = 0L
                    var renderMs = 0L
                    if (translatedCount == 0) {
                        speculativeStyleJob?.cancel()
                        speculative?.job?.cancel()
                        speculative?.job?.join()
                        speculativeBitmap.getAndSet(null)?.takeIf { it !== page }?.recycle()
                        speculativeMask.getAndSet(null)?.takeIf { it !== mask }?.recycle()
                        stage = "render"
                        rendered =
                            requireNotNull(page.copy(Bitmap.Config.ARGB_8888, true)) {
                                "Could not copy partial OCR page"
                            }
                    } else {
                        val useAidokuLayoutPainter = usePureAidokuS6S7 &&
                            settledAidokuBlocks != null
                        val styledBlocksForLayout: List<AidokuBlock>? = if (useAidokuLayoutPainter) {
                            val preStyled = speculativeStyleJob?.await()
                            val currentBlocks = checkNotNull(settledAidokuBlocks)
                            val styledSource = if (preStyled != null && preStyled.size == currentBlocks.size) {
                                currentBlocks.mapIndexed { idx, blk -> blk.copy(style = preStyled[idx].style) }
                            } else {
                                AidokuStyle.estimate(
                                    rgbSource = AidokuBitmapRgbSource(input.bitmap),
                                    blocks = currentBlocks,
                                    checkActive = { context.ensureActive() },
                                )
                            }
                            styledSource.filterIndexed { idx, _ -> states[idx] == RegionState.TRANSLATED }
                        } else {
                            speculativeStyleJob?.cancel()
                            null
                        }
                        val aidokuMeasurer = if (useAidokuLayoutPainter) AndroidAidokuTextMeasurer(typeface) else null

                        stage = "inpaint"
                        val exactMatch = speculative != null &&
                            speculativeErasedMatches(speculative.predictedErased, states)
                        val placementJob: Deferred<List<AidokuPlacedText>>? = if (useAidokuLayoutPainter && styledBlocksForLayout != null && aidokuMeasurer != null) {
                            async(Dispatchers.Default) {
                                AidokuLayout.place(
                                    blocks = styledBlocksForLayout,
                                    pageWidth = page.width.toDouble(),
                                    pageHeight = page.height.toDouble(),
                                    measurer = aidokuMeasurer,
                                    rgbSource = AidokuBitmapRgbSource(input.bitmap),
                                    renderConfig = cfg.render,
                                )
                            }
                        } else {
                            null
                        }
                        if (exactMatch) {
                            speculativeConsumed = true
                            val outcome = speculative.job.await()
                            outcome.failure?.let { throw it }
                            speculativeMask.getAndSet(null)?.let { adoptedS6 ->
                                if (adoptedS6 !== mask) {
                                    mask?.recycle()
                                    mask = adoptedS6
                                }
                            }
                            cleaned = requireNotNull(speculativeBitmap.getAndSet(null) ?: outcome.bitmap)
                            for (i in regions.indices) {
                                val clone = speculative.clones[i]
                                val live = regions[i]
                                live.onArt = clone.onArt
                                live.dbgStd = clone.dbgStd
                                live.dbgWhite = clone.dbgWhite
                            }
                            inpaintMs = outcome.elapsedMs
                        } else {
                            speculative?.job?.cancel()
                            speculative?.job?.join()
                            speculativeBitmap.getAndSet(null)?.takeIf { it !== page }?.recycle()
                            speculativeMask.getAndSet(null)?.takeIf { it !== mask }?.recycle()
                            val tIp = System.currentTimeMillis()
                            val blocksSnapshot = aidokuBlocks
                                ?: if (previous != null && inpainter.hasMaskUnet) {
                                    regions.mapIndexed { idx, reg -> textRegionToAidokuBlock(idx, reg) }
                                } else {
                                    null
                                }
                            if (usePureAidokuS6S7 && blocksSnapshot != null) {
                                val actualErased = BooleanArray(regions.size) { states[it] == RegionState.TRANSLATED }
                                val erasedB = blocksSnapshot.filterIndexed { idx, _ -> actualErased[idx] }
                                val keptB = blocksSnapshot.filterIndexed { idx, _ -> !actualErased[idx] } +
                                    aidokuKeptBackgroundBlocks
                                val (s6Bmp, cleanedBmp) = if (pageBands.size > 1) {
                                    AidokuPipelineSupport.runAidokuS6S7Banded(
                                        inpainter = inpainter,
                                        page = page,
                                        input = input,
                                        erasedBlocks = erasedB,
                                        keptBlocks = keptB,
                                        layout = aidokuLayout,
                                        regions = regions,
                                        bands = pageBands,
                                        checkActive = { context.ensureActive() },
                                    )
                                } else {
                                    val pair = inpainter.buildAidokuTightAndDilatedMasks(
                                        input = input,
                                        erasedBlocks = erasedB,
                                        keptBlocks = keptB,
                                        layout = aidokuLayout,
                                        checkActive = { context.ensureActive() },
                                    )
                                    val outBmp = try {
                                        inpainter.inpaintAidokuDirectAot(
                                            page = page,
                                            input = input,
                                            maskBytes = pair.dilatedBytes,
                                            regions = regions,
                                            checkActive = { context.ensureActive() },
                                        )
                                    } catch (err: Throwable) {
                                        pair.tightBitmap.recycle()
                                        throw err
                                    }
                                    pair.tightBitmap to outBmp
                                }
                                mask?.recycle()
                                mask = s6Bmp
                                cleaned = cleanedBmp
                            } else {
                                val extraAllow = if (blocksSnapshot != null) {
                                    val actualErased = BooleanArray(regions.size) { states[it] == RegionState.TRANSLATED }
                                    val erasedB = blocksSnapshot.filterIndexed { idx, _ -> actualErased[idx] }
                                    val keptB = blocksSnapshot.filterIndexed { idx, _ -> !actualErased[idx] } +
                                        aidokuKeptBackgroundBlocks
                                    val (s6Bmp, refinedErased) = inpainter.buildAidokuMask(
                                        input = input,
                                        erasedBlocks = erasedB,
                                        keptBlocks = keptB,
                                        layout = aidokuLayout,
                                        checkActive = { context.ensureActive() },
                                    )
                                    mask?.recycle()
                                    mask = s6Bmp
                                    buildAidokuExtraAllow(
                                        regions = regions,
                                        erasedFlags = actualErased,
                                        blocksSnapshot = blocksSnapshot,
                                        refinedErased = refinedErased,
                                        pageW = page.width,
                                        pageH = page.height,
                                    )
                                } else {
                                    emptyMap()
                                }
                                // Always render against the original; prior successful targets never re-enter the API.
                                cleaned = inpainter.inpaintAnalysis(
                                    page = page,
                                    input = input,
                                    regions = regions,
                                    textMask = ensureMaskOrBlank(),
                                    extraAllowByRegion = extraAllow,
                                )
                            }
                            inpaintMs = System.currentTimeMillis() - tIp
                        }
                        currentCoroutineContext().ensureActive()
                        stage = "render"
                        val tRn = System.currentTimeMillis()
                        rendered = if (placementJob != null && styledBlocksForLayout != null && aidokuMeasurer != null) {
                            val placed = placementJob.await()
                            val protected = protectedRegionBounds(regions, page.width, page.height)
                            AidokuPainter.paintWithProtection(
                                background = requireNotNull(cleaned),
                                blocks = styledBlocksForLayout,
                                placed = placed,
                                protectedBounds = protected,
                                measurer = aidokuMeasurer,
                                baseTypeface = typeface,
                                renderConfig = cfg.render,
                                artRgbSource = AidokuBitmapRgbSource(input.bitmap),
                            ).first
                        } else {
                            Renderer.render(requireNotNull(cleaned), regions, cfg.render, typeface, cfg.translator.toLangName)
                        }
                        renderMs = System.currentTimeMillis() - tRn
                        cleaned.takeIf { it !== page }?.recycle()
                        cleaned = null
                    }
                    val finalProgress = if (translatedCount > 0) {
                        progress.copy(
                            regions = progress.regions.mapIndexed { index, saved ->
                                saved.copy(onArt = regions[index].onArt)
                            },
                        )
                    } else {
                        progress
                    }
                    val analysis = PageAnalysis(ensureMaskOrBlank(), regions, finalProgress)
                    currentCoroutineContext().ensureActive()
                    val stats =
                        PageStats(
                            lines.size,
                            regions.size,
                            translatedCount,
                            detectMs,
                            ocrMs,
                            translateMs,
                            inpaintMs,
                            renderMs,
                            System.currentTimeMillis() - tWall,
                            usage?.promptTokens ?: 0,
                            usage?.completionTokens ?: 0,
                        )
                    currentCoroutineContext().ensureActive()
                    if (glossary != null) {
                        pendingGlossaryTerms?.let(glossary::record)
                    }
                    val output = requireNotNull(rendered)
                    transferRequested = true
                    if (hasPending) {
                        PageResult.Partial(
                            output,
                            stats,
                            analysis,
                        )
                    } else {
                        PageResult.Translated(output, stats, analysis)
                    }
                } finally {
                    speculativeStyleJob?.cancel()
                    if (!speculativeConsumed) speculative?.job?.cancel()
                }
            }
            // A custom component may launch structured children. Transfer only after they finish.
            transferred = transferRequested
            result
        } catch (cancelled: CancellationException) {
            throw cancelled
        } catch (error: Exception) {
            if (!options.isEmpty()) {
                runCatching { Log.e(TAG, "$stage failed") }
                return PageResult.Failed("$stage failed", pipelineFailure(stage, error))
            }
            val cause = translationFailureCause(error)
            runCatching { Log.e(TAG, "$stage failed", cause) }
            PageResult.Failed("$stage: ${cause.message}", pipelineFailure(stage, error))
        } finally {
            speculativeBitmap.getAndSet(null)?.takeIf { it !== page && it !== cleaned }?.recycle()
            speculativeMask.getAndSet(null)?.takeIf { it !== mask }?.recycle()
            cleaned?.takeIf { it !== page }?.recycle()
            if (!transferred) {
                mask?.recycle()
                rendered?.recycle()
            }
            // All structured detector/OCR/inpaint children have returned before releasing this view.
            sourceRgb?.close()
            if (ownsWorkPage) page.recycle()
        }
    }

    private suspend fun recognizeAnalysis(
        input: AnalysisRgb,
        lines: List<TextLine>,
        siblingQuads: List<List<Pt>>? = null,
    ): Set<TextLine> =
        if (ocr is Ocr) {
            ocr.recognizeAnalysis(input, lines, siblingQuads = siblingQuads)
        } else {
            ocr.recognize(input.bitmap, lines)
        }

    /**
     * 單緒暖機：對 detector / OCR / 去字三個原生 session 各空跑一次推論，完成首次 lazy 初始化。
     * 建構後、放行跨頁併發前呼叫一次（見介面說明）。三者依序（單緒），best-effort（各自 catch）。
     */
    private suspend fun recognizeAidokuLinesWithRecognizer(
        input: AnalysisRgb,
        assembled: List<AidokuLine>,
    ): List<AidokuLine> {
        if (ocr is Ocr && ocr.isAidokuPpocrv6) {
            return ocr.recognizeAidokuLines(input, assembled)
        }
        val textLines = assembled.map { line ->
            TextLine(line.polygon, line.detectionScore).apply {
                direction = if (line.vertical) "v" else "h"
            }
        }
        val ignored = recognizeAnalysis(input, textLines)
        val out = ArrayList<AidokuLine>(assembled.size)
        for (i in assembled.indices) {
            val tl = textLines[i]
            if (tl !in ignored && tl.text.isNotBlank()) {
                out.add(
                    assembled[i].copy(
                        text = tl.text,
                        confidence = 0.95f,
                        vertical = tl.direction == "v",
                    ),
                )
            }
        }
        return out
    }

    override fun warmUp() {
        AidokuResources.preloadTables()
        ownedLayoutDetector?.let { layout ->
            EngineTrace.log("warmup.layout.enter")
            layout.warmUp()
        }
        EngineTrace.log("warmup.detector.enter")
        detector.warmUp()
        EngineTrace.log("warmup.ocr.enter")
        ocr.warmUp()
        EngineTrace.log("warmup.inpainter.enter")
        inpainter.warmUp()
        EngineTrace.log("warmup.done")
    }

    /** Release model sessions and an explicitly factory-owned LLM; borrowed translators remain open. */
    override fun close() {
        runCatching { ownedLayoutDetector?.close() }
        runCatching { detector.close() }
        runCatching { ocr.close() }
        runCatching { inpainter.close() }
        runCatching { ownedLlmTranslator?.close() }
    }

    companion object {
        private const val TAG = "Pipeline"
        internal const val MAX_PAGE_PIXELS = AidokuImagePixelCap.MAX_PIXELS

        internal fun isWithinPagePixelBudget(width: Int, height: Int): Boolean =
            width > 0 && height > 0 && width.toLong() * height.toLong() <= MAX_PAGE_PIXELS
    }
}

internal fun markIntentionallyKeptForGrouping(
    regions: List<TextRegion>,
    intentionallyKept: Set<TextLine>,
): List<TextRegion> {
    if (intentionallyKept.isEmpty()) return regions
    regions.forEach { region ->
        if (region.lines.any { it in intentionallyKept }) region.preserveOriginal = true
    }
    return regions
}

private class SpeculativeOutcome(
    val bitmap: Bitmap?,
    val elapsedMs: Long,
    val failure: Exception?,
)

private class SpeculativeInpaint(
    val clones: List<TextRegion>,
    val predictedErased: BooleanArray,
    val job: Deferred<SpeculativeOutcome>,
)

internal fun cloneRegionForSpeculativeInpaint(
    region: TextRegion,
    preserveOriginal: Boolean,
): TextRegion = TextRegion(
    lines = region.lines,
    direction = region.direction,
    angle = region.angle,
    cx = region.cx,
    cy = region.cy,
    boxW = region.boxW,
    boxH = region.boxH,
).also {
    it.preserveOriginal = preserveOriginal
    it.onArt = region.onArt
    it.dbgStd = region.dbgStd
    it.dbgWhite = region.dbgWhite
}

internal fun isLikelyEchoedUntranslatedSource(sourceText: String): Boolean {
    val trimmed = sourceText.trim()
    if (trimmed.isEmpty()) return true
    if (trimmed.all { it.isDigit() }) return true
    return trimmed.all { it.code < 128 && !it.isLetterOrDigit() }
}

internal fun predictedSpeculativeErasedMask(
    regions: List<TextRegion>,
    previousStates: List<RegionState>?,
    selection: OcrRegionSelection,
): BooleanArray {
    val predictedTranslated = selection.ready
        .filterNot { isLikelyEchoedUntranslatedSource(it.sourceText) }
        .toSet()
    val predictedStates = resolvedRegionStates(regions, previousStates, selection, predictedTranslated)
    return BooleanArray(regions.size) { predictedStates[it] == RegionState.TRANSLATED }
}

internal fun speculativeErasedMatches(
    predictedErased: BooleanArray,
    actualStates: List<RegionState>,
): Boolean {
    if (predictedErased.size != actualStates.size) return false
    for (i in predictedErased.indices) {
        if (predictedErased[i] != (actualStates[i] == RegionState.TRANSLATED)) return false
    }
    return true
}

internal fun settleAidokuBlocksPreTranslation(
    blocks: List<AidokuBlock>,
    layout: List<AidokuLayoutRegion>,
    page: Bitmap,
    ignoreBubble: Int,
): List<AidokuBlock> {
    val settledArt = settleAidokuBlocksCore(blocks, layout, page)
    return applyIgnoreBubbleFilter(settledArt, page, ignoreBubble)
}

private fun settleAidokuBlocksCore(
    blocks: List<AidokuBlock>,
    layout: List<AidokuLayoutRegion>,
    page: Bitmap,
): List<AidokuBlock> {
    if (blocks.isEmpty()) return emptyList()
    val candidates = blocks.map { block ->
        if (block.role != AidokuRole.BACKGROUND && block.sourceText.isNotBlank()) {
            block.copy(translation = block.sourceText)
        } else {
            block
        }
    }
    val rescued = AidokuRoleFilter.rescuingSpeech(candidates, layout)
    val artFiltered = AidokuRoleFilter.keepingArt(rescued, layout)
    return artFiltered.map { block ->
        if (block.role != AidokuRole.BACKGROUND && isSpikyBorderDotDashArtifact(page, block)) {
            block.copy(role = AidokuRole.BACKGROUND)
        } else {
            block
        }
    }
}

private fun applyIgnoreBubbleFilter(
    blocks: List<AidokuBlock>,
    page: Bitmap,
    ignoreBubble: Int,
): List<AidokuBlock> {
    if (ignoreBubble !in 1..50 || blocks.isEmpty()) return blocks
    return blocks.map { block ->
        if (block.role != AidokuRole.BACKGROUND && shouldIgnoreBlockByBubbleColor(page, block.bounds, ignoreBubble)) {
            block.copy(role = AidokuRole.BACKGROUND)
        } else {
            block
        }
    }
}

private fun isSpikyBorderDotDashArtifact(page: Bitmap, block: AidokuBlock): Boolean {
    val text = block.sourceText
    var nonWsCount = 0
    var idx = 0
    while (idx < text.length) {
        val cp = text.codePointAt(idx)
        idx += Character.charCount(cp)
        if (Character.isWhitespace(cp)) continue
        nonWsCount++
        if (cp !in DOT_DASH_BORDER_CODEPOINTS) return false
    }
    if (nonWsCount == 0 || page.width <= 0 || page.height <= 0) return false
    val x0 = floor(block.bounds.minX).toInt().coerceIn(0, page.width - 1)
    val y0 = floor(block.bounds.minY).toInt().coerceIn(0, page.height - 1)
    val x1 = ceil(block.bounds.maxX).toInt().coerceIn(x0 + 1, page.width)
    val y1 = ceil(block.bounds.maxY).toInt().coerceIn(y0 + 1, page.height)
    val w = x1 - x0
    val h = y1 - y0
    if (w <= 0 || h <= 0) return false
    val px = IntArray(w * h)
    page.getPixels(px, 0, w, x0, y0, w, h)
    var dark = 0
    for (p in px) {
        val lum = 0.299f * ((p ushr 16) and 0xFF) + 0.587f * ((p ushr 8) and 0xFF) + 0.114f * (p and 0xFF)
        if (lum < 128f) dark++
    }
    val darkRatio = dark.toDouble() / px.size.toDouble()
    return darkRatio in 0.18..0.85
}

private val DOT_DASH_BORDER_CODEPOINTS: Set<Int> = intArrayOf(
    '…'.code,
    '‥'.code,
    '.'.code,
    '・'.code,
    '･'.code,
    '-'.code,
    '―'.code,
    'ー'.code,
    '|'.code,
    '─'.code,
    '━'.code,
).toSet()

internal fun buildAidokuExtraAllow(
    regions: List<TextRegion>,
    erasedFlags: BooleanArray,
    blocksSnapshot: List<AidokuBlock>,
    refinedErased: List<AidokuBlock>,
    pageW: Int,
    pageH: Int,
): Map<TextRegion, List<PixelBounds>> {
    if (refinedErased.isEmpty() || pageW <= 0 || pageH <= 0) return emptyMap()
    val refinedById = HashMap<Int, AidokuBlock>(refinedErased.size * 2)
    for (block in refinedErased) {
        refinedById[block.id] = block
    }
    val out = HashMap<TextRegion, List<PixelBounds>>()
    val count = minOf(regions.size, erasedFlags.size, blocksSnapshot.size)
    for (i in 0 until count) {
        if (!erasedFlags[i]) continue
        val reg = regions[i]
        val orig = blocksSnapshot[i]
        val refined = refinedById[orig.id] ?: continue
        val extras = ArrayList<PixelBounds>()
        fun addExtra(rect: AidokuRect) {
            if (!rect.isFinite || rect.isEmpty) return
            val l = (floor(rect.minX).toInt() - 4).coerceIn(0, pageW)
            val t = (floor(rect.minY).toInt() - 4).coerceIn(0, pageH)
            val r = (ceil(rect.maxX).toInt() + 4).coerceIn(0, pageW)
            val b = (ceil(rect.maxY).toInt() + 4).coerceIn(0, pageH)
            if (l < r && t < b) extras.add(PixelBounds(l, t, r, b))
        }
        for (ruby in refined.readingLines) {
            addExtra(ruby.bounds)
        }
        for (lineIdx in refined.lines.indices) {
            val rLine = refined.lines[lineIdx]
            val extendedPastOrig = lineIdx < orig.lines.size && rLine.bounds != orig.lines[lineIdx].bounds
            val outsideRegion = rLine.bounds.minX < reg.x0.toDouble() ||
                rLine.bounds.minY < reg.y0.toDouble() ||
                rLine.bounds.maxX > reg.x1.toDouble() ||
                rLine.bounds.maxY > reg.y1.toDouble()
            if (extendedPastOrig || outsideRegion) {
                addExtra(rLine.bounds)
            }
        }
        if (extras.isNotEmpty()) {
            out[reg] = extras
        }
    }
    return out
}

internal fun isAidokuBlockTranslatable(block: AidokuBlock): Boolean =
    block.role != AidokuRole.BACKGROUND &&
        block.sourceText.isNotBlank() &&
        !AidokuRoleFilter.keepsSource(block)

private fun shouldIgnoreBlockByBubbleColor(page: Bitmap, bounds: AidokuRect, ignoreBubble: Int): Boolean {
    val x0 = kotlin.math.floor(bounds.minX).toInt().coerceIn(0, page.width - 1)
    val y0 = kotlin.math.floor(bounds.minY).toInt().coerceIn(0, page.height - 1)
    val x1 = kotlin.math.ceil(bounds.maxX).toInt().coerceIn(x0 + 1, page.width)
    val y1 = kotlin.math.ceil(bounds.maxY).toInt().coerceIn(y0 + 1, page.height)
    val w = x1 - x0
    val h = y1 - y0
    if (w < 4 || h < 4) return false
    val px = IntArray(w * h)
    page.getPixels(px, 0, w, x0, y0, w, h)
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
    val ratio = if (total > 0) black.toDouble() / total * 100.0 else 0.0
    if (ratio >= ignoreBubble && ratio <= 100 - ignoreBubble) return true
    var colorful = 0
    for (p in px) {
        val r = (p shr 16) and 0xFF
        val g = (p shr 8) and 0xFF
        val b = p and 0xFF
        val gray = 0.299 * r + 0.587 * g + 0.114 * b
        val dr = r - gray
        val dg = g - gray
        val db = b - gray
        if (dr * dr + dg * dg + db * db > 100.0) {
            colorful++
            if (colorful > 10) return true
        }
    }
    return false
}

@OptIn(InternalEngineApi::class)
internal fun aidokuBlockToTextRegion(
    block: AidokuBlock,
    pageWidth: Int,
    pageHeight: Int,
    translatable: Boolean = true,
    minProb: Float = 0f,
): TextRegion {
    val maxX = pageWidth.toFloat()
    val maxY = pageHeight.toFloat()
    val dir = if (block.vertical) "v" else "h"
    val sourceLines = if (block.lines.isNotEmpty()) {
        block.lines
    } else {
        listOf(
            AidokuLine(
                id = block.id,
                polygon = block.bounds.corners(),
                bounds = block.bounds,
                vertical = block.vertical,
                detectionScore = 1f,
                text = block.sourceText.ifBlank { " " },
                confidence = 1f,
            ),
        )
    }

    fun clampQuad(poly: List<Pt>, fallbackBounds: AidokuRect): List<Pt> {
        val four = if (poly.size == 4) poly else fallbackBounds.corners()
        return four.map { pt ->
            Pt(
                x = (if (pt.x.isFinite()) pt.x else 0f).coerceIn(0f, maxX),
                y = (if (pt.y.isFinite()) pt.y else 0f).coerceIn(0f, maxY),
            )
        }
    }

    var accumulated = ""
    val textLines = sourceLines.mapIndexed { idx, ln ->
        val belowMinProb = translatable && minProb > 0f && ln.confidence < minProb
        val rawText = if (belowMinProb) "" else ln.text.ifBlank { if (idx == 0) block.sourceText else "" }
        val lineText = if (!belowMinProb && accumulated.isNotEmpty() && rawText.isNotEmpty()) {
            val joined = AidokuGrouping.joinedText(listOf(accumulated, rawText))
            val needsSpace = joined.length == accumulated.length + rawText.length + 1
            accumulated = joined
            if (needsSpace) " $rawText" else rawText
        } else {
            if (!belowMinProb && rawText.isNotEmpty()) accumulated = rawText
            rawText
        }
        val safeScore = if (ln.detectionScore.isFinite()) ln.detectionScore else 1f
        TextLine(clampQuad(ln.polygon, ln.bounds), safeScore).apply {
            direction = if (ln.vertical) "v" else "h"
            text = if (belowMinProb) "" else lineText.ifEmpty { "…" }
        }
    }

    val allPts = textLines.flatMap { it.quad }
    val minPx = allPts.minOf { it.x }
    val maxPx = allPts.maxOf { it.x }
    val minPy = allPts.minOf { it.y }
    val maxPy = allPts.maxOf { it.y }
    val tiltAngle = if (!block.vertical) {
        val degs = textLines.mapNotNull { ln ->
            val q = ln.quad
            if (q.size < 4) return@mapNotNull null
            val dx = q[1].x - q[0].x
            val dy = q[1].y - q[0].y
            if (hypot(dx.toDouble(), dy.toDouble()) < 8.0) return@mapNotNull null
            var deg = Math.toDegrees(atan2(dy.toDouble(), dx.toDouble())).toFloat()
            if (deg > 90f) deg -= 180f
            if (deg <= -90f) deg += 180f
            deg.takeIf { abs(it) <= 45f }
        }
        if (degs.isEmpty()) 0f else {
            val med = AidokuResources.median(degs.map { it.toDouble() }).toFloat()
            if (abs(med) >= 5f) med else 0f
        }
    } else {
        0f
    }
    if (abs(tiltAngle) >= 1f && allPts.isNotEmpty()) {
        val cx = allPts.sumOf { it.x.toDouble() }.div(allPts.size).toFloat()
        val cy = allPts.sumOf { it.y.toDouble() }.div(allPts.size).toFloat()
        val (bw, bh) = Grouping.orientedBox(allPts, cx, cy, tiltAngle)
        if (bw > 0f && bh > 0f) {
            return TextRegion(
                lines = textLines,
                direction = dir,
                angle = tiltAngle,
                cx = cx,
                cy = cy,
                boxW = bw,
                boxH = bh,
            )
        }
    }
    return TextRegion(
        lines = textLines,
        direction = dir,
        angle = 0f,
        cx = 0.5f * (minPx + maxPx),
        cy = 0.5f * (minPy + maxPy),
        boxW = (maxPx - minPx).coerceAtLeast(1f),
        boxH = (maxPy - minPy).coerceAtLeast(1f),
    )
}

internal fun textRegionToAidokuBlock(id: Int, region: TextRegion): AidokuBlock {
    val vertical = region.direction == "v"
    val aidokuLines = region.lines.mapIndexed { idx, ln ->
        AidokuLine(
            id = id * 1024 + idx,
            polygon = ln.quad,
            bounds = AidokuRect.fromPoints(ln.quad),
            vertical = ln.direction == "v" || (ln.direction.isEmpty() && vertical),
            detectionScore = ln.score,
            text = ln.text,
            confidence = 1f,
        )
    }
    val bounds = if (aidokuLines.isNotEmpty()) {
        aidokuLines.map { it.bounds }.reduce { acc, r -> acc.union(r) }
    } else {
        AidokuRect(region.x0.toDouble(), region.y0.toDouble(), region.x1.toDouble(), region.y1.toDouble())
    }
    return AidokuBlock(
        id = id,
        lines = aidokuLines,
        bounds = bounds,
        polygon = bounds.corners(),
        vertical = vertical,
        readingOrder = id,
        sourceText = region.sourceText,
        role = if (region.preserveOriginal) AidokuRole.BACKGROUND else AidokuRole.DIALOGUE,
    )
}
