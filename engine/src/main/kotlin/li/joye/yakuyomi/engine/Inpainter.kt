package li.joye.yakuyomi.engine

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import java.util.concurrent.locks.ReentrantReadWriteLock
import kotlin.concurrent.withLock
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.roundToInt
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive

/**
 * 去字（text removal）。真機 A/B 定案＝兩門別，皆純 NCNN（`.param`/`.bin`）：
 *  - **boxfill（快速去字）**：逐區把去字遮罩像素平塗成背景色。瞬間、不跑模型；乾淨白泡完美、壓畫面是平色塊。
 *  - **aot（AI 去字·預設）**：有充分 RGB/空間背景證據的平色區只填既有去字遮罩；不確定區保留 AOT-GAN。
 *    AOT-GAN（m-i-t 漫畫權重）整頁一次縮到 [InpainterConfig.tileSize]（768）重建背景，只貼回不確定區的遮罩。
 *    全卷積 → 任意尺寸；768＝畫質/記憶體/藏在翻譯下（§8 去字‖翻譯重疊）的甜蜜點。
 *
 * AOT I/O 契約（對齊 parity/inpaint_parity.py）：img∈[-1,1] 且洞歸零（m-i-t `img*(1-mask)`）、mask∈{0,1}(1=擦)、輸出∈[-1,1]。
 * LaMa（整頁縮 512 必糊）與 AOT 逐格（原生解析度·CPU 太貴）皆已退役移除；GPU/Vulkan 實測算不對 AOT-GAN（見 memory ncnn-vulkan-fp16）。
 */
class Inpainter private constructor(
    modelPath: String?,
    private val cfg: InpainterConfig,
    maskModelPath: String?,
    loadSiblingMaskNet: Boolean,
) : AutoCloseable {

    constructor(
        modelPath: String?,
        cfg: InpainterConfig = InpainterConfig(),
    ) : this(modelPath, cfg, maskModelPath = null, loadSiblingMaskNet = true)

    internal constructor(
        modelPath: String?,
        cfg: InpainterConfig,
        maskModelPath: String?,
    ) : this(modelPath, cfg, maskModelPath = maskModelPath, loadSiblingMaskNet = true)

    internal constructor(
        modelPath: String?,
        cfg: InpainterConfig,
        maskModelPath: String?,
        loadSiblingMaskNet: Boolean,
        @Suppress("UNUSED_PARAMETER") explicitFlag: Unit,
    ) : this(modelPath, cfg, maskModelPath, loadSiblingMaskNet)

    @Volatile
    private var ncnnHandle: Long = 0L

    @Volatile
    private var maskNetHandle: Long = 0L
    private val handleLock = ReentrantReadWriteLock()
    /** 實際生效的後端；無 adb 時由呼叫端寫進 log/圖確認。 */
    val ep: String = if (cfg.method == "boxfill") "CPU" else "NCNN-CPU"
    internal val bboxPad: Int get() = cfg.bboxPad

    init {
        try {
            if (cfg.method != "boxfill") {
                check(modelPath != null && modelPath.endsWith(".param")) { "去字需 NCNN `.param` 模型（AOT-GAN）：$modelPath" }
                check(NcnnBackend.available) { "NCNN 原生庫未載入，無法去字" }
                val bin = modelPath.removeSuffix(".param") + ".bin"
                // One AOT thread avoids the repeat instability observed with parallel FP16 inference.
                // This workaround does not establish the underlying native cause.
                ncnnHandle = NcnnBackend.createNetEx(
                    modelPath,
                    bin,
                    numThreads = AOT_NCNN_THREADS,
                    fp16Storage = true,
                    fp16Arith = true,
                )
                check(ncnnHandle != 0L) { "NCNN AOT 模型載入失敗：$modelPath" }
            }
            if (maskModelPath != null) {
                loadMaskNet(maskModelPath)
            } else if (loadSiblingMaskNet) {
                val siblingMask = modelPath?.let { java.io.File(it).parentFile?.resolve("mask_unet_s6.ncnn.param") }
                if (siblingMask != null && siblingMask.isFile && NcnnBackend.available) {
                    loadMaskNet(siblingMask.path)
                }
            }
        } catch (failure: Throwable) {
            try {
                close()
            } catch (cleanup: Throwable) {
                if (cleanup !== failure) failure.addSuppressed(cleanup)
            }
            throw failure
        }
    }

    private fun loadMaskNet(maskParamPath: String) {
        require(maskParamPath.endsWith(".param")) { "S6 遮罩模型需 NCNN `.param`：$maskParamPath" }
        check(NcnnBackend.available) { "NCNN 原生庫未載入，無法載入 S6 遮罩模型" }
        val bin = maskParamPath.removeSuffix(".param") + ".bin"
        val created = NcnnBackend.createNetEx(
            paramPath = maskParamPath,
            binPath = bin,
            numThreads = 1,
            fp16Storage = false,
            fp16Arith = false,
        )
        check(created != 0L) { "NCNN S6 Mask U-Net 模型載入失敗：$maskParamPath" }
        handleLock.writeLock().withLock {
            val prev = maskNetHandle
            maskNetHandle = created
            if (prev != 0L) NcnnBackend.releaseNet(prev)
        }
    }

    /** Caller excludes inference/close; this only observes the already-owned Net. */
    @EngineRuntimeDiagnosticsApi
    fun runtimeDiagnostics(): InpainterRuntimeSnapshot = handleLock.readLock().withLock {
        InpainterRuntimeSnapshot(
            configuration = cfg.configurationDiagnostics(),
            requestedThreads = if (cfg.method == "boxfill") 0 else AOT_NCNN_THREADS,
            net = observeRuntimeNet(ncnnHandle),
        )
    }

    suspend fun inpaint(page: Bitmap, regions: List<TextRegion>, textMask: Bitmap): Bitmap {
        val context = currentCoroutineContext()
        return AnalysisRgb.acquire(page) { context.ensureActive() }.use { input ->
            inpaintAnalysis(page, input, regions, textMask)
        }
    }

    /** Only RGB model/background input is flattened; output and certainty checks retain original ARGB. */
    internal suspend fun inpaintAnalysis(
        page: Bitmap,
        input: AnalysisRgb,
        regions: List<TextRegion>,
        textMask: Bitmap,
        extraAllowByRegion: Map<TextRegion, List<PixelBounds>> = emptyMap(),
    ): Bitmap {
        val source = input.bitmap
        require(source.width == page.width && source.height == page.height) { "RGB analysis dimensions differ" }
        val w = page.width
        val h = page.height
        currentCoroutineContext().ensureActive()
        val result = page.copy(Bitmap.Config.ARGB_8888, true)
        var transferred = false
        return try {
            val output = coroutineScope {
                currentCoroutineContext().ensureActive()
                if (cfg.method == "boxfill") {
                    val activeRegions = regions.filterNot { it.preserveOriginal }
                    if (activeRegions.isEmpty()) return@coroutineScope result
                    val protected = protectedRegionBounds(regions, w, h)
                    val radius = (cfg.maskDilate / 2f).roundToInt().coerceAtLeast(1)
                    val overhangs = InpaintMaskOverhang.findRegionOverhangs(
                        regions = regions,
                        protectedBounds = protected,
                        allowMask = null,
                        pad = cfg.bboxPad,
                        dilationRadius = radius,
                        pageWidth = w,
                        pageHeight = h,
                        readSegRoi = { rx, ry, rw, rh, dst -> textMask.getPixels(dst, 0, rw, rx, ry, rw, rh) },
                        readSourceRoi = { rx, ry, rw, rh, dst -> source.getPixels(dst, 0, rw, rx, ry, rw, rh) },
                    )
                    val basePad = cfg.bboxPad.coerceAtLeast(0) + radius
                    val fills = activeRegions.mapNotNull { region ->
                        currentCoroutineContext().ensureActive()
                        val stats = bgStats(source, textMask, region, w, h)
                        region.onArt = false
                        region.dbgStd = stats.std
                        region.dbgWhite = stats.meanLum
                        val baseBounds = removalBounds(region, basePad, w, h)
                        val overhang = overhangs[region]
                        val extraAllow = extraAllowByRegion[region].orEmpty()
                        var bounds = unionBounds(
                            baseBounds,
                            overhang?.bounds?.let { expandBounds(it, radius, w, h) },
                        )
                        for (extra in extraAllow) {
                            bounds = unionBounds(bounds, expandBounds(extra, radius, w, h))
                        }
                        val resolvedBounds = bounds ?: return@mapNotNull null
                        BoxFill(region, resolvedBounds, obliqueRegionBox(region), stats.color, overhang, extraAllow)
                    }
                    for (fill in fills) {
                        currentCoroutineContext().ensureActive()
                        val neighbors = fills.filter { it.color != fill.color && it.mayOverlap(fill) }
                        flatFill(result, source, textMask, fill, neighbors, protected)
                    }
                    return@coroutineScope result
                }

                // Share the removal mask across the flat-background shortcut and AOT forward.
                val segResult = buildSegMask(source, regions, textMask, w, h, extraAllowByRegion)
                val maskPx = segResult.maskPx
                currentCoroutineContext().ensureActive()

                // Do not hallucinate colored ink in demonstrably flat balloons. Classification reads
                // original pixels only; a failed/undersampled classification always keeps AOT.
                val radius = (cfg.maskDilate / 2f).roundToInt().coerceAtLeast(1)
                val automatic = regions.filterNot { it.preserveOriginal }.mapNotNull { region ->
                    currentCoroutineContext().ensureActive()
                    region.onArt = true
                    val bounds = segResult.extendedBounds[region]
                        ?: removalBounds(region, cfg.bboxPad.coerceAtLeast(0) + radius, w, h)
                    bounds?.let { candidateBounds ->
                        val rectBackground = flatBackground(page, textMask, candidateBounds) ?: run {
                            // Padding may touch an edge although every pixel to remove has a complete
                            // source collar. Keep prior evidence when valid; otherwise evaluate the
                            // actual mask support with the same strict RGB/spatial requirements.
                            activeMaskBounds(maskPx, w, candidateBounds)?.takeIf { it != candidateBounds }?.let { support ->
                                flatBackground(page, textMask, support)
                            }
                        } ?: flatBackgroundFromMask(page, maskPx, w, candidateBounds)
                        val contourMoat = if (rectBackground == null) {
                            contourMoatPlan(
                                page = page,
                                textMask = textMask,
                                region = region,
                                overhang = segResult.overhangs[region],
                                protected = segResult.protected,
                                extraAllow = extraAllowByRegion[region].orEmpty(),
                                radius = radius,
                                w = w,
                                h = h,
                            )
                        } else {
                            null
                        }
                        val background = rectBackground ?: contourMoat?.result?.background
                        if (background != null) {
                            region.dbgStd = background.channelStd
                            region.dbgWhite = background.meanLum
                        }
                        AutomaticFlatEntry(region, FlatBackgroundCandidate(candidateBounds, background), contourMoat)
                    }
                }
                val candidates = automatic.map { entry ->
                    if (entry.contourMoat?.result?.preserveDarkBorderAtOuterHalo == true) {
                        // Do not let an adjacent same-color rectangular fill overwrite a dark bubble border
                        // that this contour-moat region explicitly preserves at its outer halo.
                        entry.candidate.copy(background = null)
                    } else {
                        entry.candidate
                    }
                }
                automatic.forEachIndexed { index, entry ->
                    currentCoroutineContext().ensureActive()
                    val background = entry.candidate.background ?: return@forEachIndexed
                    if (entry.contourMoat != null) return@forEachIndexed
                    flatFillAutomatic(
                        result,
                        maskPx,
                        entry.candidate.bounds,
                        background.color,
                        flatBackgroundBlockers(index, candidates),
                    )
                    // Overlap with an uncertain/different-color region may leave some pixels for AOT.
                    entry.region.onArt = hasMaskPixels(maskPx, w, entry.candidate.bounds)
                }
                automatic.forEachIndexed { index, entry ->
                    currentCoroutineContext().ensureActive()
                    val plan = entry.contourMoat ?: return@forEachIndexed
                    entry.region.onArt = flatFillContourMoat(
                        result = result,
                        page = page,
                        textMask = textMask,
                        maskPx = maskPx,
                        index = index,
                        entries = automatic,
                        plan = plan,
                        radius = radius,
                        protected = segResult.protected,
                        overhangs = segResult.overhangs,
                        extraAllowByRegion = extraAllowByRegion,
                    )
                }
                if (!hasAnyMaskPixel(maskPx)) {
                    return@coroutineScope result
                }
                currentCoroutineContext().ensureActive()
                val activeCtx = currentCoroutineContext()
                inpaintWholeAotAspectPreserving(
                    result = result,
                    source = source,
                    maskPx = maskPx,
                    w = w,
                    h = h,
                    checkActive = { activeCtx.ensureActive() },
                )
                result
            }
            // Scope-completion cancellation must recycle an output that no caller received.
            currentCoroutineContext().ensureActive()
            transferred = true
            output
        } finally {
            // Includes mask creation, background analysis and boxfill failures, not only native AOT.
            if (!transferred) result.recycle()
        }
    }

    /**
     * 暖機：aot 方法對空白小圖跑一次 NCNN AOT session（首次 lazy 初始化在單緒完成）。
     * boxfill 只平塗、不跑該 session → 無需暖（也不會冷撞）。併發翻多頁前先呼叫一次。
     * AOT failures reach the lifetime owner; normal return requires its forward to complete.
     * The boxfill path intentionally requires no AOT forward.
     */
    fun warmUp() {
        warmUpMaskNet()
        if (cfg.method == "boxfill") return
        val w = 64
        val h = 64
        val page = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        try {
            val pagePx = IntArray(w * h) { idx ->
                val x = idx % w
                val y = idx / w
                val r = (x * 4) and 0xFF
                val g = (y * 4) and 0xFF
                val b = ((x + y) * 2) and 0xFF
                (0xFF shl 24) or (r shl 16) or (g shl 8) or b
            }
            page.setPixels(pagePx, 0, w, 0, 0, w, h)
            val mask = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
            try {
                val maskPx = IntArray(w * h) { idx ->
                    val x = idx % w
                    val y = idx / w
                    if (x in 20 until 44 && y in 20 until 44 && ((x + y) and 1) == 0) Color.WHITE else Color.BLACK
                }
                mask.setPixels(maskPx, 0, w, 0, 0, w, h)
                val warmLine = TextLine(
                    listOf(Pt(20f, 20f), Pt(44f, 20f), Pt(44f, 44f), Pt(20f, 44f)),
                    1f,
                ).apply { text = "あ" }
                val warmRegions = listOf(
                    TextRegion(
                        lines = listOf(warmLine),
                        direction = "h",
                        angle = 0f,
                        cx = 32f,
                        cy = 32f,
                        boxW = 24f,
                        boxH = 24f,
                    ),
                )
                val warmRadius = (cfg.maskDilate / 2f).roundToInt().coerceAtLeast(1)
                val warmBounds = PixelBounds(8, 8, 56, 56)
                repeat(3) {
                    val seg = buildSegMask(page, warmRegions, mask, w, h)
                    flatBackground(page, mask, warmBounds)
                    contourMoatPlan(
                        page = page,
                        textMask = mask,
                        region = warmRegions[0],
                        overhang = seg.overhangs[warmRegions[0]],
                        protected = seg.protected,
                        radius = warmRadius,
                        w = w,
                        h = h,
                    )
                }
                runWholeAot(page, mask, w, h).recycle()
            } finally {
                mask.recycle()
            }
        } finally {
            page.recycle()
        }
    }

    /** 去字遮罩 Bitmap（白＝要去字）。給重繪素材/視覺化用；與 inpaint 同一份 seg 細遮罩。 */
    fun buildMask(page: Bitmap, regions: List<TextRegion>, textMask: Bitmap): Bitmap {
        val w = page.width; val h = page.height
        val maskPx = buildSegMask(page, regions, textMask, w, h).maskPx
        val mask = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        var transferred = false
        return try {
            mask.setPixels(maskPx, 0, w, 0, 0, w, h)
            transferred = true
            mask
        } finally {
            if (!transferred) mask.recycle()
        }
    }

    /**
     * Build the tight S6 `mask_unet_s6` glyph segmentation mask for [regions] on [page],
     * applying Aidoku V2 S3 `AidokuLineBoxes.refine` ink-edge snapping before S6 segmentation
     * so raw detector boxes match the persisted segmentation mask produced by the full pipeline.
     */
    @InternalEngineApi
    fun buildSegmentationMask(page: Bitmap, regions: List<TextRegion>): Bitmap {
        check(hasMaskUnet) { "S6 mask_unet_s6 model is not loaded" }
        val (keptRegions, activeRegions) = regions.partition { it.preserveOriginal }
        val rawErased = activeRegions.mapIndexed { idx, r -> textRegionToAidokuBlock(idx, r) }
        val rawKept = keptRegions.mapIndexed { idx, r -> textRegionToAidokuBlock(activeRegions.size + idx, r) }
        val allLines = (rawErased + rawKept).flatMap { it.lines }
        return AnalysisRgb.acquire(page).use { input ->
            val gray = AidokuGrayRaster.fromAnalysisRgb(input)
            val snappedById = if (allLines.isEmpty()) {
                emptyMap()
            } else {
                AidokuLineBoxes.refine(
                    lines = allLines,
                    fragments = allLines,
                    layout = emptyList(),
                    gray = gray,
                    pageWidth = page.width.toDouble(),
                    pageHeight = page.height.toDouble(),
                ).associateBy { it.id }
            }
            fun applySnapped(block: AidokuBlock): AidokuBlock {
                if (block.lines.isEmpty()) return block
                val lines = block.lines.map { snappedById[it.id] ?: it }
                val bounds = lines.map { it.bounds }.reduce { acc, r -> acc.union(r) }
                return block.copy(lines = lines, bounds = bounds, polygon = bounds.corners())
            }
            buildAidokuMask(
                input = input,
                erasedBlocks = rawErased.map(::applySnapped),
                keptBlocks = rawKept.map(::applySnapped),
                layout = emptyList(),
            ).first
        }
    }

    internal val hasMaskUnet: Boolean
        get() = handleLock.readLock().withLock { maskNetHandle != 0L }

    /**
     * Aidoku V2 Stage S6 precision glyph stroke mask builder using `mask_unet_s6` (when loaded)
     * plus `PipelineLineEnds` line-end refinement and `spare` kept-line protection.
     */
    internal fun buildAidokuTightAndDilatedMasks(
        input: AnalysisRgb,
        erasedBlocks: List<AidokuBlock>,
        keptBlocks: List<AidokuBlock>,
        layout: List<AidokuLayoutRegion>,
        checkActive: () -> Unit = {},
    ): AidokuRemovalMask.MaskPair {
        val hasMaskNet = handleLock.readLock().withLock { maskNetHandle != 0L }
        val predictor: ((FloatArray, Int, Int) -> FloatArray?)? = if (hasMaskNet) {
            { chw, aw, ah -> predictMaskUnet(chw, aw, ah) }
        } else {
            null
        }
        val outputDilation = (cfg.maskDilate / 2f).roundToInt().coerceAtLeast(1)
        return AidokuRemovalMask.buildTightAndDilatedMasks(
            input = input,
            erasedBlocks = erasedBlocks,
            keptBlocks = keptBlocks,
            layout = layout,
            predictMaskNet = predictor,
            outputDilation = outputDilation,
            threshold = AidokuRemovalMask.DEFAULT_THRESHOLD,
            checkActive = checkActive,
        )
    }

    /**
     * Pure Aidoku S7 direct whole-page AOT inpainting over a single-pass dilated S6 byte mask.
     * Preserves `page.density` and every unmasked original ARGB/alpha pixel verbatim; skips
     * Yomitori FlatBackground/ContourMoat/overhang bypasses and marks erased regions `onArt = true`.
     */
    internal suspend fun inpaintAidokuDirectAot(
        page: Bitmap,
        input: AnalysisRgb,
        maskBytes: ByteArray,
        regions: List<TextRegion>,
        checkActive: () -> Unit = {},
    ): Bitmap {
        val source = input.bitmap
        val w = page.width
        val h = page.height
        require(source.width == w && source.height == h) { "RGB analysis dimensions differ" }
        require(maskBytes.size >= w * h) { "S6 mask size mismatch" }
        checkActive()
        val result = page.copy(Bitmap.Config.ARGB_8888, true)
        result.density = page.density
        var transferred = false
        return try {
            for (region in regions) {
                if (!region.preserveOriginal) region.onArt = true
            }
            var anyMasked = false
            val total = w * h
            for (i in 0 until total) {
                if (maskBytes[i].toInt() != 0) {
                    anyMasked = true
                    break
                }
            }
            if (anyMasked) {
                inpaintWholeAotAspectPreserving(
                    result = result,
                    source = source,
                    isMasked = { idx -> maskBytes[idx].toInt() != 0 },
                    w = w,
                    h = h,
                    checkActive = checkActive,
                )
            }
            currentCoroutineContext().ensureActive()
            transferred = true
            result
        } finally {
            if (!transferred) result.recycle()
        }
    }

    internal fun buildAidokuMask(
        input: AnalysisRgb,
        erasedBlocks: List<AidokuBlock>,
        keptBlocks: List<AidokuBlock>,
        layout: List<AidokuLayoutRegion>,
        checkActive: () -> Unit = {},
    ): Pair<Bitmap, List<AidokuBlock>> {
        val hasMaskNet = handleLock.readLock().withLock { maskNetHandle != 0L }
        val predictor: ((FloatArray, Int, Int) -> FloatArray?)? = if (hasMaskNet) {
            { chw, aw, ah -> predictMaskUnet(chw, aw, ah) }
        } else {
            null
        }
        return AidokuRemovalMask.buildMaskBitmap(
            input = input,
            erasedBlocks = erasedBlocks,
            keptBlocks = keptBlocks,
            layout = layout,
            predictMaskNet = predictor,
            outputDilation = 0,
            threshold = AidokuRemovalMask.DEFAULT_THRESHOLD,
            pruneOutsideSeed = false,
            checkActive = checkActive,
        )
    }

    private fun warmUpMaskNet() {
        val h = 32
        val w = 32
        handleLock.readLock().withLock {
            val handle = maskNetHandle
            if (handle == 0L) return
            val chw = FloatArray(AidokuRemovalMask.MASK_UNET_CHANNELS * h * w)
            val out = FloatArray(h * w)
            val rc = NcnnBackend.extract(
                handle = handle,
                chw = chw,
                inW = w,
                inH = h,
                inC = AidokuRemovalMask.MASK_UNET_CHANNELS,
                outNames = arrayOf("out0"),
                outs = arrayOf(out),
                flavor = MASK_UNET_FLAVOR,
            )
            check(rc == 0) { "NCNN S6 Mask U-Net warmUp failed rc=$rc" }
        }
    }

    private fun predictMaskUnet(chw: FloatArray, aw: Int, ah: Int): FloatArray? =
        handleLock.readLock().withLock {
            val handle = maskNetHandle
            if (handle == 0L) return null
            val out = FloatArray(aw * ah)
            val rc = NcnnBackend.extract(
                handle = handle,
                chw = chw,
                inW = aw,
                inH = ah,
                inC = AidokuRemovalMask.MASK_UNET_CHANNELS,
                outNames = arrayOf("out0"),
                outs = arrayOf(out),
                flavor = MASK_UNET_FLAVOR,
            )
            if (rc == 0 && out.all { it.isFinite() }) out else null
        }

    private class SegMaskResult(
        val maskPx: IntArray,
        val extendedBounds: Map<TextRegion, PixelBounds>,
        val overhangs: Map<TextRegion, RegionOverhang>,
        val protected: List<PixelBounds>,
    )

    private class ContourMoatPlan(
        val result: ContourMoatFlatBackground,
        val roi: PixelBounds,
        val regionStrokeMask: IntArray,
    )

    private class AutomaticFlatEntry(
        val region: TextRegion,
        val candidate: FlatBackgroundCandidate,
        val contourMoat: ContourMoatPlan?,
    )

    /**
     * Intersect detected strokes with padded translation regions before dilation.
     * Oblique regions follow their oriented frame within the original outer bounds.
     */
    private fun buildSegMask(
        source: Bitmap,
        regions: List<TextRegion>,
        textMask: Bitmap,
        w: Int,
        h: Int,
        extraAllowByRegion: Map<TextRegion, List<PixelBounds>> = emptyMap(),
    ): SegMaskResult {
        val activeRegions = regions.filterNot { it.preserveOriginal }
        if (activeRegions.isEmpty()) {
            return SegMaskResult(IntArray(w * h).apply { fill(Color.BLACK) }, emptyMap(), emptyMap(), emptyList())
        }
        val pad = cfg.bboxPad
        val radius = (cfg.maskDilate / 2f).roundToInt().coerceAtLeast(1)
        val protected = protectedRegionBounds(regions, w, h)
        val mask = IntArray(w * h).apply { fill(Color.BLACK) }
        for (region in activeRegions) {
            if (obliqueRegionBox(region) == null) {
                val rLeft = floor(region.x0 - pad + 0.5f).toInt().coerceIn(0, w)
                val rTop = floor(region.y0 - pad + 0.5f).toInt().coerceIn(0, h)
                val rRight = floor(region.x1 + pad + 0.5f).toInt().coerceIn(0, w)
                val rBottom = floor(region.y1 + pad + 0.5f).toInt().coerceIn(0, h)
                if (rLeft < rRight && rTop < rBottom) {
                    for (y in rTop until rBottom) {
                        val row = y * w
                        mask.fill(Color.WHITE, row + rLeft, row + rRight)
                    }
                }
            } else {
                val roi = removalBounds(region, pad.coerceAtLeast(0) + 1, w, h) ?: continue
                val roiW = roi.width
                val roiH = roi.bottom - roi.top
                val allowBmp = Bitmap.createBitmap(roiW, roiH, Bitmap.Config.ARGB_8888)
                val roiPixels = try {
                    Canvas(allowBmp).apply {
                        drawColor(Color.BLACK)
                        translate(-roi.left.toFloat(), -roi.top.toFloat())
                        drawRemovalArea(region, pad, Paint().apply { color = Color.WHITE; style = Paint.Style.FILL })
                    }
                    IntArray(roiW * roiH).also { allowBmp.getPixels(it, 0, roiW, 0, 0, roiW, roiH) }
                } finally {
                    allowBmp.recycle()
                }
                for (ry in 0 until roiH) {
                    val srcRow = ry * roiW
                    val dstRow = (roi.top + ry) * w + roi.left
                    for (rx in 0 until roiW) {
                        if ((roiPixels[srcRow + rx] and 0xFF) > 127) {
                            mask[dstRow + rx] = Color.WHITE
                        }
                    }
                }
            }
            for (extra in extraAllowByRegion[region].orEmpty()) {
                val eLeft = extra.left.coerceIn(0, w)
                val eTop = extra.top.coerceIn(0, h)
                val eRight = extra.right.coerceIn(0, w)
                val eBottom = extra.bottom.coerceIn(0, h)
                if (eLeft < eRight && eTop < eBottom) {
                    for (y in eTop until eBottom) {
                        val row = y * w
                        mask.fill(Color.WHITE, row + eLeft, row + eRight)
                    }
                }
            }
        }
        // Inspect overhangs before intersecting mask in-place so mask (allow) is reused with zero extra full-page array.
        val overhangs = InpaintMaskOverhang.findRegionOverhangs(
            regions = regions,
            protectedBounds = protected,
            allowMask = mask,
            pad = pad,
            dilationRadius = radius,
            pageWidth = w,
            pageHeight = h,
            readSegRoi = { x, y, rw, rh, dst -> textMask.getPixels(dst, 0, rw, x, y, rw, rh) },
            readSourceRoi = { x, y, rw, rh, dst -> source.getPixels(dst, 0, rw, x, y, rw, rh) },
        )
        // Bound scratch memory while amortizing Bitmap JNI calls over several rows.
        var seg: IntArray? = null
        for (y in 0 until h step BITMAP_CHUNK_ROWS) {
            val rows = minOf(BITMAP_CHUNK_ROWS, h - y)
            val offset = y * w
            val count = w * rows
            var hasAllow = false
            for (j in 0 until count) {
                if ((mask[offset + j] and 0xFF) > 127) {
                    hasAllow = true
                    break
                }
            }
            if (!hasAllow) continue
            val segBuf = seg ?: IntArray(w * minOf(BITMAP_CHUNK_ROWS, h)).also { seg = it }
            textMask.getPixels(segBuf, 0, w, 0, y, w, rows)
            for (j in 0 until count) {
                val i = offset + j
                mask[i] = if ((mask[i] and 0xFF) > 127 && (segBuf[j] and 0xFF) > 127) Color.WHITE else Color.BLACK
            }
        }
        for (overhang in overhangs.values) {
            for (idx in overhang.pixels) {
                mask[idx] = Color.WHITE
            }
        }
        dilate(mask, w, h, radius)
        // Padding and dilation may otherwise eat a nearby excluded caption or SFX.
        clearProtectedMask(mask, w, protected)
        val basePad = pad.coerceAtLeast(0) + radius
        val extendedBounds = HashMap<TextRegion, PixelBounds>()
        for (region in activeRegions) {
            val overhang = overhangs[region]
            val extras = extraAllowByRegion[region].orEmpty()
            if (overhang == null && extras.isEmpty()) continue
            var combined = removalBounds(region, basePad, w, h)
            if (overhang != null) {
                combined = unionBounds(combined, expandBounds(overhang.bounds, radius, w, h))
            }
            for (extra in extras) {
                combined = unionBounds(combined, expandBounds(extra, radius, w, h))
            }
            if (combined != null) {
                extendedBounds[region] = combined
            }
        }
        return SegMaskResult(mask, extendedBounds, overhangs, protected)
    }

    private fun expandBounds(bounds: PixelBounds, radius: Int, w: Int, h: Int): PixelBounds = PixelBounds(
        (bounds.left - radius).coerceIn(0, w),
        (bounds.top - radius).coerceIn(0, h),
        (bounds.right + radius).coerceIn(0, w),
        (bounds.bottom + radius).coerceIn(0, h),
    )

    private fun unionBounds(a: PixelBounds?, b: PixelBounds?): PixelBounds? = when {
        a == null -> b
        b == null -> a
        else -> PixelBounds(
            minOf(a.left, b.left),
            minOf(a.top, b.top),
            maxOf(a.right, b.right),
            maxOf(a.bottom, b.bottom),
        )
    }

    private fun Canvas.drawRemovalArea(region: TextRegion, pad: Int, paint: Paint) {
        val left = region.x0 - pad
        val top = region.y0 - pad
        val right = region.x1 + pad
        val bottom = region.y1 + pad
        val path = obliqueRegionBox(region)?.expand(pad.coerceAtLeast(0).toFloat())?.toPath()
        if (path == null) {
            drawRect(left, top, right, bottom, paint)
        } else {
            val saved = save()
            clipRect(left, top, right, bottom)
            drawPath(path, paint)
            restoreToCount(saved)
        }
    }

    /** 二值遮罩可分離膨脹（先橫後縱 max-filter），radius 像素。覆蓋筆畫抗鋸齒邊緣、給去字餘裕。 */
    private fun dilate(px: IntArray, w: Int, h: Int, radius: Int) {
        dilateBinaryMask(px, w, h, radius)
    }

    private class BgStat(val meanLum: Float, val std: Float, val color: Int)

    /** Covers every possible dilation tail, not only the original bbox + allow padding. */
    private fun removalBounds(region: TextRegion, pad: Int, w: Int, h: Int): PixelBounds? {
        val bounds = PixelBounds(
            (floor(region.x0).toInt() - pad).coerceIn(0, w),
            (floor(region.y0).toInt() - pad).coerceIn(0, h),
            (ceil(region.x1).toInt() + pad).coerceIn(0, w),
            (ceil(region.y1).toInt() + pad).coerceIn(0, h),
        )
        return bounds.takeIf { it.left < it.right && it.top < it.bottom }
    }

    /** Read before any flat fill consumes the mask; candidate ownership/fill bounds stay unchanged. */
    private fun activeMaskBounds(mask: IntArray, width: Int, within: PixelBounds): PixelBounds? {
        var left = within.right
        var top = within.bottom
        var right = within.left
        var bottom = within.top
        for (y in within.top until within.bottom) {
            val row = y * width
            for (x in within.left until within.right) {
                if ((mask[row + x] and 255) <= 127) continue
                left = minOf(left, x)
                top = minOf(top, y)
                right = maxOf(right, x + 1)
                bottom = maxOf(bottom, y + 1)
            }
        }
        return if (left < right && top < bottom) PixelBounds(left, top, right, bottom) else null
    }

    /** Bounded row scratch: no additional page-sized RGB or tight-text IntArrays. */
    private fun flatBackground(page: Bitmap, textMask: Bitmap, removal: PixelBounds): FlatBackground? {
        val collar = FlatBackgroundEvidence.COLLAR_PIXELS
        // A clipped page edge cannot provide evidence about the missing side of a text region.
        if (removal.left < collar || removal.top < collar ||
            removal.right > page.width - collar || removal.bottom > page.height - collar
        ) return null
        val bounds = PixelBounds(
            (removal.left - collar).coerceAtLeast(0),
            (removal.top - collar).coerceAtLeast(0),
            (removal.right + collar).coerceAtMost(page.width),
            (removal.bottom + collar).coerceAtMost(page.height),
        )
        val height = bounds.bottom - bounds.top
        val evidence = FlatBackgroundEvidence(bounds.width, height)
        val pixels = IntArray(bounds.width * minOf(BITMAP_CHUNK_ROWS, height))
        val text = IntArray(pixels.size)
        for (y in 0 until height step BITMAP_CHUNK_ROWS) {
            val rows = minOf(BITMAP_CHUNK_ROWS, height - y)
            page.getPixels(pixels, 0, bounds.width, bounds.left, bounds.top + y, bounds.width, rows)
            textMask.getPixels(text, 0, bounds.width, bounds.left, bounds.top + y, bounds.width, rows)
            for (dy in 0 until rows) {
                evidence.observeRow(y + dy, pixels, text, dy * bounds.width)
            }
        }
        return evidence.classify()
    }

    /**
     * Re-evaluates rectangular flat-background evidence against the dilated removal mask when
     * tight segmentation misses isolated stroke/AA pixels inside an otherwise uniform bubble.
     * Requires every pixel in the expanded bounds (masked or unmasked) to remain fully opaque.
     */
    private fun flatBackgroundFromMask(
        page: Bitmap,
        maskPx: IntArray,
        pageW: Int,
        removal: PixelBounds,
    ): FlatBackground? {
        val collar = FlatBackgroundEvidence.COLLAR_PIXELS
        if (removal.left < collar || removal.top < collar ||
            removal.right > page.width - collar || removal.bottom > page.height - collar
        ) return null
        val bounds = PixelBounds(
            (removal.left - collar).coerceAtLeast(0),
            (removal.top - collar).coerceAtLeast(0),
            (removal.right + collar).coerceAtMost(page.width),
            (removal.bottom + collar).coerceAtMost(page.height),
        )
        val boundsW = bounds.width
        val height = bounds.bottom - bounds.top
        val evidence = FlatBackgroundEvidence(boundsW, height)
        val chunkRows = minOf(BITMAP_CHUNK_ROWS, height)
        val pixels = IntArray(boundsW * chunkRows)
        val maskChunk = IntArray(pixels.size)
        for (y in 0 until height step BITMAP_CHUNK_ROWS) {
            val rows = minOf(BITMAP_CHUNK_ROWS, height - y)
            page.getPixels(pixels, 0, boundsW, bounds.left, bounds.top + y, boundsW, rows)
            val count = boundsW * rows
            for (i in 0 until count) {
                if ((pixels[i] ushr 24) != 255) return null
            }
            for (dy in 0 until rows) {
                System.arraycopy(
                    maskPx,
                    (bounds.top + y + dy) * pageW + bounds.left,
                    maskChunk,
                    dy * boundsW,
                    boundsW,
                )
                evidence.observeRow(y + dy, pixels, maskChunk, dy * boundsW)
            }
        }
        return evidence.classify()
    }

    /** Fill only claimed mask pixels; uncertain overlaps and protected mask holes remain untouched. */
    private fun flatFillAutomatic(result: Bitmap, mask: IntArray, bounds: PixelBounds, color: Int, blockers: List<PixelBounds>) {
        val height = bounds.bottom - bounds.top
        val resultW = result.width
        val boundsW = bounds.width
        var pixels: IntArray? = null
        for (y in bounds.top until bounds.bottom step BITMAP_CHUNK_ROWS) {
            val rows = minOf(BITMAP_CHUNK_ROWS, bounds.bottom - y)
            var hasActive = false
            for (dy in 0 until rows) {
                val pageRow = (y + dy) * resultW + bounds.left
                for (x in 0 until boundsW) {
                    if ((mask[pageRow + x] and 0xFF) > 127) {
                        hasActive = true
                        break
                    }
                }
                if (hasActive) break
            }
            if (!hasActive) continue
            val buf = pixels ?: IntArray(boundsW * minOf(BITMAP_CHUNK_ROWS, height)).also { pixels = it }
            result.getPixels(buf, 0, boundsW, bounds.left, y, boundsW, rows)
            var modified = false
            for (dy in 0 until rows) {
                val pageY = y + dy
                val pageRow = pageY * resultW
                val bufRow = dy * boundsW
                for (x in 0 until boundsW) {
                    val pageX = bounds.left + x
                    val i = pageRow + pageX
                    if ((mask[i] and 0xFF) > 127 && blockers.none { it.containsPixel(pageX, pageY) }) {
                        buf[bufRow + x] = color
                        mask[i] = Color.BLACK
                        modified = true
                    }
                }
            }
            if (modified) {
                result.setPixels(buf, 0, boundsW, bounds.left, y, boundsW, rows)
            }
        }
    }

    private fun extractRegionStrokeMask(
        region: TextRegion,
        textMask: Bitmap,
        overhang: RegionOverhang?,
        protected: List<PixelBounds>,
        roi: PixelBounds,
        w: Int,
        preloadedSegRoi: IntArray? = null,
        extraAllow: List<PixelBounds> = emptyList(),
    ): IntArray {
        val roiW = roi.width
        val roiH = roi.bottom - roi.top
        val segRoi = preloadedSegRoi ?: IntArray(roiW * roiH).also {
            textMask.getPixels(it, 0, roiW, roi.left, roi.top, roiW, roiH)
        }
        val regionStrokeMask = if (obliqueRegionBox(region) == null) {
            val pad = cfg.bboxPad
            val rLeft = floor(region.x0 - pad - roi.left + 0.5f).toInt().coerceIn(0, roiW)
            val rTop = floor(region.y0 - pad - roi.top + 0.5f).toInt().coerceIn(0, roiH)
            val rRight = floor(region.x1 + pad - roi.left + 0.5f).toInt().coerceIn(0, roiW)
            val rBottom = floor(region.y1 + pad - roi.top + 0.5f).toInt().coerceIn(0, roiH)
            IntArray(roiW * roiH).apply {
                fill(Color.BLACK)
                for (y in rTop until rBottom) {
                    val row = y * roiW
                    for (x in rLeft until rRight) {
                        val idx = row + x
                        if ((segRoi[idx] and 0xFF) > 127) {
                            this[idx] = Color.WHITE
                        }
                    }
                }
            }
        } else {
            val allowBmp = Bitmap.createBitmap(roiW, roiH, Bitmap.Config.ARGB_8888)
            val mask = try {
                Canvas(allowBmp).apply {
                    drawColor(Color.BLACK)
                    translate(-roi.left.toFloat(), -roi.top.toFloat())
                    drawRemovalArea(region, cfg.bboxPad, Paint().apply { color = Color.WHITE; style = Paint.Style.FILL })
                }
                IntArray(roiW * roiH).also { allowBmp.getPixels(it, 0, roiW, 0, 0, roiW, roiH) }
            } finally {
                allowBmp.recycle()
            }
            for (i in mask.indices) {
                mask[i] =
                    if ((mask[i] and 0xFF) > 127 && (segRoi[i] and 0xFF) > 127) {
                        Color.WHITE
                    } else {
                        Color.BLACK
                    }
            }
            mask
        }
        for (extra in extraAllow) {
            val startX = maxOf(extra.left, roi.left) - roi.left
            val endX = minOf(extra.right, roi.right) - roi.left
            if (startX >= endX) continue
            for (py in maxOf(extra.top, roi.top) until minOf(extra.bottom, roi.bottom)) {
                val row = (py - roi.top) * roiW
                for (lx in startX until endX) {
                    val idx = row + lx
                    if ((segRoi[idx] and 0xFF) > 127) {
                        regionStrokeMask[idx] = Color.WHITE
                    }
                }
            }
        }
        overhang?.pixels?.forEach { pageIdx ->
            val px = pageIdx % w
            val py = pageIdx / w
            if (px in roi.left until roi.right && py in roi.top until roi.bottom) {
                regionStrokeMask[(py - roi.top) * roiW + (px - roi.left)] = Color.WHITE
            }
        }
        for (area in protected) {
            val startX = maxOf(area.left, roi.left) - roi.left
            val endX = minOf(area.right, roi.right) - roi.left
            if (startX >= endX) continue
            for (py in maxOf(area.top, roi.top) until minOf(area.bottom, roi.bottom)) {
                val row = (py - roi.top) * roiW
                regionStrokeMask.fill(Color.BLACK, row + startX, row + endX)
            }
        }
        return regionStrokeMask
    }

    private fun buildNeighborBlockerMask(
        index: Int,
        entries: List<AutomaticFlatEntry>,
        textMask: Bitmap,
        overhangs: Map<TextRegion, RegionOverhang>,
        protected: List<PixelBounds>,
        roi: PixelBounds,
        radius: Int,
        pageW: Int,
        pageH: Int,
        color: Int,
        extraAllowByRegion: Map<TextRegion, List<PixelBounds>> = emptyMap(),
    ): IntArray? {
        val overlapping = entries.withIndex().filter { (otherIdx, other) ->
            otherIdx != index &&
                other.candidate.background?.color != color &&
                roi.left < other.candidate.bounds.right &&
                other.candidate.bounds.left < roi.right &&
                roi.top < other.candidate.bounds.bottom &&
                other.candidate.bounds.top < roi.bottom
        }
        if (overlapping.isEmpty()) return null
        val roiW = roi.width
        val roiH = roi.bottom - roi.top
        val combined = IntArray(roiW * roiH).apply { fill(Color.BLACK) }
        val paddedRoi = expandBounds(roi, radius, pageW, pageH)
        val paddedW = paddedRoi.width
        val paddedH = paddedRoi.bottom - paddedRoi.top
        for ((_, other) in overlapping) {
            val otherDilated = extractRegionStrokeMask(
                region = other.region,
                textMask = textMask,
                overhang = overhangs[other.region],
                protected = protected,
                roi = paddedRoi,
                w = pageW,
                extraAllow = extraAllowByRegion[other.region].orEmpty(),
            )
            dilate(otherDilated, paddedW, paddedH, radius)
            val dx = roi.left - paddedRoi.left
            val dy = roi.top - paddedRoi.top
            for (y in 0 until roiH) {
                val dstRow = y * roiW
                val srcRow = (y + dy) * paddedW + dx
                for (x in 0 until roiW) {
                    if ((otherDilated[srcRow + x] and 0xFF) > 127) {
                        combined[dstRow + x] = Color.WHITE
                    }
                }
            }
        }
        return combined
    }

    private fun contourMoatPlan(
        page: Bitmap,
        textMask: Bitmap,
        region: TextRegion,
        overhang: RegionOverhang?,
        protected: List<PixelBounds>,
        extraAllow: List<PixelBounds> = emptyList(),
        radius: Int,
        w: Int,
        h: Int,
    ): ContourMoatPlan? {
        val allowBounds = removalBounds(region, cfg.bboxPad.coerceAtLeast(0), w, h)
        var strokeBounds = unionBounds(allowBounds, overhang?.bounds)
        for (extra in extraAllow) {
            strokeBounds = unionBounds(strokeBounds, extra)
        }
        val resolvedStrokeBounds = strokeBounds ?: return null
        val margin = maxOf(radius, CONTOUR_MOAT_OUTER_RADIUS)
        val roi = expandBounds(resolvedStrokeBounds, margin, w, h)
        val roiW = roi.width
        val roiH = roi.bottom - roi.top
        if (roiW <= 0 || roiH <= 0) return null
        val allTextMask = IntArray(roiW * roiH).also {
            textMask.getPixels(it, 0, roiW, roi.left, roi.top, roiW, roiH)
        }
        val regionStrokeMask = extractRegionStrokeMask(
            region,
            textMask,
            overhang,
            protected,
            roi,
            w,
            allTextMask,
            extraAllow,
        )
        val coreLeft = floor(region.x0).toInt().coerceIn(0, w) - roi.left
        val coreTop = floor(region.y0).toInt().coerceIn(0, h) - roi.top
        val coreRight = ceil(region.x1).toInt().coerceIn(0, w) - roi.left
        val coreBottom = ceil(region.y1).toInt().coerceIn(0, h) - roi.top
        val geometry = contourMoatGeometrySupport(
            allTextMask = allTextMask,
            regionStrokeMask = regionStrokeMask,
            roiWidth = roiW,
            roiHeight = roiH,
            roiPageLeft = roi.left,
            roiPageTop = roi.top,
            pageWidth = w,
            pageHeight = h,
            coreLeft = coreLeft,
            coreTop = coreTop,
            coreRight = coreRight,
            coreBottom = coreBottom,
        ) ?: return null
        val pageArgb = IntArray(roiW * roiH).also {
            page.getPixels(it, 0, roiW, roi.left, roi.top, roiW, roiH)
        }
        val result = classifyContourMoatFlatBackground(
            pageArgb = pageArgb,
            allTextMask = allTextMask,
            regionStrokeMask = regionStrokeMask,
            roiWidth = roiW,
            roiHeight = roiH,
            roiPageLeft = roi.left,
            roiPageTop = roi.top,
            pageWidth = w,
            pageHeight = h,
            coreLeft = coreLeft,
            coreTop = coreTop,
            coreRight = coreRight,
            coreBottom = coreBottom,
            precheckedGeometry = geometry,
        ) ?: return null
        return ContourMoatPlan(result, roi, regionStrokeMask)
    }

    /** Tightly fill only the stroke halo while clearing the region's wider AOT mask outside neighbor blockers. */
    private fun flatFillContourMoat(
        result: Bitmap,
        page: Bitmap,
        textMask: Bitmap,
        maskPx: IntArray,
        index: Int,
        entries: List<AutomaticFlatEntry>,
        plan: ContourMoatPlan,
        radius: Int,
        protected: List<PixelBounds>,
        overhangs: Map<TextRegion, RegionOverhang>,
        extraAllowByRegion: Map<TextRegion, List<PixelBounds>> = emptyMap(),
    ): Boolean {
        val roi = plan.roi
        val roiW = roi.width
        val roiH = roi.bottom - roi.top
        if (roiW <= 0 || roiH <= 0) return false
        val pageW = result.width
        val pageH = result.height
        val color = plan.result.background.color
        val neighborDilatedMask = buildNeighborBlockerMask(
            index = index,
            entries = entries,
            textMask = textMask,
            overhangs = overhangs,
            protected = protected,
            roi = roi,
            radius = radius,
            pageW = pageW,
            pageH = pageH,
            color = color,
            extraAllowByRegion = extraAllowByRegion,
        )
        val fillProtectedBounds = entries.withIndex().mapNotNull { (otherIdx, other) ->
            if (otherIdx == index) return@mapNotNull null
            val otherBg = other.candidate.background
            when {
                otherBg == null -> removalBounds(other.region, 0, pageW, pageH)
                otherBg.color != color -> other.candidate.bounds
                else -> null
            }
        }
        val preserveBorder = plan.result.preserveDarkBorderAtOuterHalo
        val innerRadius = minOf(CONTOUR_MOAT_INNER_RADIUS, radius)
        val outerFillRadius = if (preserveBorder) {
            minOf(CONTOUR_MOAT_OUTER_FILL_RADIUS, radius)
        } else {
            minOf(CONTOUR_MOAT_OUTER_RADIUS, radius)
        }
        val fillInner = plan.regionStrokeMask.copyOf()
        dilate(fillInner, roiW, roiH, innerRadius)
        val fillOuter = fillInner.copyOf()
        if (outerFillRadius > innerRadius) {
            dilate(fillOuter, roiW, roiH, outerFillRadius - innerRadius)
        }
        val clearMask = fillOuter.copyOf()
        if (radius > outerFillRadius) {
            dilate(clearMask, roiW, roiH, radius - outerFillRadius)
        }

        val rowChunk = minOf(BITMAP_CHUNK_ROWS, roiH)
        val resBuf = IntArray(roiW * rowChunk)
        val origBuf = if (preserveBorder) IntArray(roiW * rowChunk) else null
        for (y in 0 until roiH step BITMAP_CHUNK_ROWS) {
            val rows = minOf(BITMAP_CHUNK_ROWS, roiH - y)
            val pageTop = roi.top + y
            result.getPixels(resBuf, 0, roiW, roi.left, pageTop, roiW, rows)
            if (origBuf != null) {
                page.getPixels(origBuf, 0, roiW, roi.left, pageTop, roiW, rows)
            }
            var modified = false
            for (dy in 0 until rows) {
                val localRow = (y + dy) * roiW
                val bufRow = dy * roiW
                val pageY = pageTop + dy
                val pageRow = pageY * pageW
                for (x in 0 until roiW) {
                    val localIdx = localRow + x
                    if ((clearMask[localIdx] and 0xFF) <= 127) continue
                    val pageX = roi.left + x
                    if (protected.any { it.containsPixel(pageX, pageY) }) continue
                    if (neighborDilatedMask != null && (neighborDilatedMask[localIdx] and 0xFF) > 127) continue
                    val inFillBoundsBlocked = fillProtectedBounds.any { it.containsPixel(pageX, pageY) }
                    if (inFillBoundsBlocked) continue
                    val inInner = (fillInner[localIdx] and 0xFF) > 127
                    val inOuter = !inInner && (fillOuter[localIdx] and 0xFF) > 127
                    val shouldFill = inInner || (
                        inOuter && (
                            origBuf == null ||
                                pixelLuminance(origBuf[bufRow + x]) >= CONTOUR_MOAT_BORDER_PRESERVE_LUM
                            )
                        )
                    if (shouldFill) {
                        resBuf[bufRow + x] = color
                        modified = true
                    }
                    maskPx[pageRow + pageX] = Color.BLACK
                }
            }
            if (modified) {
                result.setPixels(resBuf, 0, roiW, roi.left, pageTop, roiW, rows)
            }
        }
        for (y in 0 until roiH) {
            val localRow = y * roiW
            val pageRow = (roi.top + y) * pageW + roi.left
            for (x in 0 until roiW) {
                if ((fillOuter[localRow + x] and 0xFF) > 127 &&
                    (maskPx[pageRow + x] and 0xFF) > 127
                ) {
                    return true
                }
            }
        }
        return false
    }

    private fun pixelLuminance(argb: Int): Double {
        val r = (argb ushr 16) and 0xFF
        val g = (argb ushr 8) and 0xFF
        val b = argb and 0xFF
        return 0.299 * r + 0.587 * g + 0.114 * b
    }

    private fun hasMaskPixels(mask: IntArray, width: Int, bounds: PixelBounds): Boolean {
        for (y in bounds.top until bounds.bottom) for (x in bounds.left until bounds.right) {
            if ((mask[y * width + x] and 0xFF) > 127) return true
        }
        return false
    }

    private fun hasAnyMaskPixel(mask: IntArray): Boolean {
        for (i in mask.indices) {
            if ((mask[i] and 0xFF) > 127) return true
        }
        return false
    }

    /**
     * 區 bbox 內「非文字(背景)」像素的亮度均值+std+平均色。tightPx＝未膨脹 textMask（量得到筆畫間的白）。
     * boxfill 用 [BgStat.color] 平塗；std/meanLum 只給 sandbox 去背比較標框（對照用）。用行框多邊形局部遮罩避開軸對齊 bbox 角落雜訊。
     */
    private fun bgStats(source: Bitmap, textMask: Bitmap, region: TextRegion, w: Int, h: Int): BgStat {
        val x0 = region.x0.toInt().coerceIn(0, w - 1)
        val y0 = region.y0.toInt().coerceIn(0, h - 1)
        val x1 = region.x1.toInt().coerceIn(x0 + 1, w)
        val y1 = region.y1.toInt().coerceIn(y0 + 1, h)
        val bw = x1 - x0
        val bh = y1 - y0
        val qmBmp = Bitmap.createBitmap(bw, bh, Bitmap.Config.ARGB_8888)
        val qm = try {
            Canvas(qmBmp).apply {
                drawColor(Color.BLACK)
                val p = Paint().apply { color = Color.WHITE; style = Paint.Style.FILL }
                for (line in region.lines) {
                    val q = line.quad
                    if (q.size < 4) continue
                    val path = android.graphics.Path().apply {
                        moveTo(q[0].x - x0, q[0].y - y0)
                        for (i in 1..3) lineTo(q[i].x - x0, q[i].y - y0)
                        close()
                    }
                    drawPath(path, p)
                }
            }
            IntArray(bw * bh).also { qmBmp.getPixels(it, 0, bw, 0, 0, bw, bh) }
        } finally {
            qmBmp.recycle()
        }
        val srcRoi = IntArray(bw * bh).also { source.getPixels(it, 0, bw, x0, y0, bw, bh) }
        val segRoi = IntArray(bw * bh).also { textMask.getPixels(it, 0, bw, x0, y0, bw, bh) }
        var n = 0
        var sl = 0.0
        var sl2 = 0.0
        var sr = 0L
        var sg = 0L
        var sb = 0L
        for (i in 0 until bw * bh) {
            if ((qm[i] and 0xFF) <= 127) continue
            if ((segRoi[i] and 0xFF) > 127) continue // 文字像素
            val p = srcRoi[i]
            val r = (p shr 16) and 0xFF
            val g = (p shr 8) and 0xFF
            val b = p and 0xFF
            val lum = 0.299 * r + 0.587 * g + 0.114 * b
            sl += lum
            sl2 += lum * lum
            sr += r
            sg += g
            sb += b
            n++
        }
        if (n < 16) return BgStat(255f, 0f, Color.WHITE)
        val mean = sl / n
        val std = kotlin.math.sqrt((sl2 / n - mean * mean).coerceAtLeast(0.0))
        return BgStat(mean.toFloat(), std.toFloat(), Color.rgb((sr / n).toInt(), (sg / n).toInt(), (sb / n).toInt()))
    }

    private class BoxFill(
        val region: TextRegion,
        val bounds: PixelBounds,
        val frame: RotRect?,
        val color: Int,
        val overhang: RegionOverhang? = null,
        val extraAllow: List<PixelBounds> = emptyList(),
    ) {
        fun containsCore(x: Int, y: Int): Boolean {
            val px = x + 0.5f
            val py = y + 0.5f
            if (px < region.x0 || px >= region.x1 || py < region.y0 || py >= region.y1) return false
            val box = frame ?: return true
            val dx = px - box.cx
            val dy = py - box.cy
            return abs(dx * box.ux + dy * box.uy) <= box.w / 2f &&
                abs(dy * box.ux - dx * box.uy) <= box.h / 2f
        }

        fun mayOverlap(other: BoxFill): Boolean =
            bounds.left < other.bounds.right && bounds.right > other.bounds.left &&
                bounds.top < other.bounds.bottom && bounds.bottom > other.bounds.top
    }

    private fun flatFill(
        result: Bitmap,
        source: Bitmap,
        textMask: Bitmap,
        fill: BoxFill,
        neighbors: List<BoxFill>,
        protected: List<PixelBounds>,
    ) {
        val w = result.width
        val pad = cfg.bboxPad
        val radius = (cfg.maskDilate / 2f).roundToInt().coerceAtLeast(1)
        val region = fill.region
        val bounds = fill.bounds
        val width = bounds.width
        val height = bounds.bottom - bounds.top
        if (width <= 0 || height <= 0) return
        val allow = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        val mask = try {
            Canvas(allow).apply {
                drawColor(Color.BLACK)
                translate(-bounds.left.toFloat(), -bounds.top.toFloat())
                val paint = Paint().apply { this.color = Color.WHITE; style = Paint.Style.FILL }
                drawRemovalArea(region, pad, paint)
                for (extra in fill.extraAllow) {
                    drawRect(
                        extra.left.toFloat(),
                        extra.top.toFloat(),
                        extra.right.toFloat(),
                        extra.bottom.toFloat(),
                        paint,
                    )
                }
            }
            IntArray(width * height).also { allow.getPixels(it, 0, width, 0, 0, width, height) }
        } finally {
            allow.recycle()
        }
        val tightRoi = IntArray(width * height).also {
            textMask.getPixels(it, 0, width, bounds.left, bounds.top, width, height)
        }
        for (y in 0 until height) {
            val localRow = y * width
            val pageY = bounds.top + y
            for (x in 0 until width) {
                val i = localRow + x
                if ((mask[i] and 0xFF) <= 127) continue
                val pageX = bounds.left + x
                if ((tightRoi[i] and 0xFF) <= 127 || isOtherCore(fill, neighbors, pageX, pageY)) {
                    mask[i] = Color.BLACK
                }
            }
        }
        fill.overhang?.pixels?.forEach { pageIdx ->
            val pageX = pageIdx % w
            val pageY = pageIdx / w
            if (pageX in bounds.left until bounds.right &&
                pageY in bounds.top until bounds.bottom &&
                !isOtherCore(fill, neighbors, pageX, pageY)
            ) {
                mask[(pageY - bounds.top) * width + (pageX - bounds.left)] = Color.WHITE
            }
        }
        dilate(mask, width, height, radius)
        for (area in protected) {
            val start = maxOf(area.left, bounds.left) - bounds.left
            val end = minOf(area.right, bounds.right) - bounds.left
            if (start >= end) continue
            for (y in maxOf(area.top, bounds.top) until minOf(area.bottom, bounds.bottom)) {
                val row = (y - bounds.top) * width
                mask.fill(Color.BLACK, row + start, row + end)
            }
        }
        val origRoi = if (neighbors.isNotEmpty()) {
            IntArray(width * height).also {
                source.getPixels(it, 0, width, bounds.left, bounds.top, width, height)
            }
        } else {
            null
        }
        val pixels = IntArray(width * height)
        result.getPixels(pixels, 0, width, bounds.left, bounds.top, width, height)
        for (y in bounds.top until bounds.bottom) {
            val localRow = (y - bounds.top) * width - bounds.left
            for (x in bounds.left until bounds.right) {
                val localIdx = localRow + x
                if ((mask[localIdx] and 0xFF) <= 127 || isOtherCore(fill, neighbors, x, y)) continue
                // Dilation can cross a real palette boundary even when the source ink is well separated.
                if (origRoi != null &&
                    (tightRoi[localIdx] and 0xFF) <= 127 &&
                    neighbors.any { it.color == origRoi[localIdx] }
                ) {
                    continue
                }
                pixels[localIdx] = fill.color
            }
        }
        result.setPixels(pixels, 0, width, bounds.left, bounds.top, width, height)
    }

    // A different region's core supplies neither seeds nor fill pixels to the padded mask.
    private fun isOtherCore(fill: BoxFill, neighbors: List<BoxFill>, x: Int, y: Int): Boolean =
        neighbors.any { it.containsCore(x, y) } && !fill.containsCore(x, y)

    /**
     * Aidoku V2 Stage S7 (`PipelineInpaint.swift`): aspect-preserving whole-page fit into `side x side`
     * (`cfg.tileSize`, default `1024`), separable integer-area RGB downscale + any-hit mask downscale,
     * edge-replicated canvas with zeroed holes, single `inpaintAot` forward, and bilinear scatter onto
     * masked pixels of [result] only (zero intermediate full-page Bitmaps; preserves `result.density`
     * and every unmasked original ARGB pixel verbatim).
     */
    private fun inpaintWholeAotAspectPreserving(
        result: Bitmap,
        source: Bitmap,
        maskPx: IntArray,
        w: Int,
        h: Int,
        checkActive: () -> Unit = {},
    ) = inpaintWholeAotAspectPreserving(
        result = result,
        source = source,
        isMasked = { idx -> (maskPx[idx] and 0xFF) > 127 },
        w = w,
        h = h,
        checkActive = checkActive,
    )

    private fun inpaintWholeAotAspectPreserving(
        result: Bitmap,
        source: Bitmap,
        isMasked: (Int) -> Boolean,
        w: Int,
        h: Int,
        checkActive: () -> Unit = {},
    ) {
        val side = cfg.tileSize
        require(side > 0 && w > 0 && h > 0) { "Invalid AOT dimensions side=$side page=${w}x$h" }
        val scale = kotlin.math.min(1.0, side.toDouble() / kotlin.math.max(w, h).toDouble())
        val pw = kotlin.math.min(side, kotlin.math.max(1, ceil(w.toDouble() * scale).toInt()))
        val ph = kotlin.math.min(side, kotlin.math.max(1, ceil(h.toDouble() * scale).toInt()))

        val downR = IntArray(pw * ph)
        val downG = IntArray(pw * ph)
        val downB = IntArray(pw * ph)
        val downHit = BooleanArray(pw * ph)

        val xStarts = IntArray(pw) { x -> ((x.toLong() * w) / pw).toInt() }
        val xEnds = IntArray(pw) { x ->
            kotlin.math.min(w, (((x + 1L) * w + pw - 1) / pw).toInt()).coerceAtLeast(xStarts[x] + 1)
        }

        val colSumR = IntArray(w)
        val colSumG = IntArray(w)
        val colSumB = IntArray(w)
        val colHit = BooleanArray(w)
        val maxSpanY = (h + ph - 1) / ph + 2
        val chunkCap = kotlin.math.max(BITMAP_CHUNK_ROWS, maxSpanY)
        val srcChunk = IntArray(w * kotlin.math.min(h, chunkCap))
        var cachedY0 = -1
        var cachedRows = 0

        for (py in 0 until ph) {
            if ((py and 31) == 0) checkActive()
            val ya = ((py.toLong() * h) / ph).toInt()
            val yb = kotlin.math.min(h, (((py + 1L) * h + ph - 1) / ph).toInt()).coerceAtLeast(ya + 1)
            if (cachedY0 < 0 || ya < cachedY0 || yb > cachedY0 + cachedRows) {
                cachedY0 = ya
                cachedRows = kotlin.math.min(h - ya, kotlin.math.max(yb - ya, kotlin.math.min(BITMAP_CHUNK_ROWS, h - ya)))
                source.getPixels(srcChunk, 0, w, 0, cachedY0, w, cachedRows)
            }
            colSumR.fill(0)
            colSumG.fill(0)
            colSumB.fill(0)
            colHit.fill(false)
            for (yy in ya until yb) {
                val chunkOff = (yy - cachedY0) * w
                val pageOff = yy * w
                for (xx in 0 until w) {
                    val argb = srcChunk[chunkOff + xx]
                    colSumR[xx] += (argb ushr 16) and 0xFF
                    colSumG[xx] += (argb ushr 8) and 0xFF
                    colSumB[xx] += argb and 0xFF
                    if (isMasked(pageOff + xx)) colHit[xx] = true
                }
            }
            val spanY = yb - ya
            val outRow = py * pw
            for (px in 0 until pw) {
                val xa = xStarts[px]
                val xb = xEnds[px]
                var sr = 0
                var sg = 0
                var sb = 0
                var hit = false
                for (xx in xa until xb) {
                    sr += colSumR[xx]
                    sg += colSumG[xx]
                    sb += colSumB[xx]
                    if (colHit[xx]) hit = true
                }
                val n = spanY * (xb - xa)
                val half = n / 2
                val idx = outRow + px
                downR[idx] = (sr + half) / n
                downG[idx] = (sg + half) / n
                downB[idx] = (sb + half) / n
                downHit[idx] = hit
            }
        }

        val area = side * side
        val area2 = 2 * area
        val imageChw = FloatArray(3 * area)
        val maskTensor = FloatArray(area)
        val inv1275 = 1f / 127.5f
        for (y in 0 until side) {
            val cy = kotlin.math.min(y, ph - 1)
            val downRow = cy * pw
            val tRow = y * side
            for (x in 0 until side) {
                val cx = kotlin.math.min(x, pw - 1)
                val p = downRow + cx
                val t = tRow + x
                val hit = x < pw && y < ph && downHit[p]
                if (hit) {
                    maskTensor[t] = 1f
                    imageChw[t] = 0f
                    imageChw[area + t] = 0f
                    imageChw[area2 + t] = 0f
                } else {
                    maskTensor[t] = 0f
                    imageChw[t] = downR[p] * inv1275 - 1f
                    imageChw[area + t] = downG[p] * inv1275 - 1f
                    imageChw[area2 + t] = downB[p] * inv1275 - 1f
                }
            }
        }
        val inputs = AotInputs(imageChw = imageChw, mask = maskTensor)
        stabilizeUniformAotInputs(inputs, side)

        checkActive()
        val out = FloatArray(3 * area)
        val rc = handleLock.readLock().withLock {
            NcnnBackend.inpaintAot(
                ncnnHandle,
                inputs.imageChw,
                inputs.mask,
                side,
                out,
                serialize = AOT_NCNN_THREADS > 1,
            )
        }
        check(rc == 0) { "NCNN AOT 推論失敗 rc=$rc" }

        // Validate finite values across the active pw x ph prediction window.
        for (py in 0 until ph) {
            val rowOff = py * side
            for (px in 0 until pw) {
                val idx = rowOff + px
                check(out[idx].isFinite() && out[area + idx].isFinite() && out[area2 + idx].isFinite()) {
                    "AOT inpainter produced non-finite pixel output at ($px, $py)"
                }
            }
        }

        // Precompute horizontal bilinear taps in [0, pw - 1].
        val x0s = IntArray(w)
        val x1s = IntArray(w)
        val dxs = FloatArray(w)
        val maxPredX = (pw - 1).toFloat()
        val maxPredY = (ph - 1).toFloat()
        for (x in 0 until w) {
            val sx = ((x.toFloat() + 0.5f) * pw.toFloat() / w.toFloat() - 0.5f).coerceIn(0f, maxPredX)
            val x0 = floor(sx).toInt()
            x0s[x] = x0
            x1s[x] = kotlin.math.min(pw - 1, x0 + 1)
            dxs[x] = sx - x0.toFloat()
        }

        val resChunk = IntArray(w * kotlin.math.min(BITMAP_CHUNK_ROWS, h))
        for (yBase in 0 until h step BITMAP_CHUNK_ROWS) {
            checkActive()
            val rows = kotlin.math.min(BITMAP_CHUNK_ROWS, h - yBase)
            val baseOffset = yBase * w
            val totalPixels = rows * w
            var anyMasked = false
            for (i in 0 until totalPixels) {
                if (isMasked(baseOffset + i)) {
                    anyMasked = true
                    break
                }
            }
            if (!anyMasked) continue
            result.getPixels(resChunk, 0, w, 0, yBase, w, rows)
            for (dy in 0 until rows) {
                val y = yBase + dy
                val pageRow = y * w
                val chunkRow = dy * w
                val sy = ((y.toFloat() + 0.5f) * ph.toFloat() / h.toFloat() - 0.5f).coerceIn(0f, maxPredY)
                val y0 = floor(sy).toInt()
                val y1 = kotlin.math.min(ph - 1, y0 + 1)
                val fy = sy - y0.toFloat()
                val ify = 1f - fy
                val r0Off = y0 * side
                val r1Off = y1 * side
                for (x in 0 until w) {
                    if (!isMasked(pageRow + x)) continue
                    val x0 = x0s[x]
                    val x1 = x1s[x]
                    val fx = dxs[x]
                    val ifx = 1f - fx

                    fun sampleChannel(planeBase: Int): Int {
                        val top = out[planeBase + r0Off + x0] * ifx + out[planeBase + r0Off + x1] * fx
                        val bot = out[planeBase + r1Off + x0] * ifx + out[planeBase + r1Off + x1] * fx
                        val v = (top * ify + bot * fy + 1f) * 127.5f
                        return v.roundToInt().coerceIn(0, 255)
                    }

                    val r = sampleChannel(0)
                    val g = sampleChannel(area)
                    val b = sampleChannel(area2)
                    resChunk[chunkRow + x] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
                }
            }
            result.setPixels(resChunk, 0, w, 0, yBase, w, rows)
        }
    }
    private fun runWholeAot(page: Bitmap, maskBmp: Bitmap, w: Int, h: Int): Bitmap {
        val t = cfg.tileSize
        val imgScaled = Bitmap.createScaledBitmap(page, t, t, true)
        var maskScaled: Bitmap? = null
        return try {
            maskScaled = Bitmap.createScaledBitmap(maskBmp, t, t, false)
            val inputs = aotInputs(imgScaled, maskScaled, t)
            stabilizeUniformAotInputs(inputs, t)
            val out = FloatArray(3 * t * t)
            val rc = handleLock.readLock().withLock {
                NcnnBackend.inpaintAot(
                    ncnnHandle,
                    inputs.imageChw,
                    inputs.mask,
                    t,
                    out,
                    serialize = AOT_NCNN_THREADS > 1,
                )
            }
            check(rc == 0) { "NCNN AOT 推論失敗 rc=$rc" }
            val resScaled = aotArrToBitmap(out, t)
            var transferred = false
            try {
                Bitmap.createScaledBitmap(resScaled, w, h, true).also { transferred = it === resScaled }
            } finally {
                if (!transferred) resScaled.recycle()
            }
        } finally {
            if (imgScaled !== page) imgScaled.recycle()
            maskScaled?.takeIf { it !== maskBmp }?.recycle()
        }
    }

    /** AOT NCHW image and binary mask share one mask readback; borrowed Bitmaps stay unchanged. */
    private fun aotInputs(imgBmp: Bitmap, maskBmp: Bitmap, n: Int): AotInputs = prepareAotInputs(
        side = n,
        readImagePixels = { pixels -> imgBmp.getPixels(pixels, 0, n, 0, 0, n, n) },
        readMaskPixels = { pixels -> maskBmp.getPixels(pixels, 0, n, 0, 0, n, n) },
    )

    /**
     * Avoids zero-variance FP16 normalization NaNs when every scaled pixel has identical mask and
     * RGB channels (e.g. a 100%-white-masked page) by supplying a deterministic multi-channel pattern.
     */
    private fun stabilizeUniformAotInputs(inputs: AotInputs, side: Int) {
        val area = side * side
        if (area <= 1) return
        val area2 = 2 * area
        val m0 = inputs.mask[0]
        val r0 = inputs.imageChw[0]
        val g0 = inputs.imageChw[area]
        val b0 = inputs.imageChw[area2]
        for (i in 1 until area) {
            if (inputs.mask[i] != m0 ||
                inputs.imageChw[i] != r0 ||
                inputs.imageChw[area + i] != g0 ||
                inputs.imageChw[area2 + i] != b0
            ) {
                return
            }
        }
        val holeStart = side / 4
        val holeEnd = side - holeStart
        val inv = 1f / 127.5f
        for (y in 0 until side) {
            val row = y * side
            val inHoleY = y in holeStart until holeEnd
            val gByte = (y * 4) and 0xFF
            for (x in 0 until side) {
                val idx = row + x
                if (inHoleY && x in holeStart until holeEnd) {
                    inputs.mask[idx] = 1f
                    inputs.imageChw[idx] = 0f
                    inputs.imageChw[area + idx] = 0f
                    inputs.imageChw[area2 + idx] = 0f
                } else {
                    val rByte = (x * 4) and 0xFF
                    val bByte = ((x + y) * 2) and 0xFF
                    inputs.mask[idx] = 0f
                    inputs.imageChw[idx] = rByte * inv - 1f
                    inputs.imageChw[area + idx] = gByte * inv - 1f
                    inputs.imageChw[area2 + idx] = bByte * inv - 1f
                }
            }
        }
    }

    /** AOT 輸出陣列 [3*n*n]∈[-1,1] → Bitmap（(x+1)*127.5）。 */
    private fun aotArrToBitmap(arr: FloatArray, n: Int): Bitmap {
        val area = n * n
        val area2 = 2 * area
        val px = IntArray(area)
        for (i in 0 until area) {
            val rf = arr[i]
            val gf = arr[area + i]
            val bf = arr[area2 + i]
            check(rf.isFinite() && gf.isFinite() && bf.isFinite()) { "AOT inpainter produced non-finite pixel output" }
            val r = ((rf + 1f) * 127.5f).toInt().coerceIn(0, 255)
            val g = ((gf + 1f) * 127.5f).toInt().coerceIn(0, 255)
            val b = ((bf + 1f) * 127.5f).toInt().coerceIn(0, 255)
            px[i] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
        }
        return Bitmap.createBitmap(px, n, n, Bitmap.Config.ARGB_8888)
    }

    /** 把 AOT 輸出貼回 result，只換遮罩內像素（序列呼叫、寫入安全）。 */
    private fun compositePixels(result: Bitmap, maskPx: IntArray, reconstructed: Bitmap) {
        val w = result.width
        val h = result.height
        var cur: IntArray? = null
        var replacement: IntArray? = null
        for (y in 0 until h step BITMAP_CHUNK_ROWS) {
            val rows = minOf(BITMAP_CHUNK_ROWS, h - y)
            val offset = y * w
            val count = w * rows
            var hasMask = false
            for (i in 0 until count) {
                if ((maskPx[offset + i] and 0xFF) > 127) {
                    hasMask = true
                    break
                }
            }
            if (!hasMask) continue
            val chunkSize = w * minOf(BITMAP_CHUNK_ROWS, h)
            val curBuf = cur ?: IntArray(chunkSize).also { cur = it }
            val repBuf = replacement ?: IntArray(chunkSize).also { replacement = it }
            result.getPixels(curBuf, 0, w, 0, y, w, rows)
            reconstructed.getPixels(repBuf, 0, w, 0, y, w, rows)
            for (i in 0 until count) {
                if ((maskPx[offset + i] and 0xFF) > 127) curBuf[i] = repBuf[i]
            }
            result.setPixels(curBuf, 0, w, 0, y, w, rows)
        }
    }

    override fun close() {
        handleLock.writeLock().withLock {
            val h = ncnnHandle
            ncnnHandle = 0L
            val mh = maskNetHandle
            maskNetHandle = 0L
            if (h != 0L) NcnnBackend.releaseNet(h)
            if (mh != 0L) NcnnBackend.releaseNet(mh)
        }
    }

    companion object {
        private const val AOT_NCNN_THREADS = 1
        private val MASK_UNET_FLAVOR = NcnnFlavor(numThreads = 1, serialize = false, lowPriority = false)
        private const val BITMAP_CHUNK_ROWS = 64
        private const val CONTOUR_MOAT_OUTER_FILL_RADIUS = 4

        fun withoutSiblingMaskNet(modelPath: String?, cfg: InpainterConfig): Inpainter =
            Inpainter(modelPath, cfg, maskModelPath = null, loadSiblingMaskNet = false)
    }
}
