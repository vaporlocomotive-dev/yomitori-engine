package li.joye.yakuyomi.engine

import android.graphics.Bitmap
import android.graphics.Color
import li.joye.yakuyomi.engine.AidokuResources.toDoubleArray
import li.joye.yakuyomi.engine.AidokuResources.toIntArray
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.round

/**
 * Port of Aidoku V2 Stage S6 (`PipelineLineEnds.swift` + `PipelineMaskNet.swift` + `PipelineRemovalMask.swift`).
 *
 * - Refines each line's along-axis ends using `PipelineWeights.bin` (`lineEnds`) + `PipelineLineEnds.json`.
 * - Runs the 6-channel per-block glyph segmentation U-Net (`mask_unet_s6.ncnn.{param,bin}`) on ROI crops
 *   read directly from [AnalysisRgb.bitmap] (zero full-page RGBA allocation).
 * - Applies `threshold = 0.31f` inside the block `gate` and `spare` protection for kept lines inside
 *   oversized erased lines.
 * - Produces the tight (undilated) glyph stroke mask [Bitmap] (`Color.WHITE` on glyph pixels, `Color.BLACK`
 *   elsewhere) so [Inpainter] can run crisp `flatBackground`/`contourMoat` classification on original ARGB
 *   before dilating once by `radius = (cfg.maskDilate / 2f).roundToInt()` (`6 px` at default `12f`).
 */
internal object AidokuRemovalMask {
    private const val ROI_SCALE = 0.30
    private const val ROI_MINIMUM = 8
    const val LINE_END_EXTENSION = 0.50
    const val LINE_END_MARGIN = 0.35
    const val DEFAULT_THRESHOLD = 0.31f
    private const val CONTEXT_DILATION_FOR_PAD = 6
    private const val GATE_SCALE = 0.25
    const val MAXIMUM_THICKNESS = 400.0
    private const val OVERSIZED_LINE = 4.0
    private const val MAXIMUM_BLOCK_PIXELS = 3_000_000
    private const val MAXIMUM_COORDINATE = 1_000_000.0
    private val UNIT_LUT = FloatArray(256) { it.toFloat() / 255f }

    const val MASK_UNET_TARGET_THICKNESS = 64.0
    const val MASK_UNET_ALIGN = 8
    const val MASK_UNET_CHANNELS = 6

    internal class ClassifierTree(
        val f: IntArray,
        val t: DoubleArray,
        val l: IntArray,
        val r: IntArray,
        val v: DoubleArray,
    )

    internal class LineEndClassifier(
        val features: Int,
        val threshold: Double,
        val trees: List<ClassifierTree>,
    ) {
        fun fires(x: DoubleArray): Boolean {
            if (x.size != features) return false
            var total = 0.0
            for (tree in trees) {
                var node = 0
                while (node >= 0) {
                    val xf = x[tree.f[node]].toFloat().toDouble()
                    node = if (xf <= tree.t[node]) tree.l[node] else tree.r[node]
                }
                total += tree.v[-node - 1]
            }
            return total >= threshold
        }
    }

    internal val sharedLineEndsForest: AidokuStyleForest?
        get() = AidokuWeightFile.tables.lineEnds

    internal val sharedLineEndClassifier: LineEndClassifier? by lazy {
        val json = AidokuResources.readJsonObject("PipelineLineEnds") ?: return@lazy null
        val featCount = json.getInt("features")
        if (featCount != 45) return@lazy null
        val arr = json.getJSONArray("trees")
        val trees = List(arr.length()) { idx ->
            val obj = arr.getJSONObject(idx)
            ClassifierTree(
                f = obj.getJSONArray("f").toIntArray(),
                t = obj.getJSONArray("t").toDoubleArray(),
                l = obj.getJSONArray("l").toIntArray(),
                r = obj.getJSONArray("r").toIntArray(),
                v = obj.getJSONArray("v").toDoubleArray(),
            )
        }
        LineEndClassifier(
            features = featCount,
            threshold = json.getDouble("threshold"),
            trees = trees,
        )
    }

    data class Frame(val x: Int, val y: Int, val width: Int, val height: Int) {
        val pixels: Int get() = width * height
    }

    internal class Geometry(
        val polygons: List<List<Pt>>,
        val thickness: Double,
        val roiRadius: Int,
        val frame: Frame,
        val lineEnds: List<List<Pt>>,
        val seedPolygons: List<List<Pt>> = polygons,
    )

    internal class Regions(
        val poly: ByteArray,
        val roi: ByteArray,
        val gate: ByteArray,
    )

    private class BlockMask(
        val frame: Frame,
        val mask: ByteArray,
    )

    fun maskNetFactor(thickness: Double): Int =
        max(1, ceil(thickness / MASK_UNET_TARGET_THICKNESS).toInt())

    /**
     * Builds the page-sized tight glyph stroke mask [Bitmap] (`Color.WHITE` = glyph pixel, `Color.BLACK` = background)
     * and also returns the refined per-block line bounds so [TextRegion] bounding boxes cover any extended line ends.
     */
    data class MaskPair(
        val tightBitmap: Bitmap,
        val dilatedBytes: ByteArray,
        val refinedErased: List<AidokuBlock>,
    )

    /**
     * Builds both the tight (undilated) glyph [Bitmap] for persistence/diagnostics and the single-pass
     * dilated byte mask for direct Aidoku AOT inpainting using a single full-page [ByteArray]:
     * - Runs MaskUNet once per block with `outputDilation = 0` and `pruneOutsideSeed = false`,
     * - Computes [spare] exclusion boxes once and encodes `tightBitmap` while zeroing those boxes,
     * - Dilates the same buffer in-place by [outputDilation] and clears the [spare] boxes on it.
     */
    fun buildTightAndDilatedMasks(
        input: AnalysisRgb,
        erasedBlocks: List<AidokuBlock>,
        keptBlocks: List<AidokuBlock>,
        layout: List<AidokuLayoutRegion>,
        predictMaskNet: ((chw: FloatArray, width: Int, height: Int) -> FloatArray?)?,
        outputDilation: Int,
        threshold: Float = DEFAULT_THRESHOLD,
        checkActive: () -> Unit = {},
    ): MaskPair {
        val bitmap = input.bitmap
        val pageW = bitmap.width
        val pageH = bitmap.height
        require(pageW > 0 && pageH > 0 && pageW.toLong() * pageH.toLong() <= AidokuImagePixelCap.MAX_PIXELS) {
            "Mask dimensions exceed pixel budget: ${pageW}x$pageH"
        }
        val workBytes = ByteArray(pageW * pageH)
        val refinedErased = buildMaskBytes(
            bitmap = bitmap,
            erasedBlocks = erasedBlocks,
            keptBlocks = keptBlocks,
            layout = layout,
            outMask = workBytes,
            predictMaskNet = predictMaskNet,
            outputDilation = 0,
            threshold = threshold,
            pruneOutsideSeed = false,
            applySpare = false,
            framePaddingDilation = outputDilation,
            checkActive = checkActive,
        )
        val spareBoxes = computeSpareBoxes(pageW, pageH, kept = keptBlocks, erased = refinedErased)
        val outBmp = encodeMaskBitmap(workBytes, pageW, pageH, checkActive, spareBoxes = spareBoxes)
        try {
            if (outputDilation > 0) {
                dilateByteMask(workBytes, pageW, pageH, outputDilation)
            }
            clearSpareBoxes(workBytes, pageW, spareBoxes)
        } catch (err: Throwable) {
            outBmp.recycle()
            throw err
        }
        return MaskPair(tightBitmap = outBmp, dilatedBytes = workBytes, refinedErased = refinedErased)
    }

    private fun encodeMaskBitmap(
        maskBytes: ByteArray,
        pageW: Int,
        pageH: Int,
        checkActive: () -> Unit = {},
        spareBoxes: List<IntArray> = emptyList(),
    ): Bitmap {
        val outBmp = Bitmap.createBitmap(pageW, pageH, Bitmap.Config.ARGB_8888)
        var transferred = false
        try {
            val chunkRows = 64
            val rowPixels = IntArray(pageW * min(chunkRows, pageH))
            for (y0 in 0 until pageH step chunkRows) {
                checkActive()
                val rows = min(chunkRows, pageH - y0)
                val y1 = y0 + rows
                val base = y0 * pageW
                val count = rows * pageW
                for (i in 0 until count) {
                    rowPixels[i] = if (maskBytes[base + i].toInt() != 0) Color.WHITE else Color.BLACK
                }
                if (spareBoxes.isNotEmpty()) {
                    for (box in spareBoxes) {
                        val by0 = max(y0, box[1])
                        val by1 = min(y1, box[3])
                        if (by0 >= by1) continue
                        val bx0 = box[0]
                        val bx1 = box[2]
                        for (y in by0 until by1) {
                            val localRow = (y - y0) * pageW
                            for (x in bx0 until bx1) {
                                rowPixels[localRow + x] = Color.BLACK
                            }
                        }
                    }
                }
                outBmp.setPixels(rowPixels, 0, pageW, 0, y0, pageW, rows)
            }
            transferred = true
            return outBmp
        } finally {
            if (!transferred) outBmp.recycle()
        }
    }

    fun buildMaskBitmap(
        input: AnalysisRgb,
        erasedBlocks: List<AidokuBlock>,
        keptBlocks: List<AidokuBlock>,
        layout: List<AidokuLayoutRegion>,
        predictMaskNet: ((chw: FloatArray, width: Int, height: Int) -> FloatArray?)?,
        outputDilation: Int = 0,
        threshold: Float = DEFAULT_THRESHOLD,
        pruneOutsideSeed: Boolean = true,
        checkActive: () -> Unit = {},
    ): Pair<Bitmap, List<AidokuBlock>> {
        val bitmap = input.bitmap
        val pageW = bitmap.width
        val pageH = bitmap.height
        require(pageW > 0 && pageH > 0 && pageW.toLong() * pageH.toLong() <= AidokuImagePixelCap.MAX_PIXELS) {
            "Mask dimensions exceed pixel budget: ${pageW}x$pageH"
        }
        val maskBytes = ByteArray(pageW * pageH)
        val refinedErased = buildMaskBytes(
            bitmap = bitmap,
            erasedBlocks = erasedBlocks,
            keptBlocks = keptBlocks,
            layout = layout,
            outMask = maskBytes,
            predictMaskNet = predictMaskNet,
            outputDilation = outputDilation,
            threshold = threshold,
            pruneOutsideSeed = pruneOutsideSeed,
            checkActive = checkActive,
        )
        val outBmp = encodeMaskBitmap(maskBytes, pageW, pageH, checkActive)
        return outBmp to refinedErased
    }

    internal fun buildMaskBytes(
        bitmap: Bitmap,
        erasedBlocks: List<AidokuBlock>,
        keptBlocks: List<AidokuBlock>,
        layout: List<AidokuLayoutRegion>,
        outMask: ByteArray,
        predictMaskNet: ((chw: FloatArray, width: Int, height: Int) -> FloatArray?)?,
        outputDilation: Int = 0,
        threshold: Float = DEFAULT_THRESHOLD,
        pruneOutsideSeed: Boolean = true,
        applySpare: Boolean = true,
        framePaddingDilation: Int = outputDilation,
        checkActive: () -> Unit = {},
    ): List<AidokuBlock> {
        val width = bitmap.width
        val height = bitmap.height
        if (width <= 0 || height <= 0 || outMask.size < width * height) return erasedBlocks
        val targets = erasedBlocks.filter { it.role != AidokuRole.BACKGROUND }
        if (targets.isEmpty()) return erasedBlocks

        val forest = sharedLineEndsForest
        val classifier = sharedLineEndClassifier
        val extendedSeedsByTarget = ArrayList<List<List<Pt>>>(targets.size)
        val refinedTargets = if (forest != null) {
            val regions = layout.filter {
                it.score >= 0.5f && (it.kind == AidokuLayoutKind.TEXT || it.kind == AidokuLayoutKind.BALLOON)
            }
            targets.map { block ->
                checkActive()
                val extendedSeeds = ArrayList<List<Pt>>()
                val newLines = block.lines.map { line ->
                    val refined = refineLineEnds(line, bitmap, width, height, regions, forest, classifier)
                    if (refined.bounds != line.bounds) {
                        extendedSeeds.add(refined.bounds.corners())
                    }
                    // Keep original detector polygon for channel 4, update bounds only (matching PipelineRemovalMask.swift L89).
                    line.copy(bounds = refined.bounds)
                }
                val newReadingLines = block.readingLines.map { line ->
                    val refined = refineLineEnds(line, bitmap, width, height, regions, forest, classifier)
                    if (refined.bounds != line.bounds) {
                        extendedSeeds.add(refined.bounds.corners())
                    }
                    line.copy(bounds = refined.bounds)
                }
                extendedSeedsByTarget.add(extendedSeeds)
                val newBounds = if (newLines.isEmpty()) {
                    block.bounds
                } else {
                    newLines.map { it.bounds }.reduce { acc, r -> acc.union(r) }
                }
                block.copy(lines = newLines, readingLines = newReadingLines, bounds = newBounds)
            }
        } else {
            repeat(targets.size) { extendedSeedsByTarget.add(emptyList()) }
            targets
        }

        // Order blocks largest-frame-first and segment sequentially (each forward uses minimal ROI memory).
        val geometries = refinedTargets.indices.map { idx ->
            geometry(refinedTargets[idx], width, height, framePaddingDilation, extendedSeedsByTarget[idx])
        }
        val order = geometries.indices.sortedByDescending { geometries[it]?.frame?.pixels ?: 0 }
        for (idx in order) {
            checkActive()
            val geom = geometries[idx] ?: continue
            val blockMask = segmentBlock(
                geometry = geom,
                bitmap = bitmap,
                pageWidth = width,
                pageHeight = height,
                predictMaskNet = predictMaskNet,
                outputDilation = outputDilation,
                threshold = threshold,
                pruneOutsideSeed = pruneOutsideSeed,
            ) ?: continue
            val f = blockMask.frame
            for (y in 0 until f.height) {
                val dstRow = (f.y + y) * width + f.x
                val srcRow = y * f.width
                for (x in 0 until f.width) {
                    if (blockMask.mask[srcRow + x].toInt() != 0) {
                        outMask[dstRow + x] = 0xFF.toByte()
                    }
                }
            }
        }

        if (applySpare) {
            spare(outMask, width, height, kept = keptBlocks, erased = refinedTargets)
        }
        return refinedTargets
    }

    internal fun computeSpareBoxes(
        width: Int,
        height: Int,
        kept: List<AidokuBlock>,
        erased: List<AidokuBlock>,
    ): List<IntArray> {
        if (width <= 0 || height <= 0 || kept.isEmpty() || erased.isEmpty()) return emptyList()
        val page = AidokuRect(0.0, 0.0, width.toDouble(), height.toDouble())
        val erasedLines = erased.flatMap { it.erasableLines }.map { it.bounds }
        val boxes = ArrayList<IntArray>()
        for (line in kept.flatMap { it.erasableLines }.map { it.bounds }) {
            val area = line.area
            if (area <= 0.0) continue
            val covering = erasedLines.filter { it.intersects(line) }
            if (covering.isEmpty() || !covering.all { it.area >= OVERSIZED_LINE * area }) continue
            val box = line.insetBy(-2.0, -2.0).intersection(page)?.integral() ?: continue
            if (box.width < 1.0 || box.height < 1.0) continue
            val y0 = max(0, box.minY.toInt())
            val y1 = min(height, box.maxY.toInt())
            val x0 = max(0, box.minX.toInt())
            val x1 = min(width, box.maxX.toInt())
            if (x0 < x1 && y0 < y1) {
                boxes.add(intArrayOf(x0, y0, x1, y1))
            }
        }
        return boxes
    }

    private fun clearSpareBoxes(mask: ByteArray, width: Int, boxes: List<IntArray>) {
        for (box in boxes) {
            val x0 = box[0]
            val y0 = box[1]
            val x1 = box[2]
            val y1 = box[3]
            for (y in y0 until y1) {
                val row = y * width
                for (x in x0 until x1) mask[row + x] = 0
            }
        }
    }

    internal fun spare(
        mask: ByteArray,
        width: Int,
        height: Int,
        kept: List<AidokuBlock>,
        erased: List<AidokuBlock>,
    ) {
        if (mask.size != width * height || kept.isEmpty() || erased.isEmpty()) return
        clearSpareBoxes(mask, width, computeSpareBoxes(width, height, kept, erased))
    }

    private fun segmentBlock(
        geometry: Geometry,
        bitmap: Bitmap,
        pageWidth: Int,
        pageHeight: Int,
        predictMaskNet: ((chw: FloatArray, width: Int, height: Int) -> FloatArray?)?,
        outputDilation: Int,
        threshold: Float,
        pruneOutsideSeed: Boolean = true,
    ): BlockMask? {
        val frame = geometry.frame
        if (predictMaskNet == null || frame.pixels > MAXIMUM_BLOCK_PIXELS) {
            return polygonMask(geometry.polygons, pageWidth, pageHeight, outputDilation)
        }
        val regions = buildRegions(geometry)
        if (regions.roi.none { it.toInt() != 0 }) return null

        val w = frame.width
        val h = frame.height
        val frameArgb = IntArray(w * h)
        bitmap.getPixels(frameArgb, 0, w, frame.x, frame.y, w, h)

        val (bgR, bgG, bgB) = estimateBackground(regions, frameArgb, w, h)
        val k = maskNetFactor(geometry.thickness)
        val pw = (w + k - 1) / k
        val ph = (h + k - 1) / k
        val aw = ((pw + MASK_UNET_ALIGN - 1) / MASK_UNET_ALIGN) * MASK_UNET_ALIGN
        val ah = ((ph + MASK_UNET_ALIGN - 1) / MASK_UNET_ALIGN) * MASK_UNET_ALIGN
        val planeStride = aw * ah
        val chw = FloatArray(MASK_UNET_CHANNELS * planeStride)
        val scale = 1f / (k * k).toFloat()

        for (py in 0 until ph) {
            for (px in 0 until pw) {
                var s0 = 0f
                var s1 = 0f
                var s2 = 0f
                var s3 = 0f
                var s4 = 0f
                var s5 = 0f
                for (dy in 0 until k) {
                    val y = min(py * k + dy, h - 1)
                    val rowOff = y * w
                    for (dx in 0 until k) {
                        val x = min(px * k + dx, w - 1)
                        val idx = rowOff + x
                        val argb = frameArgb[idx]
                        val r = UNIT_LUT[(argb ushr 16) and 0xFF]
                        val g = UNIT_LUT[(argb ushr 8) and 0xFF]
                        val b = UNIT_LUT[argb and 0xFF]
                        s0 += r
                        s1 += g
                        s2 += b
                        s3 += max(max(abs(r - bgR), abs(g - bgG)), abs(b - bgB))
                        s4 += (regions.poly[idx].toInt() and 0xFF).toFloat()
                        s5 += (regions.roi[idx].toInt() and 0xFF).toFloat()
                    }
                }
                val dst = py * aw + px
                chw[dst] = s0 * scale
                chw[planeStride + dst] = s1 * scale
                chw[2 * planeStride + dst] = s2 * scale
                chw[3 * planeStride + dst] = s3 * scale
                chw[4 * planeStride + dst] = s4 * scale
                chw[5 * planeStride + dst] = s5 * scale
            }
            for (c in 0 until MASK_UNET_CHANNELS) {
                val rowBase = c * planeStride + py * aw
                val edgeVal = chw[rowBase + pw - 1]
                for (px in pw until aw) chw[rowBase + px] = edgeVal
            }
        }
        for (c in 0 until MASK_UNET_CHANNELS) {
            val srcRow = c * planeStride + (ph - 1) * aw
            for (py in ph until ah) {
                System.arraycopy(chw, srcRow, chw, c * planeStride + py * aw, aw)
            }
        }

        val coarse = predictMaskNet(chw, aw, ah)
            ?: return polygonMask(geometry.polygons, pageWidth, pageHeight, outputDilation)
        if (coarse.size < aw * ah) {
            return polygonMask(geometry.polygons, pageWidth, pageHeight, outputDilation)
        }

        val y0s = IntArray(h)
        val y1s = IntArray(h)
        val fys = FloatArray(h)
        buildCoarseAxis(h, ph, k, y0s, y1s, fys)

        val x0s = IntArray(w)
        val x1s = IntArray(w)
        val fxs = FloatArray(w)
        buildCoarseAxis(w, pw, k, x0s, x1s, fxs)

        val mask = ByteArray(frame.pixels)
        for (y in 0 until h) {
            val y0 = y0s[y]
            val y1 = y1s[y]
            val fy = fys[y]
            val topOff = y0 * aw
            val botOff = y1 * aw
            val rowOff = y * w
            for (x in 0 until w) {
                if (regions.gate[rowOff + x].toInt() == 0) continue
                val x0 = x0s[x]
                val x1 = x1s[x]
                val fx = fxs[x]
                val top = coarse[topOff + x0] * (1f - fx) + coarse[topOff + x1] * fx
                val bot = coarse[botOff + x0] * (1f - fx) + coarse[botOff + x1] * fx
                val value = top * (1f - fy) + bot * fy
                if (value >= threshold) {
                    mask[rowOff + x] = 1
                }
            }
        }
        if (pruneOutsideSeed) {
            val seedPlane = regions.poly.copyOf().also { plane ->
                for (i in geometry.polygons.size until geometry.seedPolygons.size) {
                    fillPolygon(
                        geometry.seedPolygons[i].map { Pt(it.x - frame.x.toFloat(), it.y - frame.y.toFloat()) },
                        plane,
                        w,
                        h,
                    )
                }
                for (end in geometry.lineEnds) {
                    fillPolygon(
                        end.map { Pt(it.x - frame.x.toFloat(), it.y - frame.y.toFloat()) },
                        plane,
                        w,
                        h,
                    )
                }
            }
            pruneDisconnectedOutsideSeed(mask, seedPlane, w, h)
        }
        if (outputDilation > 0) {
            dilateByteMask(mask, w, h, outputDilation)
        }
        return BlockMask(frame = frame, mask = mask)
    }

    /** Keep only connected foreground components that intersect at least one pixel of [seed]. */
    internal fun pruneDisconnectedOutsideSeed(mask: ByteArray, seed: ByteArray, w: Int, h: Int) {
        if (w <= 0 || h <= 0) return
        val total = w * h
        if (mask.size < total || seed.size < total) return
        val kept = ByteArray(total)
        val queue = IntArray(total)
        var head = 0
        var tail = 0
        for (i in 0 until total) {
            if (mask[i].toInt() != 0 && seed[i].toInt() != 0) {
                kept[i] = 1
                queue[tail++] = i
            }
        }
        while (head < tail) {
            val idx = queue[head++]
            val x = idx % w
            val y = idx / w
            val yFrom = max(0, y - 1)
            val yTo = min(h - 1, y + 1)
            val xFrom = max(0, x - 1)
            val xTo = min(w - 1, x + 1)
            for (ny in yFrom..yTo) {
                val rowOff = ny * w
                for (nx in xFrom..xTo) {
                    val n = rowOff + nx
                    if (kept[n].toInt() == 0 && mask[n].toInt() != 0) {
                        kept[n] = 1
                        queue[tail++] = n
                    }
                }
            }
        }
        System.arraycopy(kept, 0, mask, 0, total)
    }

    private fun buildCoarseAxis(
        fineLen: Int,
        pooledLen: Int,
        factor: Int,
        i0s: IntArray,
        i1s: IntArray,
        fs: FloatArray,
    ) {
        val maxIdx = max(0, pooledLen - 1)
        val fk = factor.toFloat()
        for (i in 0 until fineLen) {
            val c = ((i.toFloat() + 0.5f) / fk - 0.5f).coerceIn(0f, maxIdx.toFloat())
            val i0 = floor(c).toInt()
            i0s[i] = i0
            i1s[i] = min(i0 + 1, maxIdx)
            fs[i] = c - i0.toFloat()
        }
    }

    private fun buildRegions(geometry: Geometry): Regions {
        val frame = geometry.frame
        val w = frame.width
        val h = frame.height
        val poly = ByteArray(w * h)
        for (polygon in geometry.polygons) {
            fillPolygon(
                polygon.map { Pt(it.x - frame.x.toFloat(), it.y - frame.y.toFloat()) },
                poly,
                w,
                h,
            )
        }
        val roi = poly.copyOf()
        dilateByteMask(roi, w, h, geometry.roiRadius)
        for (end in geometry.lineEnds) {
            fillPolygon(
                end.map { Pt(it.x - frame.x.toFloat(), it.y - frame.y.toFloat()) },
                roi,
                w,
                h,
            )
        }
        val gate = roi.copyOf()
        dilateByteMask(gate, w, h, roundEven(GATE_SCALE * geometry.thickness))
        return Regions(poly = poly, roi = roi, gate = gate)
    }

    private fun estimateBackground(
        regions: Regions,
        frameArgb: IntArray,
        w: Int,
        h: Int,
    ): Triple<Float, Float, Float> {
        val total = w * h
        val grown = regions.roi.copyOf()
        dilateByteMask(grown, w, h, 3)
        val histR = IntArray(256)
        val histG = IntArray(256)
        val histB = IntArray(256)
        var count = 0
        for (i in 0 until total) {
            if (grown[i].toInt() != 0 && regions.roi[i].toInt() == 0) {
                val px = frameArgb[i]
                histR[(px ushr 16) and 0xFF]++
                histG[(px ushr 8) and 0xFF]++
                histB[px and 0xFF]++
                count++
            }
        }
        if (count < 8) {
            if (count > 0) {
                histR.fill(0)
                histG.fill(0)
                histB.fill(0)
                count = 0
            }
            for (i in 0 until total) {
                if (regions.roi[i].toInt() != 0 && regions.poly[i].toInt() == 0) {
                    val px = frameArgb[i]
                    histR[(px ushr 16) and 0xFF]++
                    histG[(px ushr 8) and 0xFF]++
                    histB[px and 0xFF]++
                    count++
                }
            }
        }
        if (count < 8) {
            if (count > 0) {
                histR.fill(0)
                histG.fill(0)
                histB.fill(0)
                count = 0
            }
            for (i in 0 until total) {
                if (regions.roi[i].toInt() != 0) {
                    val px = frameArgb[i]
                    histR[(px ushr 16) and 0xFF]++
                    histG[(px ushr 8) and 0xFF]++
                    histB[px and 0xFF]++
                    count++
                }
            }
        }
        if (count == 0) return Triple(1f, 1f, 1f)

        fun channelMed(hist: IntArray): Float {
            fun rank(k: Int): Int {
                var seen = 0
                for (v in 0 until 256) {
                    seen += hist[v]
                    if (seen > k) return v
                }
                return 255
            }
            return if (count % 2 == 1) {
                rank(count / 2) / 255f
            } else {
                0.5f * (rank(count / 2 - 1) + rank(count / 2)) / 255f
            }
        }
        return Triple(channelMed(histR), channelMed(histG), channelMed(histB))
    }

    private fun polygonMask(
        polygons: List<List<Pt>>,
        pageWidth: Int,
        pageHeight: Int,
        outputDilation: Int,
    ): BlockMask? {
        val frame = paddedFrame(polygons, pad = max(1, outputDilation) + 1, width = pageWidth, height = pageHeight)
            ?: return null
        val w = frame.width
        val h = frame.height
        val mask = ByteArray(w * h)
        for (polygon in polygons) {
            fillPolygon(
                polygon.map { Pt(it.x - frame.x.toFloat(), it.y - frame.y.toFloat()) },
                mask,
                w,
                h,
            )
        }
        if (outputDilation > 0) {
            dilateByteMask(mask, w, h, outputDilation)
        }
        return BlockMask(frame = frame, mask = mask)
    }

    internal fun dilateByteMask(mask: ByteArray, w: Int, h: Int, r: Int) {
        if (r <= 0 || w <= 0 || h <= 0) return
        // Stream horizontal dilation in-place using a single-row buffer to avoid a full-page allocation.
        val rowTmp = ByteArray(w)
        for (y in 0 until h) {
            val rowOff = y * w
            var last = -1 - r
            for (x in 0 until min(w, r)) {
                if (mask[rowOff + x].toInt() != 0) last = max(last, x)
            }
            for (x in 0 until w) {
                val ahead = x + r
                if (ahead < w && mask[rowOff + ahead].toInt() != 0) last = ahead
                rowTmp[x] = if (last >= x - r) 1 else 0
            }
            System.arraycopy(rowTmp, 0, mask, rowOff, w)
        }
        // Vertical pass runs in-place because r >= 1 ensures ahead = y + r always reads untouched rows.
        val lastRow = IntArray(w) { -1 - r }
        val preLimit = min(h, r)
        for (y in 0 until preLimit) {
            val rowOff = y * w
            for (x in 0 until w) {
                if (mask[rowOff + x].toInt() != 0) lastRow[x] = y
            }
        }
        for (y in 0 until h) {
            val ahead = y + r
            if (ahead < h) {
                val aheadOff = ahead * w
                for (x in 0 until w) {
                    if (mask[aheadOff + x].toInt() != 0) lastRow[x] = ahead
                }
            }
            val thresholdY = y - r
            val dstOff = y * w
            for (x in 0 until w) {
                mask[dstOff + x] = if (lastRow[x] >= thresholdY) 1 else 0
            }
        }
    }

    internal fun fillPolygon(polygon: List<Pt>, plane: ByteArray, w: Int, h: Int) {
        if (polygon.size < 3 || w <= 0 || h <= 0) return
        var minY = Double.POSITIVE_INFINITY
        var maxY = Double.NEGATIVE_INFINITY
        for (p in polygon) {
            val py = p.y.toDouble()
            if (py < minY) minY = py
            if (py > maxY) maxY = py
        }
        val top = max(0, ceil(minY - 1e-6).toInt())
        val bottom = min(h - 1, floor(maxY + 1e-6).toInt())
        if (top > bottom) return

        val crossings = ArrayList<Double>(polygon.size)
        for (y in top..bottom) {
            val yc = y.toDouble()
            crossings.clear()
            var lo = Double.POSITIVE_INFINITY
            var hi = Double.NEGATIVE_INFINITY
            for (k in polygon.indices) {
                val p = polygon[k]
                val q = polygon[(k + 1) % polygon.size]
                val px = p.x.toDouble()
                val py = p.y.toDouble()
                val qx = q.x.toDouble()
                val qy = q.y.toDouble()
                if (py == qy) {
                    if (abs(py - yc) < 1e-6) {
                        lo = min(lo, min(px, qx))
                        hi = max(hi, max(px, qx))
                    }
                    continue
                }
                val ax: Double
                val ay: Double
                val bx: Double
                val by: Double
                if (py < qy) {
                    ax = px
                    ay = py
                    bx = qx
                    by = qy
                } else {
                    ax = qx
                    ay = qy
                    bx = px
                    by = py
                }
                if (yc < ay - 1e-6 || yc > by + 1e-6) continue
                val x = ax + (yc - ay) * (bx - ax) / (by - ay)
                if (x < lo) lo = x
                if (x > hi) hi = x
                if (yc >= ay && yc < by) crossings.add(x)
            }
            crossings.sort()
            fun fillSpan(left: Double, right: Double) {
                val from = max(0, ceil(left - 1e-6).toInt())
                val to = min(w - 1, floor(right + 1e-6).toInt())
                if (from <= to) {
                    val rowOff = y * w
                    for (xx in from..to) plane[rowOff + xx] = 1
                }
            }
            var k = 0
            while (k + 1 < crossings.size) {
                fillSpan(crossings[k], crossings[k + 1])
                k += 2
            }
            if (crossings.size < 2 && lo <= hi) {
                fillSpan(lo, hi)
            }
        }
    }

    internal fun geometry(
        block: AidokuBlock,
        width: Int,
        height: Int,
        outputDilation: Int = 0,
        extendedSeedPolygons: List<List<Pt>> = emptyList(),
    ): Geometry? {
        val polygons = linePolygons(block)
        if (polygons.isEmpty()) return null
        val seedPolygons = if (extendedSeedPolygons.isEmpty()) {
            polygons
        } else {
            val usableExtra = extendedSeedPolygons.filter { it.all(::isUsable) && polygonArea(it) > 0.0 }
            if (usableExtra.isEmpty()) polygons else polygons + usableExtra
        }
        val thickness = min(
            MAXIMUM_THICKNESS,
            max(1.0, AidokuResources.median(polygons.map(::minimumRectSide))),
        )
        val roiRadius = max(ROI_MINIMUM, roundEven(ROI_SCALE * thickness))
        val context = max(
            max(6, roundEven(0.6 * thickness)),
            max(2 * (roundEven(0.25 * thickness) or 1), max(CONTEXT_DILATION_FOR_PAD, outputDilation)),
        )
        val pad = roiRadius + context + 4
        val along = LINE_END_EXTENSION * thickness
        val lineEnds = block.erasableLines.map { line ->
            val grown = if (line.vertical) {
                line.bounds.insetBy(0.0, -along)
            } else {
                line.bounds.insetBy(-along, 0.0)
            }
            grown.corners()
        }.filter { it.all(::isUsable) }
        val frame = paddedFrame(polygons + lineEnds, pad = pad, width = width, height = height) ?: return null
        return Geometry(
            polygons = polygons,
            thickness = thickness,
            roiRadius = roiRadius,
            frame = frame,
            lineEnds = lineEnds,
            seedPolygons = seedPolygons,
        )
    }

    private fun linePolygons(block: AidokuBlock): List<List<Pt>> {
        var polygons = block.erasableLines.map { line ->
            if (line.polygon.size >= 3) line.polygon else line.bounds.corners()
        }.filter { poly -> poly.all(::isUsable) && polygonArea(poly) > 0.0 }
        if (polygons.isEmpty()) {
            val fallback = if (block.polygon.size >= 3) block.polygon else block.bounds.corners()
            if (fallback.all(::isUsable) && polygonArea(fallback) > 0.0) {
                polygons = listOf(fallback)
            }
        }
        return polygons
    }

    private fun paddedFrame(polygons: List<List<Pt>>, pad: Int, width: Int, height: Int): Frame? {
        var minX = Double.POSITIVE_INFINITY
        var minY = Double.POSITIVE_INFINITY
        var maxX = Double.NEGATIVE_INFINITY
        var maxY = Double.NEGATIVE_INFINITY
        for (poly in polygons) {
            for (pt in poly) {
                val px = pt.x.toDouble()
                val py = pt.y.toDouble()
                if (px < minX) minX = px
                if (py < minY) minY = py
                if (px > maxX) maxX = px
                if (py > maxY) maxY = py
            }
        }
        if (!minX.isFinite() || !minY.isFinite()) return null
        val x0 = max(0, floor(minX).toInt() - pad)
        val y0 = max(0, floor(minY).toInt() - pad)
        val x1 = min(width, ceil(maxX).toInt() + pad + 1)
        val y1 = min(height, ceil(maxY).toInt() + pad + 1)
        return if (x1 > x0 && y1 > y0) Frame(x0, y0, x1 - x0, y1 - y0) else null
    }

    private fun isUsable(pt: Pt): Boolean =
        pt.x.isFinite() && pt.y.isFinite() &&
            abs(pt.x.toDouble()) <= MAXIMUM_COORDINATE &&
            abs(pt.y.toDouble()) <= MAXIMUM_COORDINATE

    private fun polygonArea(polygon: List<Pt>): Double {
        if (polygon.size < 3) return 0.0
        var sum = 0.0
        for (k in polygon.indices) {
            val p = polygon[k]
            val q = polygon[(k + 1) % polygon.size]
            sum += p.x.toDouble() * q.y.toDouble() - q.x.toDouble() * p.y.toDouble()
        }
        return 0.5 * abs(sum)
    }

    private fun minimumRectSide(polygon: List<Pt>): Double {
        val hull = convexHull(polygon)
        if (hull.size < 3) return 0.0
        var best = Double.POSITIVE_INFINITY
        var side = 0.0
        for (k in hull.indices) {
            val p = hull[k]
            val q = hull[(k + 1) % hull.size]
            val len = hypot((q.x - p.x).toDouble(), (q.y - p.y).toDouble())
            if (len <= 0.0) continue
            val ux = (q.x - p.x).toDouble() / len
            val uy = (q.y - p.y).toDouble() / len
            var minU = Double.POSITIVE_INFINITY
            var maxU = Double.NEGATIVE_INFINITY
            var minV = Double.POSITIVE_INFINITY
            var maxV = Double.NEGATIVE_INFINITY
            for (pt in hull) {
                val dx = (pt.x - p.x).toDouble()
                val dy = (pt.y - p.y).toDouble()
                val u = dx * ux + dy * uy
                val v = -dx * uy + dy * ux
                if (u < minU) minU = u
                if (u > maxU) maxU = u
                if (v < minV) minV = v
                if (v > maxV) maxV = v
            }
            val a = maxU - minU
            val b = maxV - minV
            if (a * b < best) {
                best = a * b
                side = min(a, b)
            }
        }
        return side
    }

    private fun convexHull(points: List<Pt>): List<Pt> {
        val sorted = points.sortedWith { a, b ->
            if (a.x != b.x) a.x.compareTo(b.x) else a.y.compareTo(b.y)
        }
        if (sorted.size < 3) return sorted
        fun cross(o: Pt, a: Pt, b: Pt): Double =
            (a.x - o.x).toDouble() * (b.y - o.y).toDouble() -
                (a.y - o.y).toDouble() * (b.x - o.x).toDouble()
        val lower = ArrayList<Pt>(sorted.size)
        for (p in sorted) {
            while (lower.size >= 2 && cross(lower[lower.size - 2], lower.last(), p) <= 0.0) {
                lower.removeAt(lower.size - 1)
            }
            lower.add(p)
        }
        val upper = ArrayList<Pt>(sorted.size)
        for (idx in sorted.indices.reversed()) {
            val p = sorted[idx]
            while (upper.size >= 2 && cross(upper[upper.size - 2], upper.last(), p) <= 0.0) {
                upper.removeAt(upper.size - 1)
            }
            upper.add(p)
        }
        return lower.subList(0, lower.size - 1) + upper.subList(0, upper.size - 1)
    }

    private fun roundEven(value: Double): Int = round(value).toInt()

    // MARK: - PipelineLineEnds

    private fun refineLineEnds(
        line: AidokuLine,
        bitmap: Bitmap,
        pageW: Int,
        pageH: Int,
        regions: List<AidokuLayoutRegion>,
        forest: AidokuStyleForest,
        classifier: LineEndClassifier?,
    ): AidokuLine {
        val offsets = predictLineEndOffsets(line, bitmap, pageW, pageH, regions, forest, classifier)
            ?: return line
        val b = line.bounds
        val vertical = b.height >= b.width
        val thickness = if (vertical) b.width else b.height
        val slack = LINE_END_MARGIN - LINE_END_EXTENSION
        val d0 = max(0.0, (offsets.first + slack) * thickness)
        val d1 = max(0.0, (offsets.second + slack) * thickness)
        if (d0 <= 0.0 && d1 <= 0.0) return line
        val mid = if (vertical) b.midY else b.midX
        val newPoly = line.polygon.map { p ->
            if (vertical) {
                Pt(p.x, (if (p.y.toDouble() < mid) p.y.toDouble() - d0 else p.y.toDouble() + d1).toFloat())
            } else {
                Pt((if (p.x.toDouble() < mid) p.x.toDouble() - d0 else p.x.toDouble() + d1).toFloat(), p.y)
            }
        }
        val newBounds = if (vertical) {
            AidokuRect.fromXYWH(b.minX, b.minY - d0, b.width, b.height + d0 + d1)
        } else {
            AidokuRect.fromXYWH(b.minX - d0, b.minY, b.width + d0 + d1, b.height)
        }
        return line.copy(polygon = newPoly, bounds = newBounds)
    }

    private fun predictLineEndOffsets(
        line: AidokuLine,
        bitmap: Bitmap,
        pageW: Int,
        pageH: Int,
        regions: List<AidokuLayoutRegion>,
        forest: AidokuStyleForest,
        classifier: LineEndClassifier?,
    ): Pair<Double, Double>? {
        val b = line.bounds
        if (!b.corners().all(::isUsable)) return null
        val x0 = b.minX
        val y0 = b.minY
        val x1 = b.maxX
        val y1 = b.maxY
        val vertical = b.height >= b.width
        val thickness = if (vertical) x1 - x0 else y1 - y0
        if (thickness <= 0.0 || thickness > MAXIMUM_THICKNESS) return null

        // Bound the max pixel window we could read (up to max(1.5, 3.0) * T + 2 beyond along ends).
        val maxReachPx = ceil(3.0 * thickness).toInt() + 2
        val roiX0 = max(0, floor(x0).toInt() - if (vertical) 0 else maxReachPx)
        val roiY0 = max(0, floor(y0).toInt() - if (vertical) maxReachPx else 0)
        val roiX1 = min(pageW, ceil(x1).toInt() + if (vertical) 0 else maxReachPx)
        val roiY1 = min(pageH, ceil(y1).toInt() + if (vertical) maxReachPx else 0)
        val roiW = roiX1 - roiX0
        val roiH = roiY1 - roiY0
        if (roiW <= 0 || roiH <= 0) return null
        val roiPixels = IntArray(roiW * roiH)
        bitmap.getPixels(roiPixels, 0, roiW, roiX0, roiY0, roiW, roiH)

        fun gray(px: Int, py: Int): Int {
            val argb = roiPixels[(py - roiY0) * roiW + (px - roiX0)]
            val r = (argb ushr 16) and 0xFF
            val g = (argb ushr 8) and 0xFF
            val bl = argb and 0xFF
            return (r * 19595 + g * 38470 + bl * 7471 + 0x8000) ushr 16
        }

        val histogram = IntArray(256)
        val bx0 = max(roiX0, x0.toInt())
        val by0 = max(roiY0, y0.toInt())
        val bx1 = min(roiX1, ceil(x1).toInt())
        val by1 = min(roiY1, ceil(y1).toInt())
        var count = 0
        if (bx1 > bx0 && by1 > by0) {
            for (yy in by0 until by1) {
                for (xx in bx0 until bx1) {
                    histogram[gray(xx, yy)]++
                    count++
                }
            }
        }
        var background = 255.0
        if (count > 0) {
            fun valueAt(rank: Int): Int {
                var seen = 0
                for (lvl in 0 until 256) {
                    seen += histogram[lvl]
                    if (seen > rank) return lvl
                }
                return 255
            }
            background = if (count % 2 == 1) {
                valueAt(count / 2).toDouble()
            } else {
                0.5 * (valueAt(count / 2 - 1) + valueAt(count / 2)).toDouble()
            }
        }

        val r = ceil(1.5 * thickness).toInt()
        val crossLow = if (vertical) x0 else y0
        val crossHigh = if (vertical) x1 else y1
        val alongLow = if (vertical) y0 else x0
        val alongHigh = if (vertical) y1 else x1
        val crossLimit = if (vertical) pageW else pageH
        val alongLimit = if (vertical) pageH else pageW
        val start = round(crossLow + 0.1 * thickness).toInt()
        val a = max(if (vertical) roiX0 else roiY0, max(0, start))
        val c = min(
            if (vertical) roiX1 else roiY1,
            min(crossLimit, max(start + 1, round(crossHigh - 0.1 * thickness).toInt())),
        )
        if (c <= a) return null

        val lo = floor(alongLow).toInt() - r
        val hi = ceil(alongHigh).toInt() + r
        val length = hi - lo
        if (length <= 0) return null
        val profile0 = DoubleArray(length)
        val profile1 = DoubleArray(length)
        val alongMinRoi = if (vertical) roiY0 else roiX0
        val alongMaxRoi = if (vertical) roiY1 else roiX1
        for (i in 0 until length) {
            val along = lo + i
            if (along < 0 || along >= alongLimit || along < alongMinRoi || along >= alongMaxRoi) continue
            var lowHits = 0
            var highHits = 0
            for (cross in a until c) {
                val g = if (vertical) gray(cross, along) else gray(along, cross)
                val d = abs(g.toDouble() - background)
                if (d > 40.0) lowHits++
                if (d > 90.0) highHits++
            }
            val span = (c - a).toDouble()
            profile0[i] = lowHits.toDouble() / span
            profile1[i] = highHits.toDouble() / span
        }

        val first = floor(alongLow).toInt() - lo
        val last = ceil(alongHigh).toInt() - lo
        val cx = 0.5 * (x0 + x1)
        val cy = 0.5 * (y0 + y1)

        fun buildEndFeatures(which: Int): DoubleArray {
            val position = (if (which == 1) last else first).toDouble()
            val sign = if (which == 1) 1.0 else -1.0
            val feat = DoubleArray(45)
            var pos = 0
            for (profile in arrayOf(profile0, profile1)) {
                for (k in 0 until 19) {
                    val p = position + sign * ((k - 6).toDouble() / 10.0) * thickness
                    val q = position + sign * ((k - 5).toDouble() / 10.0) * thickness
                    val from = max(0, round(min(p, q)).toInt())
                    val to = min(length, max(from + 1, round(max(p, q)).toInt()))
                    if (to > from) {
                        var sum = 0.0
                        for (idx in from until to) sum += profile[idx]
                        feat[pos++] = sum / (to - from).toDouble()
                    } else {
                        feat[pos++] = 0.0
                    }
                }
            }
            val endCoord = if (vertical) (if (which == 1) y1 else y0) else (if (which == 1) x1 else x0)
            fun distTo(kind: AidokuLayoutKind): Double {
                var best = 9.0
                for (reg in regions) {
                    if (reg.kind != kind) continue
                    val q = reg.bounds
                    if (cx < q.minX || cx > q.maxX || cy < q.minY || cy > q.maxY) continue
                    val edge = if (vertical) (if (which == 1) q.maxY else q.minY) else (if (which == 1) q.maxX else q.minX)
                    best = min(best, sign * (edge - endCoord) / thickness)
                }
                return best
            }
            feat[pos++] = thickness
            feat[pos++] = (alongHigh - alongLow) / thickness
            feat[pos++] = if (vertical) 1.0 else 0.0
            feat[pos++] = which.toDouble()
            feat[pos++] = distTo(AidokuLayoutKind.TEXT)
            feat[pos++] = distTo(AidokuLayoutKind.BALLOON)
            feat[pos] = background
            return feat
        }

        fun measureInkRun(which: Int): Double {
            val e = round(if (which == 1) alongHigh else alongLow).toInt()
            val gap = 0.4 * thickness
            var lastHit = -1
            var i = 0
            while (i.toDouble() <= 3.0 * thickness) {
                val along = if (which == 1) e + i else e - 1 - i
                if (along < 0 || along >= alongLimit || along < alongMinRoi || along >= alongMaxRoi) break
                var hits = 0
                for (cross in a until c) {
                    val g = if (vertical) gray(cross, along) else gray(along, cross)
                    if (abs(g.toDouble() - background) > 40.0) hits++
                }
                if (hits.toDouble() / (c - a).toDouble() > 0.02) {
                    lastHit = i
                } else if ((i - lastHit).toDouble() > gap) {
                    break
                }
                i++
            }
            return (lastHit + 1).toDouble() / thickness
        }

        fun solveEnd(which: Int): Double {
            val x = buildEndFeatures(which)
            val predicted = forest.logit(x)
            val edge = x[x.size - 3]
            if (classifier == null || edge >= 9.0 || !classifier.fires(x)) return predicted
            return max(predicted, min(measureInkRun(which), max(edge, 0.0)) + 0.1 - LINE_END_MARGIN)
        }

        return solveEnd(0) to solveEnd(1)
    }
}
