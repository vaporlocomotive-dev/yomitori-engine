package li.joye.yakuyomi.engine

import android.graphics.Bitmap
import android.graphics.Color
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min

/** Pure helpers for Aidoku V2 pipeline orchestration (banding, S1||S3 merge, post-S5 settlement). */
internal object AidokuPipelineSupport {
    const val BAND_OVERLAP_PX = 48

    internal fun computeExpandedBandRange(
        band: IntRange,
        pageHeight: Int,
        overlapPx: Int = BAND_OVERLAP_PX,
    ): IntRange {
        if (band.isEmpty() || pageHeight <= 0) return IntRange.EMPTY
        val pad = overlapPx.coerceAtLeast(0)
        val first = if (band.first > 0) (band.first - pad).coerceAtLeast(0) else 0
        val last = if (band.last < pageHeight - 1) {
            (band.last + pad).coerceAtMost(pageHeight - 1)
        } else {
            (pageHeight - 1).coerceAtLeast(0)
        }
        return first..last
    }

    internal fun bandOverlapWeight(
        row: Int,
        overlapStart: Int,
        overlapEnd: Int,
    ): Double {
        val span = overlapEnd - overlapStart
        if (span <= 0) return 0.5
        return ((row - overlapStart).toDouble() / span.toDouble()).coerceIn(0.0, 1.0)
    }

    /**
     * Feathers one overlap row in-place (`dst` holds the earlier band, `src` holds the next band).
     * Pixels where `dst == src` are left untouched so unmasked original RGB/alpha stay bit-identical.
     */
    internal fun blendBandOverlapRow(
        dst: IntArray,
        dstOffset: Int,
        src: IntArray,
        srcOffset: Int,
        width: Int,
        t: Double,
    ) {
        val weight = t.coerceIn(0.0, 1.0)
        if (weight <= 0.0) return
        if (weight >= 1.0) {
            System.arraycopy(src, srcOffset, dst, dstOffset, width)
            return
        }
        val inv = 1.0 - weight
        for (x in 0 until width) {
            val d = dst[dstOffset + x]
            val s = src[srcOffset + x]
            if (d == s) continue
            val da = (d ushr 24) and 0xFF
            val dr = (d ushr 16) and 0xFF
            val dg = (d ushr 8) and 0xFF
            val db = d and 0xFF
            val sa = (s ushr 24) and 0xFF
            val sr = (s ushr 16) and 0xFF
            val sg = (s ushr 8) and 0xFF
            val sb = s and 0xFF
            val a = (da * inv + sa * weight + 0.5).toInt().coerceIn(0, 255)
            val r = (dr * inv + sr * weight + 0.5).toInt().coerceIn(0, 255)
            val g = (dg * inv + sg * weight + 0.5).toInt().coerceIn(0, 255)
            val b = (db * inv + sb * weight + 0.5).toInt().coerceIn(0, 255)
            dst[dstOffset + x] = (a shl 24) or (r shl 16) or (g shl 8) or b
        }
    }

    fun shouldUsePureAidokuS6S7(
        hasLayoutDetector: Boolean,
        hasMaskUnet: Boolean,
        inpainterMethod: String,
    ): Boolean = hasLayoutDetector && hasMaskUnet && inpainterMethod != "boxfill"

    fun polygonKey(polygon: List<Pt>): List<Float> {
        val out = ArrayList<Float>(polygon.size * 2)
        for (pt in polygon) {
            out.add(pt.x)
            out.add(pt.y)
        }
        return out
    }

    /**
     * Merges speculative S3 reads (on S2 fragments) with S3 reads on newly assembled polygons
     * so unjoined fragments reuse their overlapped read without a second OCR pass.
     */
    fun mergeSpeculativeS3Reads(
        assembled: List<AidokuLine>,
        speculative: List<AidokuLine>?,
        restReads: List<AidokuLine>,
    ): List<AidokuLine> {
        val byPoly = HashMap<List<Float>, Pair<String, Float>>()
        for (ln in restReads) {
            byPoly.putIfAbsent(polygonKey(ln.polygon), ln.text to ln.confidence)
        }
        if (speculative != null) {
            for (ln in speculative) {
                byPoly.putIfAbsent(polygonKey(ln.polygon), ln.text to ln.confidence)
            }
        }
        return assembled.mapNotNull { line ->
            val hit = byPoly[polygonKey(line.polygon)] ?: return@mapNotNull null
            line.copy(text = hit.first, confidence = hit.second)
        }
    }

    fun offsetRectY(rect: AidokuRect, dy: Double): AidokuRect =
        AidokuRect(rect.x0, rect.y0 + dy, rect.x1, rect.y1 + dy)

    fun offsetLayoutY(region: AidokuLayoutRegion, dy: Double): AidokuLayoutRegion =
        region.copy(bounds = offsetRectY(region.bounds, dy))

    fun offsetLineY(line: AidokuLine, dy: Double, idOffset: Int): AidokuLine {
        val dyF = dy.toFloat()
        return line.copy(
            id = line.id + idOffset,
            polygon = line.polygon.map { Pt(it.x, it.y + dyF) },
            bounds = offsetRectY(line.bounds, dy),
            measure = line.measure?.map { Pt(it.x, it.y + dyF) },
        )
    }

    fun offsetBlockY(
        block: AidokuBlock,
        dy: Double,
        idOffset: Int,
        orderOffset: Int,
        lineIdOffset: Int,
    ): AidokuBlock = block.copy(
        id = block.id + idOffset,
        lines = block.lines.map { offsetLineY(it, dy, lineIdOffset) },
        bounds = offsetRectY(block.bounds, dy),
        polygon = block.polygon.map { Pt(it.x, it.y + dy.toFloat()) },
        readingOrder = block.readingOrder + orderOffset,
        balloon = block.balloon?.let { offsetRectY(it, dy) },
        measureBounds = block.measureBounds?.let { offsetRectY(it, dy) },
        detectedBalloon = block.detectedBalloon?.let { offsetRectY(it, dy) },
        readingLines = block.readingLines.map { offsetLineY(it, dy, lineIdOffset) },
        rows = block.rows?.let {
            AidokuRowSpans(it.top + dy, it.step, it.centre, it.halfWidths.copyOf())
        },
        ground = block.ground?.let { offsetRectY(it, dy) },
        panel = block.panel?.let { offsetRectY(it, dy) },
    )

    /** Predicts the S6/S7 erase set before S5 finishes, mirroring `TranslationPipeline.swift`. */
    fun predictAidokuErasedFlags(
        blocks: List<AidokuBlock>,
        layout: List<AidokuLayoutRegion>,
        eligibleFlags: BooleanArray,
    ): BooleanArray {
        val expected = blocks.mapIndexed { idx, block ->
            if (block.role == AidokuRole.BACKGROUND || idx >= eligibleFlags.size || !eligibleFlags[idx]) {
                block
            } else {
                val filled = block.copy(translation = block.sourceText)
                val asSfx = filled.copy(role = AidokuRole.SFX)
                if (AidokuRoleFilter.keepsSource(asSfx) &&
                    AidokuRoleFilter.evidence(AidokuLayoutKind.TEXT, block.bounds, layout) < 0.50
                ) {
                    asSfx
                } else {
                    filled
                }
            }
        }
        val rescued = AidokuRoleFilter.rescuingSpeech(expected, layout)
        val filtered = AidokuRoleFilter.keepingArt(rescued, layout)
        return BooleanArray(blocks.size) { idx ->
            idx < eligibleFlags.size && eligibleFlags[idx] &&
                AidokuLayout.isPaintable(filtered[idx])
        }
    }

    /**
     * Port of Aidoku `TranslationPipeline.settled`:
     * runs `rescuingSpeech` -> restores S4b interior geometry (`balloon`, `detectedBalloon`, `rows`,
     * `ground`, `panel`) -> runs `keepingArt` -> optional Yomitori border/ignoreBubble checks.
     */
    fun settlePostTranslation(
        output: List<AidokuBlock>,
        interior: List<AidokuBlock>,
        layout: List<AidokuLayoutRegion>,
        borderArtifactCheck: (AidokuBlock) -> Boolean = { false },
        ignoreBubbleCheck: (AidokuBlock) -> Boolean = { false },
    ): List<AidokuBlock> {
        val interiorById = interior.associateBy { it.id }
        val rescued = AidokuRoleFilter.rescuingSpeech(output, layout).map { block ->
            val src = interiorById[block.id] ?: return@map block
            block.copy(
                balloon = src.balloon,
                detectedBalloon = src.detectedBalloon,
                rows = src.rows,
                ground = src.ground,
                panel = src.panel,
            )
        }
        val artFiltered = AidokuRoleFilter.keepingArt(rescued, layout)
        return artFiltered.map { block ->
            if (block.role != AidokuRole.BACKGROUND &&
                (borderArtifactCheck(block) || ignoreBubbleCheck(block))
            ) {
                block.copy(role = AidokuRole.BACKGROUND)
            } else {
                block
            }
        }
    }

    /**
     * Runs pure Aidoku S6+S7 per band on a tall page (`bands.size > 1`), stitching tight mask
     * and cleaned pixels back onto full-page bitmaps while preserving `page.density` and unmasked alpha.
     */
    suspend fun runAidokuS6S7Banded(
        inpainter: Inpainter,
        page: Bitmap,
        input: AnalysisRgb,
        erasedBlocks: List<AidokuBlock>,
        keptBlocks: List<AidokuBlock>,
        layout: List<AidokuLayoutRegion>,
        regions: List<TextRegion>,
        bands: List<IntRange>,
        checkActive: () -> Unit,
    ): Pair<Bitmap, Bitmap> {
        val w = page.width
        val h = page.height
        val fullMask = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888).apply {
            density = page.density
            eraseColor(Color.BLACK)
        }
        var fullCleaned: Bitmap? = null
        var transferred = false
        try {
            val cleaned = checkNotNull(page.copy(Bitmap.Config.ARGB_8888, true)) { "Cannot copy page bitmap" }.apply {
                density = page.density
            }
            fullCleaned = cleaned
            val chunkRows = 64
            val rowBuf = IntArray(w * chunkRows)
            val dstBuf = IntArray(w * chunkRows)
            var prevExpandedLast = -1
            for (band in bands) {
                checkActive()
                if (band.isEmpty()) continue
                val ownedFirst = band.first.coerceIn(0, h - 1)
                val ownedLast = band.last.coerceIn(0, h - 1)
                val ownedH = ownedLast - ownedFirst + 1
                if (ownedH <= 0) continue

                val expanded = computeExpandedBandRange(ownedFirst..ownedLast, h, BAND_OVERLAP_PX)
                if (expanded.isEmpty()) continue
                val expY0 = expanded.first
                val expH = expanded.last - expanded.first + 1
                val expRect = AidokuRect.fromXYWH(0.0, expY0.toDouble(), w.toDouble(), expH.toDouble())
                val bandErased = erasedBlocks.filter { it.bounds.intersects(expRect) }
                    .map { offsetBlockY(it, -expY0.toDouble(), 0, 0, 0) }
                if (bandErased.isEmpty()) continue
                val bandKept = keptBlocks.filter { it.bounds.intersects(expRect) }
                    .map { offsetBlockY(it, -expY0.toDouble(), 0, 0, 0) }
                val bandLayout = layout.filter { it.bounds.intersects(expRect) }
                    .map { offsetLayoutY(it, -expY0.toDouble()) }
                val bandPage = Bitmap.createBitmap(page, 0, expY0, w, expH).apply { density = page.density }
                var bandInputBmp: Bitmap? = null
                try {
                    val resolvedInputBmp = if (input.bitmap === page) {
                        bandPage
                    } else {
                        Bitmap.createBitmap(input.bitmap, 0, expY0, w, expH).apply { density = page.density }
                    }
                    bandInputBmp = resolvedInputBmp
                    AnalysisRgb.acquire(resolvedInputBmp).use { bandInput ->
                        val maskPair = inpainter.buildAidokuTightAndDilatedMasks(
                            input = bandInput,
                            erasedBlocks = bandErased,
                            keptBlocks = bandKept,
                            layout = bandLayout,
                            checkActive = checkActive,
                        )
                        try {
                            val bandCleaned = inpainter.inpaintAidokuDirectAot(
                                page = bandPage,
                                input = bandInput,
                                maskBytes = maskPair.dilatedBytes,
                                regions = emptyList(),
                                checkActive = checkActive,
                            )
                            try {
                                // Copy only this band's owned rows to fullMask (no seam conflict).
                                val maskSrcY = ownedFirst - expY0
                                var mdy = 0
                                while (mdy < ownedH) {
                                    val rows = min(chunkRows, ownedH - mdy)
                                    maskPair.tightBitmap.getPixels(rowBuf, 0, w, 0, maskSrcY + mdy, w, rows)
                                    fullMask.setPixels(rowBuf, 0, w, 0, ownedFirst + mdy, w, rows)
                                    mdy += rows
                                }

                                // Feather overlap rows shared with the previously written band; copy the rest.
                                val overlapEnd = if (prevExpandedLast >= expY0) {
                                    min(expanded.last, prevExpandedLast)
                                } else {
                                    expY0 - 1
                                }
                                if (overlapEnd >= expY0) {
                                    val ovCount = overlapEnd - expY0 + 1
                                    var ody = 0
                                    while (ody < ovCount) {
                                        val rows = min(chunkRows, ovCount - ody)
                                        val pageY = expY0 + ody
                                        fullCleaned.getPixels(dstBuf, 0, w, 0, pageY, w, rows)
                                        bandCleaned.getPixels(rowBuf, 0, w, 0, ody, w, rows)
                                        for (r in 0 until rows) {
                                            val t = bandOverlapWeight(pageY + r, expY0, overlapEnd)
                                            blendBandOverlapRow(dstBuf, r * w, rowBuf, r * w, w, t)
                                        }
                                        fullCleaned.setPixels(dstBuf, 0, w, 0, pageY, w, rows)
                                        ody += rows
                                    }
                                }
                                val copyStartY = max(expY0, overlapEnd + 1)
                                val copyH = expanded.last - copyStartY + 1
                                if (copyH > 0) {
                                    val srcStartY = copyStartY - expY0
                                    var cdy = 0
                                    while (cdy < copyH) {
                                        val rows = min(chunkRows, copyH - cdy)
                                        bandCleaned.getPixels(rowBuf, 0, w, 0, srcStartY + cdy, w, rows)
                                        fullCleaned.setPixels(rowBuf, 0, w, 0, copyStartY + cdy, w, rows)
                                        cdy += rows
                                    }
                                }
                                prevExpandedLast = max(prevExpandedLast, expanded.last)
                            } finally {
                                if (bandCleaned !== bandPage) bandCleaned.recycle()
                            }
                        } finally {
                            maskPair.tightBitmap.recycle()
                        }
                    }
                } finally {
                    val allocated = bandInputBmp
                    if (allocated != null && allocated !== bandPage && allocated !== input.bitmap) allocated.recycle()
                    if (bandPage !== page) bandPage.recycle()
                }
            }
            for (r in regions) {
                if (!r.preserveOriginal) r.onArt = true
            }
            val resultCleaned = checkNotNull(fullCleaned)
            transferred = true
            return fullMask to resultCleaned
        } finally {
            if (!transferred) {
                fullMask.recycle()
                fullCleaned?.recycle()
            }
        }
    }
}
