package li.joye.yakuyomi.engine

import android.graphics.Bitmap
import android.graphics.Typeface

/**
 * Public entry point for re-rendering a cleaned page through the Aidoku V2
 * S4b (interior) -> S8 (style) -> S9 (layout) -> S10 (contrast-aware painter) stack.
 *
 * Caller-owned [cleaned] and [original] bitmaps are never mutated or recycled.
 */
object AidokuRenderer {
    /** Identifier stamped on renders produced by this Aidoku V2 pipeline revision. */
    const val RENDER_VERSION: String = "v2-render-11"

    /**
     * Renders translated [regions] onto a copy of [cleaned] using [original] for
     * interior geometry, style estimation, and art-row avoidance.
     *
     * Active regions are those with `!region.preserveOriginal && !region.translatedText.isNullOrBlank()`.
     * Preserves `cleaned.density` and checks protected regions against painted pixels.
     *
     * [readingDirection] is accepted for caller compatibility and future block-ordering parity;
     * current placement honors each region's existing list order.
     */
    @Suppress("UNUSED_PARAMETER")
    fun renderFromRegions(
        cleaned: Bitmap,
        original: Bitmap,
        regions: List<TextRegion>,
        renderConfig: RenderConfig = RenderConfig(),
        typeface: Typeface? = null,
        readingDirection: AidokuReadingDirection = AidokuReadingDirection.RIGHT_TO_LEFT,
    ): Bitmap {
        require(cleaned.width > 0 && cleaned.height > 0) {
            "Invalid cleaned bitmap dimensions ${cleaned.width}x${cleaned.height}"
        }
        require(original.width == cleaned.width && original.height == cleaned.height) {
            "Dimension mismatch: cleaned=${cleaned.width}x${cleaned.height}, original=${original.width}x${original.height}"
        }
        val activeFlags = BooleanArray(regions.size) { idx ->
            val region = regions[idx]
            !region.preserveOriginal && !region.translatedText.isNullOrBlank()
        }
        if (activeFlags.none { it }) {
            return copyWithDensity(cleaned)
        }

        val allBlocks = regions.mapIndexed { idx, region ->
            val base = textRegionToAidokuBlock(idx, region)
            if (activeFlags[idx]) {
                base.copy(translation = region.translatedText)
            } else {
                base.copy(role = AidokuRole.BACKGROUND, translation = null)
            }
        }

        return AnalysisRgb.acquire(original).use { origRgb ->
            val gray = AidokuGrayRaster.fromAnalysisRgb(origRgb)
            val interior = AidokuInterior.apply(
                blocks = allBlocks,
                raster = gray,
                pageWidth = original.width.toDouble(),
                pageHeight = original.height.toDouble(),
            )
            val styled = AidokuStyle.estimate(
                rgbSource = AidokuBitmapRgbSource(origRgb.bitmap),
                blocks = interior,
            )
            val activeBlocks = styled.filterIndexed { idx, _ -> activeFlags[idx] }
            paintStyledBlocks(
                cleaned = cleaned,
                origRgb = origRgb,
                blocks = activeBlocks,
                protectedRegions = regions,
                renderConfig = renderConfig,
                typeface = typeface,
            )
        }
    }

    /**
     * Renders pre-built [AidokuBlock]s through S9 layout and S10 painting onto a copy of [cleaned].
     * Kept `internal` because [AidokuBlock] is an internal engine type.
     */
    internal fun renderBlocks(
        cleaned: Bitmap,
        original: Bitmap,
        blocks: List<AidokuBlock>,
        protectedRegions: List<TextRegion>,
        renderConfig: RenderConfig = RenderConfig(),
        typeface: Typeface? = null,
    ): Bitmap {
        require(cleaned.width > 0 && cleaned.height > 0) {
            "Invalid cleaned bitmap dimensions ${cleaned.width}x${cleaned.height}"
        }
        require(original.width == cleaned.width && original.height == cleaned.height) {
            "Dimension mismatch: cleaned=${cleaned.width}x${cleaned.height}, original=${original.width}x${original.height}"
        }
        if (blocks.isEmpty()) {
            return copyWithDensity(cleaned)
        }
        return AnalysisRgb.acquire(original).use { origRgb ->
            paintStyledBlocks(
                cleaned = cleaned,
                origRgb = origRgb,
                blocks = blocks,
                protectedRegions = protectedRegions,
                renderConfig = renderConfig,
                typeface = typeface,
            )
        }
    }

    private fun paintStyledBlocks(
        cleaned: Bitmap,
        origRgb: AnalysisRgb,
        blocks: List<AidokuBlock>,
        protectedRegions: List<TextRegion>,
        renderConfig: RenderConfig,
        typeface: Typeface?,
    ): Bitmap {
        val measurer = AndroidAidokuTextMeasurer(typeface)
        val placed = AidokuLayout.place(
            blocks = blocks,
            pageWidth = cleaned.width.toDouble(),
            pageHeight = cleaned.height.toDouble(),
            measurer = measurer,
            rgbSource = AidokuBitmapRgbSource(origRgb.bitmap),
            renderConfig = renderConfig,
        )
        val protectedBounds = protectedRegionBounds(protectedRegions, cleaned.width, cleaned.height)
        val out = AidokuPainter.paintWithProtection(
            background = cleaned,
            blocks = blocks,
            placed = placed,
            protectedBounds = protectedBounds,
            measurer = measurer,
            baseTypeface = typeface,
            renderConfig = renderConfig,
            artRgbSource = AidokuBitmapRgbSource(origRgb.bitmap),
        ).first
        out.density = cleaned.density
        return out
    }

    private fun copyWithDensity(bitmap: Bitmap): Bitmap {
        val copy = requireNotNull(bitmap.copy(Bitmap.Config.ARGB_8888, true)) {
            "Could not copy bitmap for AidokuRenderer"
        }
        copy.density = bitmap.density
        return copy
    }
}
