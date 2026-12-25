package li.joye.yakuyomi.engine

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class FlatBackgroundTest {
    @Test fun whiteBalloonWithMaskedStrokesUsesOriginalWhite() {
        val background = evidence(
            color = { _, _ -> rgb(255, 255, 255) },
            text = { x, y -> x in 30..65 && y in 30..65 && (x + y) % 4 == 0 },
        ).classify()
        assertNotNull(background)
        assertEquals(rgb(255, 255, 255), background!!.color)
        assertEquals(0f, background.channelStd, 0f)
        assertEquals(255f, background.meanLum, 0.001f)
    }

    @Test fun aFlatColoredBackgroundIsNotWhitewashed() {
        val color = rgb(184, 213, 226)
        assertEquals(color, evidence(color = { _, _ -> color }).classify()!!.color)
        val dark = rgb(23, 28, 31)
        assertEquals(dark, evidence(color = { _, _ -> dark }).classify()!!.color)
    }

    @Test fun sparseAntialiasOutlierDoesNotTintTheMedianFill() {
        val background = evidence(color = { x, y ->
            if (x == 40 && y == 40) rgb(200, 200, 200) else rgb(255, 255, 255)
        }).classify()
        assertNotNull(background)
        assertEquals(rgb(255, 255, 255), background!!.color)
        assertTrue(background.channelStd in 0.5f..1f)
    }

    @Test fun perChannelNoiseBoundaryAllowsTinyCompressionNoiseButRejectsTexture() {
        val accepted = evidence(color = { x, y ->
            val c = if ((x + y) % 2 == 0) 251 else 255
            rgb(c, c, c)
        }).classify()
        assertNotNull(accepted)
        assertEquals(2f, accepted!!.channelStd, 0.0001f)
        assertNull(evidence(color = { x, y ->
            val c = if ((x + y) % 2 == 0) 249 else 255
            rgb(c, c, c)
        }).classify())
    }

    @Test fun similarLuminanceChromaticTextureStillRejectsFlatFill() {
        // Both colors have luminance ~110.6, but the red/green channels vary substantially.
        assertNull(evidence(color = { x, y ->
            if ((x + y) % 2 == 0) rgb(80, 122, 130) else rgb(120, 102, 130)
        }).classify())
    }

    @Test fun aShallowGradientFailsSpatialAgreementEvenWithSmallOverallVariance() {
        assertNull(evidence(color = { x, _ ->
            val c = 248 + x * 4 / 95
            rgb(c, c, c)
        }).classify())
    }

    @Test fun oneWhiteCornerCannotClassifyAMostlyMaskedRegion() {
        assertNull(evidence(
            color = { _, _ -> rgb(255, 255, 255) },
            text = { x, y -> !(x < 30 && y < 30) },
        ).classify())
    }

    @Test fun denseGlyphsCanUseSubstantialDistributedWhiteEvidence() {
        // 80% interior text coverage is legitimate for dense Japanese glyphs. Every cell still
        // contains dozens of independent background samples, with an entirely supported collar.
        val background = evidence(
            color = { x, y -> if (denseText(x, y, 96, 5)) rgb(0, 0, 0) else rgb(255, 255, 255) },
            text = { x, y -> denseText(x, y, 96, 5) },
        ).classify()
        assertNotNull(background)
        assertEquals(rgb(255, 255, 255), background!!.color)
    }

    @Test fun nearSolidMaskDoesNotBecomeConfidentFromSparseWhitePinholes() {
        assertNull(evidence(
            color = { _, _ -> rgb(255, 255, 255) },
            text = { x, y -> denseText(x, y, 96, 20) },
        ).classify())
    }

    @Test fun denseSupportAlsoRequiresEnoughAbsoluteSamplesPerCell() {
        // Same 20% fraction as the accepted dense case, but too few pixels in each small cell.
        assertNull(evidence(
            width = 52,
            height = 52,
            color = { _, _ -> rgb(255, 255, 255) },
            text = { x, y -> denseText(x, y, 52, 5) },
        ).classify())
    }

    @Test fun everyInteriorCellNeedsItsOwnNonTextSupport() {
        assertNull(evidence(
            color = { _, _ -> rgb(255, 255, 255) },
            text = { x, y -> x in 26..47 && y in 26..47 },
        ).classify())
    }

    @Test fun allFourCollarsNeedNonTextEvidence() {
        assertNull(evidence(
            color = { _, _ -> rgb(255, 255, 255) },
            text = { _, y -> y < FlatBackgroundEvidence.COLLAR_PIXELS },
        ).classify())
    }

    @Test fun differentColoredCollarDoesNotTurnArtworkIntoAWhitePatch() {
        assertNull(evidence(color = { x, _ ->
            if (x < FlatBackgroundEvidence.COLLAR_PIXELS) rgb(245, 245, 245) else rgb(255, 255, 255)
        }).classify())
    }

    @Test fun tinyAndTransparentInputsAreInconclusive() {
        assertNull(evidence(8, 8, color = { _, _ -> rgb(255, 255, 255) }).classify())
        assertNull(evidence(color = { _, _ -> 0x00FFFFFF }).classify())
        assertNull(evidence(color = { _, _ -> 0xFEFFFFFF.toInt() }).classify())
    }

    @Test fun aFewUnmaskedInkPixelsRejectOtherwiseWhiteArt() {
        assertNull(evidence(color = { x, y ->
            if (x == 40 && y in 20..60) rgb(0, 0, 0) else rgb(255, 255, 255)
        }).classify())
    }

    @Test fun uncertainOverlapAndConflictingFlatColorsTakePrecedence() {
        val white = FlatBackground(rgb(255, 255, 255), 0f, 255f)
        val blue = FlatBackground(rgb(180, 210, 240), 0f, 204f)
        val candidates = listOf(
            FlatBackgroundCandidate(PixelBounds(0, 0, 100, 100), white),
            FlatBackgroundCandidate(PixelBounds(80, 20, 120, 80), null),
            FlatBackgroundCandidate(PixelBounds(30, 90, 70, 130), blue),
            FlatBackgroundCandidate(PixelBounds(5, 5, 20, 20), white),
            FlatBackgroundCandidate(PixelBounds(100, 100, 150, 150), null),
        )
        assertEquals(
            listOf(PixelBounds(80, 20, 100, 80), PixelBounds(30, 90, 70, 100)),
            flatBackgroundBlockers(0, candidates),
        )
        assertEquals(listOf(PixelBounds(30, 90, 70, 100)), flatBackgroundBlockers(2, candidates))
        assertTrue(flatBackgroundBlockers(3, candidates).isEmpty())
    }

    @Test fun halfOpenOverlapDoesNotClaimTheNeighboringPixel() {
        val bounds = PixelBounds(2, 3, 7, 9)
        assertTrue(bounds.containsPixel(2, 3))
        assertTrue(bounds.containsPixel(6, 8))
        assertEquals(false, bounds.containsPixel(7, 8))
        assertEquals(false, bounds.containsPixel(6, 9))
    }

    @Test fun observeRowMatchesObserveBitForBitAcrossDimensionsMasksAlphaAndCorners() {
        val dimensions = listOf(10 to 10, 40 to 41, 63 to 67, 96 to 96, 127 to 131, 211 to 199)
        val collar = FlatBackgroundEvidence.COLLAR_PIXELS
        for ((w, h) in dimensions) {
            val scenarios: List<Pair<(Int, Int) -> Int, (Int, Int) -> Boolean>> = listOf(
                // Clean flat white with dense masked glyphs
                Pair(
                    { x, y -> if (denseText(x, y, minOf(w, h), 5)) rgb(0, 0, 0) else rgb(255, 255, 255) },
                    { x, y -> denseText(x, y, minOf(w, h), 5) },
                ),
                // Small JPEG noise within flat tolerance
                Pair(
                    { x, y ->
                        val c = 252 + ((x * 7 + y * 13) % 4)
                        rgb(c, c - 1, c)
                    },
                    { x, y -> x in 10 until w - 10 && y in 10 until h - 10 && (x + y) % 3 == 0 },
                ),
                // Shallow gradient (must reject identically)
                Pair(
                    { x, _ ->
                        val c = 248 + x * 4 / maxOf(1, w - 1)
                        rgb(c, c, c)
                    },
                    { _, _ -> false },
                ),
                // Semi-transparent pixels mixed with opaque
                Pair(
                    { x, y -> if ((x + y) % 11 == 0) 0xFEFFFFFF.toInt() else rgb(240, 242, 244) },
                    { _, _ -> false },
                ),
                // Distinct pixels specifically inside all four collar x collar corners (H-01 parity)
                Pair(
                    { x, y ->
                        when {
                            x < collar && y < collar -> rgb(250, 251, 252)
                            x >= w - collar && y < collar -> rgb(253, 250, 251)
                            x < collar && y >= h - collar -> rgb(251, 253, 250)
                            x >= w - collar && y >= h - collar -> rgb(252, 252, 254)
                            else -> rgb(255, 255, 255)
                        }
                    },
                    { _, _ -> false },
                ),
            )
            for ((scenarioIdx, pair) in scenarios.withIndex()) {
                val (colorFn, textFn) = pair
                val byPixel = FlatBackgroundEvidence(w, h)
                val byRow = FlatBackgroundEvidence(w, h)
                val paddedOffset = 7
                val rowPixels = IntArray(paddedOffset + w)
                val rowText = IntArray(paddedOffset + w)
                for (y in 0 until h) {
                    for (x in 0 until w) {
                        val argb = colorFn(x, y)
                        val isText = textFn(x, y)
                        byPixel.observe(x, y, argb, isText)
                        rowPixels[paddedOffset + x] = argb
                        rowText[paddedOffset + x] = if (isText) 0xFFFFFFFF.toInt() else 0xFF000000.toInt()
                    }
                    byRow.observeRow(y, rowPixels, rowText, paddedOffset)
                }
                // Out-of-bounds rows must be no-ops.
                byRow.observeRow(-1, rowPixels, rowText, paddedOffset)
                byRow.observeRow(h, rowPixels, rowText, paddedOffset)
                val expected = byPixel.classify()
                val actual = byRow.classify()
                assertEquals("dim=${w}x$h scenario=$scenarioIdx", expected, actual)
                if (expected != null && actual != null) {
                    assertEquals(expected.color, actual.color)
                    assertEquals(expected.channelStd.toRawBits(), actual.channelStd.toRawBits())
                    assertEquals(expected.meanLum.toRawBits(), actual.meanLum.toRawBits())
                }
            }
        }
    }

    @Test fun observeRowIncludesAllFourCollarCornersInOverallVarianceAndRejection() {
        val w = 96
        val h = 96
        val collar = FlatBackgroundEvidence.COLLAR_PIXELS
        val byPixel = FlatBackgroundEvidence(w, h)
        val byRow = FlatBackgroundEvidence(w, h)
        val pixels = IntArray(w * h) { idx ->
            val x = idx % w
            val y = idx / w
            val inCorner = (x < collar || x >= w - collar) && (y < collar || y >= h - collar)
            // Dark pixels strictly in the 4 collar corners must still raise overall std and reject flat fill.
            if (inCorner) rgb(0, 0, 0) else rgb(255, 255, 255)
        }
        val text = IntArray(w * h) { 0xFF000000.toInt() }
        for (y in 0 until h) {
            for (x in 0 until w) {
                byPixel.observe(x, y, pixels[y * w + x], false)
            }
            byRow.observeRow(y, pixels, text, y * w)
        }
        assertNull(byPixel.classify())
        assertNull(byRow.classify())
    }

    @Test fun contourMoatTier2AcceptsBorderedWhiteOvalWhereRectangularEvidenceFails() {
        val w = 120
        val h = 120
        val strokes = IntArray(w * h) { 0xFF000000.toInt() }
        val page = IntArray(w * h) { idx ->
            val x = idx % w
            val y = idx / w
            val inOuterFrame = x < 35 || x > 84 || y < 25 || y > 94
            val onNearWall = x == 43 && y in 45..75 // 5px from leftmost stroke x=48
            when {
                inOuterFrame || onNearWall -> rgb(0, 0, 0)
                x == 44 && y in 45..75 -> rgb(180, 180, 180) // monochrome AA next to wall
                else -> rgb(255, 255, 255)
            }
        }
        for (y in 40..79) {
            for (x in listOf(48, 49, 50, 58, 59, 60, 68, 69, 70)) {
                strokes[y * w + x] = 0xFFFFFFFF.toInt()
                page[y * w + x] = rgb(0, 0, 0)
            }
        }
        val rectangular = FlatBackgroundEvidence(w, h).apply {
            for (y in 0 until h) observeRow(y, page, strokes, y * w)
        }.classify()
        assertNull("Rectangular collar pokes into dark outer frame and wall", rectangular)

        val moat = classifyContourMoatFlatBackground(
            pageArgb = page,
            allTextMask = strokes,
            regionStrokeMask = strokes,
            roiWidth = w,
            roiHeight = h,
            roiPageLeft = 0,
            roiPageTop = 0,
            pageWidth = w,
            pageHeight = h,
            coreLeft = 44,
            coreTop = 36,
            coreRight = 76,
            coreBottom = 84,
        )
        assertNotNull(moat)
        assertTrue(moat!!.preserveDarkBorderAtOuterHalo)
        assertEquals(rgb(255, 255, 255), moat.background.color)
        assertEquals(0f, moat.background.channelStd, 0.001f)
        assertEquals(255f, moat.background.meanLum, 0.001f)
    }

    @Test fun contourMoatTier1AcceptsFlatColoredBubbleWithStrokeAntialiasFringes() {
        val w = 120
        val h = 120
        val fill = rgb(210, 232, 245)
        val strokes = IntArray(w * h) { 0xFF000000.toInt() }
        val page = IntArray(w * h) { fill }
        for (y in 40..79) {
            for (x in listOf(48, 49, 50, 58, 59, 60, 68, 69, 70)) {
                strokes[y * w + x] = 0xFFFFFFFF.toInt()
                page[y * w + x] = rgb(10, 10, 10)
            }
            // 1px unmasked anti-alias fringe around strokes stays inside inner radius=3.
            for (x in listOf(47, 51, 57, 61, 67, 71)) {
                page[y * w + x] = rgb(120, 130, 140)
            }
        }
        val moat = classifyContourMoatFlatBackground(
            pageArgb = page,
            allTextMask = strokes,
            regionStrokeMask = strokes,
            roiWidth = w,
            roiHeight = h,
            roiPageLeft = 0,
            roiPageTop = 0,
            pageWidth = w,
            pageHeight = h,
            coreLeft = 44,
            coreTop = 36,
            coreRight = 76,
            coreBottom = 84,
        )
        assertNotNull(moat)
        assertFalse(moat!!.preserveDarkBorderAtOuterHalo)
        assertEquals(fill, moat.background.color)
        assertEquals(0f, moat.background.channelStd, 0.001f)
    }

    @Test fun contourMoatRejectsChromaticArtTextureGradientScreentoneSolidCoreEdgeAndAlpha() {
        val w = 120
        val h = 120
        fun baseStrokes(): IntArray = IntArray(w * h) { 0xFF000000.toInt() }.apply {
            for (y in 40..79) {
                for (x in listOf(48, 49, 50, 58, 59, 60, 68, 69, 70)) {
                    this[y * w + x] = 0xFFFFFFFF.toInt()
                }
            }
        }
        fun classify(
            page: IntArray,
            allMask: IntArray = baseStrokes(),
            regionMask: IntArray = allMask,
            roiLeft: Int = 0,
            roiTop: Int = 0,
            pageW: Int = w,
            pageH: Int = h,
        ) = classifyContourMoatFlatBackground(
            pageArgb = page,
            allTextMask = allMask,
            regionStrokeMask = regionMask,
            roiWidth = w,
            roiHeight = h,
            roiPageLeft = roiLeft,
            roiPageTop = roiTop,
            pageWidth = pageW,
            pageHeight = pageH,
            coreLeft = 44,
            coreTop = 36,
            coreRight = 76,
            coreBottom = 84,
        )

        // Single bright chromatic outlier pixel inside moat rejects Tier 2.
        val chromatic = IntArray(w * h) { rgb(255, 255, 255) }
        for (y in 45..75) chromatic[y * w + 43] = rgb(0, 0, 0)
        chromatic[60 * w + 43] = rgb(210, 40, 40)
        assertNull(classify(chromatic))

        // Saturated dark chromatic pixel inside moat (max=110, chroma=70) still rejects Tier 2.
        val saturatedDark = IntArray(w * h) { rgb(255, 255, 255) }
        for (y in 45..75) saturatedDark[y * w + 43] = rgb(0, 0, 0)
        saturatedDark[60 * w + 43] = rgb(110, 40, 40)
        assertNull(classify(saturatedDark))

        // Mild JPEG/AA tint on the dark balloon border (max=98 < 112, chroma=20 <= 32) is tolerated in Tier 2.
        val darkBorderTint = IntArray(w * h) { rgb(255, 255, 255) }
        for (y in 45..75) darkBorderTint[y * w + 43] = rgb(0, 0, 0)
        darkBorderTint[60 * w + 43] = rgb(78, 85, 98)
        val acceptedTint = classify(darkBorderTint)
        assertNotNull(acceptedTint)
        assertTrue(acceptedTint!!.preserveDarkBorderAtOuterHalo)
        assertEquals(rgb(255, 255, 255), acceptedTint.background.color)

        // Shallow gradient across the moat fails spatial agreement and std checks.
        val gradient = IntArray(w * h) { idx ->
            val x = idx % w
            val c = (230 + (x - 40).coerceIn(0, 25)).coerceIn(0, 255)
            rgb(c, c, c)
        }
        assertNull(classify(gradient))

        // Monochrome screentone pattern (25% halftone dot coverage) inside moat fails both tiers.
        val screentone = IntArray(w * h) { idx ->
            val x = idx % w
            val y = idx / w
            if ((x % 2 == 0) && (y % 2 == 0)) rgb(60, 60, 60) else rgb(255, 255, 255)
        }
        assertNull(classify(screentone))

        // Colored texture inside moat fails both tiers.
        val coloredTexture = IntArray(w * h) { idx ->
            val x = idx % w
            val y = idx / w
            if ((x + y) % 2 == 0) rgb(180, 200, 220) else rgb(220, 180, 200)
        }
        assertNull(classify(coloredTexture))

        // Near-solid masked core fails interior support guard even on pure white.
        val white = IntArray(w * h) { rgb(255, 255, 255) }
        val solidCore = IntArray(w * h) { 0xFF000000.toInt() }.apply {
            for (y in 36 until 84) {
                for (x in 44 until 76) {
                    this[y * w + x] = 0xFFFFFFFF.toInt()
                }
            }
        }
        assertNull(classify(white, allMask = solidCore, regionMask = solidCore))

        // Strokes clipped within CONTOUR_MOAT_OUTER_RADIUS of page edge fail closed.
        val edgeStrokes = IntArray(w * h) { 0xFF000000.toInt() }.apply {
            for (y in 40..79) {
                for (x in listOf(3, 4, 5, 14, 15, 16)) {
                    this[y * w + x] = 0xFFFFFFFF.toInt()
                }
            }
        }
        assertNull(
            classifyContourMoatFlatBackground(
                pageArgb = white,
                allTextMask = edgeStrokes,
                regionStrokeMask = edgeStrokes,
                roiWidth = w,
                roiHeight = h,
                roiPageLeft = 0,
                roiPageTop = 0,
                pageWidth = w,
                pageHeight = h,
                coreLeft = 2,
                coreTop = 36,
                coreRight = 24,
                coreBottom = 84,
            ),
        )

        // Non-opaque original pixel inside outer dilation fails closed.
        val semiTransparent = IntArray(w * h) { rgb(255, 255, 255) }
        semiTransparent[50 * w + 49] = 0xFEFFFFFF.toInt()
        assertNull(classify(semiTransparent))
    }

    @Test fun contourMoatTier2WithOnlyBrightAntialiasOutliersDoesNotPreserveNonexistentDarkBorder() {
        val w = 120
        val h = 120
        val strokes = IntArray(w * h) { 0xFF000000.toInt() }
        val page = IntArray(w * h) { rgb(255, 255, 255) }
        for (y in 40..79) {
            for (x in listOf(48, 49, 50, 58, 59, 60, 68, 69, 70)) {
                strokes[y * w + x] = 0xFFFFFFFF.toInt()
                page[y * w + x] = rgb(0, 0, 0)
            }
        }
        // Monochrome light-gray AA halo pixels (lum 232 >= 140) at 4..5px from strokes drop nearFraction below Tier 1
        // while staying well within Tier 2, with zero dark border pixels anywhere in the moat.
        for (y in 45..75) {
            page[y * w + 43] = rgb(232, 232, 232)
            page[y * w + 44] = rgb(232, 232, 232)
        }
        val moat = classifyContourMoatFlatBackground(
            pageArgb = page,
            allTextMask = strokes,
            regionStrokeMask = strokes,
            roiWidth = w,
            roiHeight = h,
            roiPageLeft = 0,
            roiPageTop = 0,
            pageWidth = w,
            pageHeight = h,
            coreLeft = 44,
            coreTop = 36,
            coreRight = 76,
            coreBottom = 84,
        )
        assertNotNull(moat)
        assertEquals(rgb(255, 255, 255), moat!!.background.color)
        assertFalse(moat.preserveDarkBorderAtOuterHalo)
    }

    @Test fun dilatedMaskEvidenceAcceptsUniformWhiteBubbleWhenTightMaskMissesIsolatedStrokeButStillRejectsWall() {
        val w = 120
        val h = 120
        val page = IntArray(w * h) { rgb(255, 255, 255) }
        val tight = IntArray(w * h) { 0xFF000000.toInt() }
        for (y in 44..72) {
            for (x in 44..75) {
                if (x % 4 == 0) {
                    page[y * w + x] = rgb(0, 0, 0)
                    tight[y * w + x] = 0xFFFFFFFF.toInt()
                }
            }
        }
        // Isolated bottom bar missed by tight segmentation, covered once dilated by radius=6.
        for (y in 74..75) {
            for (x in 48..70) {
                page[y * w + x] = rgb(0, 0, 0)
            }
        }
        val dilated = tight.copyOf()
        dilateBinaryMask(dilated, w, h, 6)

        val tightEvidence = FlatBackgroundEvidence(w, h).apply {
            for (y in 0 until h) observeRow(y, page, tight, y * w)
        }.classify()
        assertNull("Unsegmented black stroke inside white bubble rejects tight evidence", tightEvidence)

        val dilatedEvidence = FlatBackgroundEvidence(w, h).apply {
            for (y in 0 until h) observeRow(y, page, dilated, y * w)
        }.classify()
        assertNotNull(dilatedEvidence)
        assertEquals(rgb(255, 255, 255), dilatedEvidence!!.color)

        // Adding a dark bubble wall along the outer collar (x = 1) must still reject.
        val walled = page.copyOf()
        for (y in 0 until h) walled[y * w + 1] = rgb(0, 0, 0)
        val walledEvidence = FlatBackgroundEvidence(w, h).apply {
            for (y in 0 until h) observeRow(y, walled, dilated, y * w)
        }.classify()
        assertNull("Dark bubble wall in collar must still fail closed", walledEvidence)
    }

    private fun evidence(
        width: Int = 96,
        height: Int = 96,
        color: (Int, Int) -> Int,
        text: (Int, Int) -> Boolean = { _, _ -> false },
    ): FlatBackgroundEvidence = FlatBackgroundEvidence(width, height).apply {
        for (y in 0 until height) for (x in 0 until width) observe(x, y, color(x, y), text(x, y))
    }

    private fun rgb(r: Int, g: Int, b: Int): Int = (255 shl 24) or (r shl 16) or (g shl 8) or b

    private fun denseText(x: Int, y: Int, size: Int, period: Int): Boolean {
        val collar = FlatBackgroundEvidence.COLLAR_PIXELS
        return x >= collar && x < size - collar && y >= collar && y < size - collar && (x + y) % period != 0
    }
}
