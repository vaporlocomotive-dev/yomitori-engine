package li.joye.yakuyomi.engine

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.random.Random

class AidokuS6S10ParityTest {

    private class FixedMeasurer : AidokuTextMeasurer {
        override fun metrics(): AidokuFontMetrics = AidokuFontMetrics(ascent = 0.85, descent = 0.15)
        override fun spaceWidth(bold: Boolean): Double = 30.0
        override fun measureWidth(text: String, bold: Boolean): Double =
            textClusters(text).sumOf { cluster -> if (cluster == " ") 30.0 else 100.0 }

        override fun measureWidthAtSize(text: String, size: Double, bold: Boolean): Double =
            measureWidth(text, bold) * (size / AidokuTextMeasurer.REFERENCE_SIZE)

        override fun leadingCarets(text: String, clusters: List<String>, bold: Boolean): DoubleArray {
            val offsets = DoubleArray(clusters.size + 1)
            var acc = 0.0
            for (i in clusters.indices) {
                acc += if (clusters[i] == " ") 30.0 else 100.0
                offsets[i + 1] = acc
            }
            return offsets
        }
    }

    private fun makeBlock(
        id: Int,
        source: String,
        translation: String? = source,
        vertical: Boolean = false,
        rect: AidokuRect = AidokuRect(40.0, 40.0, 220.0, 220.0),
        balloon: AidokuRect? = rect,
    ): AidokuBlock = AidokuBlock(
        id = id,
        lines = listOf(AidokuLine(id, rect.corners(), rect, vertical, 0.99f, source, 0.99f)),
        bounds = rect,
        polygon = rect.corners(),
        vertical = vertical,
        readingOrder = id,
        sourceText = source,
        role = AidokuRole.DIALOGUE,
        translation = translation,
        balloon = balloon,
        detectedBalloon = balloon,
        style = AidokuBlockStyle(24.0, false, AidokuRGB.BLACK, null, 0.0),
    )

    @Test
    fun lineEndsForestDelegatesDirectlyToPipelineWeightsBin() {
        val binForest = checkNotNull(AidokuWeightFile.tables.lineEnds)
        val removalForest = checkNotNull(AidokuRemovalMask.sharedLineEndsForest)
        assertTrue(binForest === removalForest)

        val rng = Random(20261220)
        repeat(16) {
            val features = DoubleArray(45) { rng.nextDouble(-3.0, 3.0) }
            assertEquals(binForest.logit(features), removalForest.logit(features), 0.0)
        }
    }

    @Test
    fun predictAidokuErasedFlagsSkipsWhitespaceBrAndZeroWidthBlocks() {
        val balloonRect = AidokuRect(20.0, 20.0, 260.0, 260.0)
        val layout = listOf(
            AidokuLayoutRegion(AidokuLayoutKind.BALLOON, balloonRect, 0.95f),
            AidokuLayoutRegion(AidokuLayoutKind.TEXT, balloonRect, 0.95f),
        )
        val blocks = listOf(
            makeBlock(0, "   "),
            makeBlock(1, "<br/>"),
            makeBlock(2, "\u200B  \u200B"),
            makeBlock(3, "안녕하세요"),
        )
        val eligible = BooleanArray(blocks.size) { true }
        val predicted = AidokuPipelineSupport.predictAidokuErasedFlags(blocks, layout, eligible)
        assertFalse(predicted[0])
        assertFalse(predicted[1])
        assertFalse(predicted[2])
        assertTrue(predicted[3])
    }

    @Test
    fun bandedOverlapRangeAndLinearFeatheringPreserveBoundariesAndUnmaskedPixels() {
        assertEquals(48, AidokuPipelineSupport.BAND_OVERLAP_PX)
        assertEquals(0..1047, AidokuPipelineSupport.computeExpandedBandRange(0..999, 3000))
        assertEquals(952..2047, AidokuPipelineSupport.computeExpandedBandRange(1000..1999, 3000))
        assertEquals(1952..2999, AidokuPipelineSupport.computeExpandedBandRange(2000..2999, 3000))
        assertEquals(0..99, AidokuPipelineSupport.computeExpandedBandRange(10..80, 100, overlapPx = 50))
        assertTrue(AidokuPipelineSupport.computeExpandedBandRange(IntRange.EMPTY, 100).isEmpty())

        assertEquals(0.0, AidokuPipelineSupport.bandOverlapWeight(100, 100, 195), 0.0)
        assertEquals(1.0, AidokuPipelineSupport.bandOverlapWeight(195, 100, 195), 0.0)
        assertEquals(0.5, AidokuPipelineSupport.bandOverlapWeight(150, 100, 200), 1e-12)
        assertEquals(0.5, AidokuPipelineSupport.bandOverlapWeight(100, 100, 100), 0.0)

        val unmasked = 0x80336699.toInt()
        val dst0 = intArrayOf(unmasked, 0xFF000000.toInt(), 0x80102030.toInt())
        val src = intArrayOf(unmasked, 0xFFFFFFFF.toInt(), 0xFF90A0B0.toInt())

        val atZero = dst0.copyOf()
        AidokuPipelineSupport.blendBandOverlapRow(atZero, 0, src, 0, 3, 0.0)
        assertArrayEquals(dst0, atZero)

        val atOne = dst0.copyOf()
        AidokuPipelineSupport.blendBandOverlapRow(atOne, 0, src, 0, 3, 1.0)
        assertArrayEquals(src, atOne)

        val atHalf = dst0.copyOf()
        AidokuPipelineSupport.blendBandOverlapRow(atHalf, 0, src, 0, 3, 0.5)
        // Identical pixel keeps original alpha/RGB bit-for-bit.
        assertEquals(unmasked, atHalf[0])
        // (0 + 255) * 0.5 + 0.5 -> 128
        assertEquals(0xFF808080.toInt(), atHalf[1])
        // (0x80+0xFF)/2=191.5->192(0xC0), (0x10+0x90)/2=80(0x50), (0x20+0xA0)/2=96(0x60), (0x30+0xB0)/2=112(0x70)
        assertEquals(0xC0506070.toInt(), atHalf[2])
    }

    @Test
    fun emojiSurrogatePairsCountAsSingleGraphemeClusterInLayoutAndWrap() {
        // 3 lines of single surrogate-pair emoji ("💕" = 2 UTF-16 Chars, 1 grapheme cluster).
        // UTF-16 Char.count gives 6 (not < 6 => false); grapheme count gives 3 (< 6 => true).
        val stackedFit = AidokuLayoutFit(
            size = 20.0,
            lines = listOf("💕", "💕", "💕"),
            width = 20.0,
            height = 60.0,
            vertical = false,
        )
        assertTrue(AidokuLayout.isStacked(stackedFit))

        val unstackedFit = stackedFit.copy(lines = listOf("💕💕", "💕💕", "💕💕"))
        assertFalse(AidokuLayout.isStacked(unstackedFit))

        // With UTF-16 Char.count, "💕" had length 2 and suppressed fill; grapheme count is 1 < 2 so fill triggers.
        val measurer = FixedMeasurer()
        val text = AidokuMeasuredText.build("💕 가나다라", measurer, bold = false).copy(fill = true)
        val wrapped = text.wrap { 450.0 }
        assertTrue(wrapped.split)
        assertEquals(listOf("💕 가나", "다라"), wrapped.lines)
    }

    @Test
    fun layoutContextAndPlacementHonorVerticalOrientationWithoutAffectingAutoOrHorizontal() {
        val measurer = FixedMeasurer()
        val verticalCtx = AidokuLayoutContext(measurer, renderConfig = RenderConfig(orientation = TextOrientation.VERTICAL))
        assertTrue(verticalCtx.allowVerticalOption)
        assertTrue(verticalCtx.preferVertical)

        val autoCtx = AidokuLayoutContext(measurer, renderConfig = RenderConfig(orientation = TextOrientation.AUTO))
        assertTrue(autoCtx.allowVerticalOption)
        assertFalse(autoCtx.preferVertical)

        val horizontalCtx = AidokuLayoutContext(measurer, renderConfig = RenderConfig(orientation = TextOrientation.HORIZONTAL))
        assertFalse(horizontalCtx.allowVerticalOption)
        assertFalse(horizontalCtx.preferVertical)

        // Box where AUTO and HORIZONTAL pick horizontal (vertical = false, innerH < innerW * 3),
        // while VERTICAL prefers a valid vertical layout.
        val rect = AidokuRect(60.0, 60.0, 220.0, 220.0)
        val blk = makeBlock(
            id = 0,
            source = "こんにちは",
            translation = "안녕하세요",
            vertical = false,
            rect = rect,
            balloon = rect,
        )
        val placedVertical = AidokuLayout.place(
            listOf(blk),
            400.0,
            400.0,
            measurer,
            renderConfig = RenderConfig(orientation = TextOrientation.VERTICAL),
        ).single()
        val placedAuto = AidokuLayout.place(
            listOf(blk),
            400.0,
            400.0,
            measurer,
            renderConfig = RenderConfig(orientation = TextOrientation.AUTO),
        ).single()
        val placedHorizontal = AidokuLayout.place(
            listOf(blk),
            400.0,
            400.0,
            measurer,
            renderConfig = RenderConfig(orientation = TextOrientation.HORIZONTAL),
        ).single()
        assertTrue(placedVertical.vertical)
        assertFalse(placedAuto.vertical)
        assertFalse(placedHorizontal.vertical)
    }

    @Test
    fun aidokuRendererExposesExpectedRenderVersion() {
        assertNotNull(AidokuRenderer.RENDER_VERSION)
        assertEquals("v2-render-11", AidokuRenderer.RENDER_VERSION)
    }

    @Test
    fun dilateByteMaskInPlaceMatchesChebyshevReferenceAcrossSizesAndRadii() {
        val rng = Random(42)
        val cases = listOf(
            Triple(17, 13, 1),
            Triple(31, 23, 3),
            Triple(40, 28, 12),
            Triple(5, 3, 12),
        )
        for ((w, h, r) in cases) {
            val input = ByteArray(w * h) { if (rng.nextInt(37) == 0) 1 else 0 }
            // Ensure edge pixels are exercised explicitly.
            input[0] = 1
            input[w - 1] = 1
            input[(h - 1) * w] = 1
            input[w * h - 1] = 1
            val expected = ByteArray(w * h)
            for (y in 0 until h) {
                for (x in 0 until w) {
                    var hit = false
                    for (yy in maxOf(0, y - r)..minOf(h - 1, y + r)) {
                        for (xx in maxOf(0, x - r)..minOf(w - 1, x + r)) {
                            if (input[yy * w + xx].toInt() != 0) {
                                hit = true
                                break
                            }
                        }
                        if (hit) break
                    }
                    expected[y * w + x] = if (hit) 1 else 0
                }
            }
            val actual = input.copyOf()
            AidokuRemovalMask.dilateByteMask(actual, w, h, r)
            assertArrayEquals("Mismatch for w=$w h=$h r=$r", expected, actual)
        }
    }
}
