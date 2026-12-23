package li.joye.yakuyomi.engine

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class AidokuRound3HardeningTest {

    private fun block(id: Int, rect: AidokuRect, role: AidokuRole = AidokuRole.DIALOGUE): AidokuBlock =
        AidokuBlock(
            id = id,
            lines = listOf(AidokuLine(id, rect.corners(), rect, false, 0.99f, "text$id", 0.99f)),
            bounds = rect,
            polygon = rect.corners(),
            vertical = false,
            readingOrder = id,
            sourceText = "text$id",
            role = role,
        )

    @Test
    fun computeSpareBoxesMatchesLegacySpareAndPreservesDilatedParity() {
        val w = 80
        val h = 80
        val erased = listOf(block(0, AidokuRect(10.0, 10.0, 70.0, 70.0)))
        val kept = listOf(block(1, AidokuRect(30.0, 30.0, 42.0, 42.0)))

        val initial = ByteArray(w * h)
        for (y in 18 until 62) {
            for (x in 18 until 62) {
                initial[y * w + x] = 1
            }
        }

        // Reference two-buffer behavior: copy before spare, dilate copy, spare both.
        val refTight = initial.copyOf()
        val refDilated = initial.copyOf()
        AidokuRemovalMask.dilateByteMask(refDilated, w, h, 6)
        AidokuRemovalMask.spare(refDilated, w, h, kept = kept, erased = erased)
        AidokuRemovalMask.spare(refTight, w, h, kept = kept, erased = erased)

        // Single-buffer behavior: compute spareBoxes once, read tight pixels with spareBoxes masked,
        // then dilate in-place and clear spareBoxes.
        val spareBoxes = AidokuRemovalMask.computeSpareBoxes(w, h, kept = kept, erased = erased)
        assertEquals(1, spareBoxes.size)
        val box = spareBoxes.single()
        assertEquals(28, box[0])
        assertEquals(28, box[1])
        assertEquals(44, box[2])
        assertEquals(44, box[3])

        val singleTight = ByteArray(w * h) { idx ->
            val x = idx % w
            val y = idx / w
            val inSpare = x in box[0] until box[2] && y in box[1] until box[3]
            if (inSpare) 0 else initial[idx]
        }
        assertArrayEquals("tight mask must be bit-identical", refTight, singleTight)

        val singleDilated = initial.copyOf()
        AidokuRemovalMask.dilateByteMask(singleDilated, w, h, 6)
        AidokuRemovalMask.spare(singleDilated, w, h, kept = kept, erased = erased)
        assertArrayEquals("dilated mask must be bit-identical", refDilated, singleDilated)

        // Kept interior must be zeroed in both tight and dilated masks.
        assertEquals(0.toByte(), singleTight[36 * w + 36])
        assertEquals(0.toByte(), singleDilated[36 * w + 36])
        // Exterior dilated ring around the erased square must remain set.
        assertEquals(1.toByte(), singleDilated[14 * w + 20])
        assertTrue(singleDilated.count { it.toInt() != 0 } > singleTight.count { it.toInt() != 0 })
    }

    @Test
    fun computeSpareBoxesIgnoresNonOversizedOrNonIntersectingKeptLines() {
        val erased = listOf(block(0, AidokuRect(10.0, 10.0, 30.0, 30.0)))
        val keptTooBig = listOf(block(1, AidokuRect(12.0, 12.0, 28.0, 28.0))) // erased/kept < 4x
        val keptDisjoint = listOf(block(2, AidokuRect(50.0, 50.0, 55.0, 55.0)))

        assertTrue(AidokuRemovalMask.computeSpareBoxes(80, 80, keptTooBig, erased).isEmpty())
        assertTrue(AidokuRemovalMask.computeSpareBoxes(80, 80, keptDisjoint, erased).isEmpty())
        assertTrue(AidokuRemovalMask.computeSpareBoxes(80, 80, emptyList(), erased).isEmpty())
        assertTrue(AidokuRemovalMask.computeSpareBoxes(80, 80, keptTooBig, emptyList()).isEmpty())
    }

    @Test
    fun imageInstructionsOmitRoleClassificationWhenFiltersDisabled() {
        val noRole = AidokuTranslationProtocol.buildInstructions(
            sourceLanguage = "Japanese",
            targetLanguage = "Korean",
            translatesPageLettering = false,
            hasImage = true,
            filtersSFX = false,
            filtersBackground = false,
            collectsTerms = true,
            hasGlossary = true,
        )
        assertTrue(noRole.contains("correct OCR errors in source and translate it"))
        assertTrue(!noRole.contains("then set each ID's type"))
        assertTrue(noRole.contains("Item keys only id,text"))

        val withRole = AidokuTranslationProtocol.buildInstructions(
            sourceLanguage = "Japanese",
            targetLanguage = "Korean",
            translatesPageLettering = true,
            hasImage = true,
            filtersSFX = true,
            filtersBackground = true,
            collectsTerms = false,
            hasGlossary = false,
        )
        assertTrue(withRole.contains("then set each ID's type"))
        assertTrue(withRole.contains("Item keys only id,text,type"))
    }

    @Test
    fun autoSourceLanguageUsesMangaPagePreambleForTextOnlyAndResumedPages() {
        val seg = listOf(AidokuSegmentInput("v2-block-0", "こんにちは", doubleArrayOf(0.1, 0.1, 0.2, 0.2)))
        for (src in listOf("", "auto", "AUTO")) {
            val textOnly = AidokuTranslationProtocol.buildRequestJson(
                model = "gpt-test",
                provider = "custom",
                apiProtocol = "chat_completions",
                sourceLanguage = src,
                targetLanguage = "Korean",
                segments = seg,
                temperature = 0.3,
                thinking = false,
                samplingSeed = 0,
                imageBase64Jpeg = null,
                filtersSFX = true,
                filtersBackground = true,
            )
            assertTrue("text-only auto source should use manga page lettering preamble", textOnly.contains("lettering of one manga page"))
            assertTrue("text-only auto source must not use metadata preamble", !textOnly.contains("short manga metadata"))

            val resumedWithImage = AidokuTranslationProtocol.buildRequestJson(
                model = "gpt-test",
                provider = "custom",
                apiProtocol = "chat_completions",
                sourceLanguage = src,
                targetLanguage = "Korean",
                segments = seg,
                temperature = 0.3,
                thinking = false,
                samplingSeed = 0,
                imageBase64Jpeg = "AAAA",
                filtersSFX = false,
                filtersBackground = false,
            )
            assertTrue("resumed auto source should use manga page lettering preamble", resumedWithImage.contains("lettering of one manga page"))
            assertTrue("resumed auto source must not use metadata preamble", !resumedWithImage.contains("short manga metadata"))
            assertTrue("resumed auto source with image must omit role instruction", !resumedWithImage.contains("then set each ID's type"))
        }
    }
}
