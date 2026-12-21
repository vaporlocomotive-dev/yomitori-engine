package li.joye.yakuyomi.engine

import kotlin.random.Random
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test

class AidokuPipelineStagesTest {

    private fun makeLine(
        id: Int,
        x0: Double,
        y0: Double,
        x1: Double,
        y1: Double,
        text: String = "",
        confidence: Float = 0.95f,
        detectionScore: Float = 0.92f,
        vertical: Boolean = (y1 - y0) >= (x1 - x0),
    ): AidokuLine {
        val rect = AidokuRect(x0, y0, x1, y1)
        return AidokuLine(
            id = id,
            polygon = rect.corners(),
            bounds = rect,
            vertical = vertical,
            detectionScore = detectionScore,
            text = text,
            confidence = confidence,
        )
    }

    @Test
    fun allBundledAidokuV2ResourcesLoadAndMatchExpectedFeatureCounts() {
        val dict = AidokuResources.ppocrv6Dictionary
        assertEquals(19_054, dict.size)
        assertEquals("!", dict.first())
        assertEquals(" ", dict.last())

        val join = AidokuLineAssembly.sharedModel
        assertNotNull(join)
        assertEquals(22, join!!.features.size)

        val keep = AidokuLineKeep.sharedModel
        assertNotNull(keep)
        assertEquals(34, keep!!.features.size)

        val boxes = AidokuLineBoxes.sharedModel
        assertNotNull(boxes)
        assertEquals(2, boxes!!.constants.thresholds.size)

        val grp = AidokuParagraphGrouping.sharedModel
        assertNotNull(grp)
        assertEquals(7, grp!!.features.size)

        val lineEndsForest = AidokuRemovalMask.sharedLineEndsForest
        assertNotNull(lineEndsForest)
        val lineEndClassifier = AidokuRemovalMask.sharedLineEndClassifier
        assertNotNull(lineEndClassifier)
        assertEquals(45, lineEndClassifier!!.features)
    }

    @Test
    fun lineAssemblyMergesBrokenColumnFragmentsInsideBalloon() {
        val balloon = AidokuLayoutRegion(
            kind = AidokuLayoutKind.BALLOON,
            bounds = AidokuRect(80.0, 80.0, 220.0, 420.0),
            score = 0.92f,
        )
        val textReg = AidokuLayoutRegion(
            kind = AidokuLayoutKind.TEXT,
            bounds = AidokuRect(125.0, 100.0, 165.0, 390.0),
            score = 0.90f,
        )
        // Two fragments of a single vertical column broken by a tiny 6px gap.
        val topFrag = makeLine(0, 130.0, 105.0, 160.0, 235.0, vertical = true)
        val botFrag = makeLine(1, 131.0, 241.0, 160.0, 380.0, vertical = true)
        // A separate column far to the left in another balloon.
        val otherCol = makeLine(2, 320.0, 110.0, 350.0, 360.0, vertical = true)

        val assembled = AidokuLineAssembly.assemble(
            lines = listOf(topFrag, botFrag, otherCol),
            layout = listOf(balloon, textReg),
        )
        assertEquals(2, assembled.size)
        assertEquals(105.0, assembled[0].bounds.minY, 1e-3)
        assertEquals(380.0, assembled[0].bounds.maxY, 1e-3)
        assertEquals(320.0, assembled[1].bounds.minX, 1e-3)
    }

    @Test
    fun ppocrRecognizerPlanAndDecodeTop4FollowOneBasedDictionaryAndFirstEmissionConfidence() {
        // Vertical 30x240 text line -> rotatedCCW = true, padded 5% of short side (1.5px).
        val plan = AidokuPpocrRecognizer.plan(
            listOf(Pt(100f, 50f), Pt(130f, 50f), Pt(130f, 290f), Pt(100f, 290f)),
        )
        assertNotNull(plan)
        assertTrue(plan!!.rotatedCounterClockwise)
        assertTrue(plan.bucketWidth >= 32)
        assertEquals((plan.bucketWidth + 3) / 8, plan.timeSteps)

        // 1-based dictionary: 0 = blank, 1 = "あ", 2 = "い".
        val dict = listOf("あ", "い")
        val timeSteps = 5
        val topIds = intArrayOf(
            0, 0, 0, 0, // step 0: blank
            1, 2, 0, 0, // step 1: "あ" (first emission 0.80)
            1, 2, 0, 0, // step 2: repeated "あ" (0.40 -> ignored by first-emission confidence!)
            0, 0, 0, 0, // step 3: blank
            2, 1, 0, 0, // step 4: "い" (0.90)
        )
        val topProbs = floatArrayOf(
            0.99f, 0.01f, 0f, 0f,
            0.80f, 0.15f, 0f, 0f,
            0.40f, 0.50f, 0f, 0f,
            0.98f, 0.02f, 0f, 0f,
            0.90f, 0.05f, 0f, 0f,
        )
        val decoded = AidokuPpocrRecognizer.decodeTop4(topIds, topProbs, timeSteps, dict)
        assertEquals("あい", decoded.text)
        assertEquals(0.85, decoded.confidence, 1e-5)
    }

    @Test
    fun paragraphGroupingAttachesIntercolumnRubyAndOrdersPanelsRightToLeft() {
        // Right panel [260..480, 20..380] and Left panel [20..230, 20..380] separated by a white gutter [231..259].
        val gw = 500
        val gh = 400
        val pixels = ByteArray(gw * gh) { 0xFF.toByte() }
        fun drawFrameBorder(x0: Int, y0: Int, x1: Int, y1: Int) {
            for (y in y0 until y1) {
                for (x in x0 until x1) {
                    if (x - x0 < 4 || x1 - 1 - x < 4 || y - y0 < 4 || y1 - 1 - y < 4) {
                        pixels[y * gw + x] = 20
                    }
                }
            }
        }
        drawFrameBorder(20, 20, 230, 380)
        drawFrameBorder(260, 20, 480, 380)
        val gray = AidokuGrayRaster(pixels, gw, gh)

        // Right panel: one kanji host column + an intercolumn kana ruby rail just to its right.
        val rightHost = makeLine(0, 340.0, 80.0, 370.0, 260.0, text = "約束の場所", confidence = 0.97f)
        val rightRuby = makeLine(1, 372.0, 85.0, 386.0, 145.0, text = "やくそく", confidence = 0.90f)
        // Left panel: slightly higher top Y (y0 = 60 < 80), which naive top-to-bottom without gutter splitting would put first!
        val leftCol = makeLine(2, 100.0, 60.0, 130.0, 240.0, text = "待っていたよ", confidence = 0.98f)

        val blocks = AidokuGrouping.group(
            lines = listOf(leftCol, rightHost, rightRuby),
            layout = emptyList(),
            pageWidth = 500.0,
            pageHeight = 400.0,
            raster = gray,
            direction = AidokuReadingDirection.RIGHT_TO_LEFT,
        )
        assertEquals(2, blocks.size)
        // Right panel comes first despite starting 20px lower, and ruby furigana is excluded from sourceText but kept in readingLines!
        assertEquals("約束の場所", blocks[0].sourceText)
        assertEquals(1, blocks[0].readingLines.size)
        assertEquals("やくそく", blocks[0].readingLines[0].text)
        assertEquals("待っていたよ", blocks[1].sourceText)
    }

    @Test
    fun roleFilterClassifiesSfxFragmentsAndRescuesBalloonSpeech() {
        val sfxLayout = AidokuLayoutRegion(
            kind = AidokuLayoutKind.SFX,
            bounds = AidokuRect(50.0, 50.0, 200.0, 200.0),
            score = 0.92f,
        )
        val sfxLine = makeLine(0, 70.0, 70.0, 120.0, 180.0, text = "ドゴォォォ", confidence = 0.88f)
        val sfxBlock = AidokuBlock(
            id = 0,
            lines = listOf(sfxLine),
            bounds = sfxLine.bounds,
            polygon = sfxLine.polygon,
            vertical = true,
            readingOrder = 0,
            sourceText = "ドゴォォォ",
        )
        val classifiedSfx = AidokuRoleFilter.classify(listOf(sfxBlock), listOf(sfxLayout)).single()
        assertEquals(AidokuRole.SFX, classifiedSfx.role)
        assertTrue(AidokuRoleFilter.keepsSource(classifiedSfx))

        // Inside a strong balloon with no SFX layout overlap -> rescued back to DIALOGUE!
        val balloonLayout = AidokuLayoutRegion(
            kind = AidokuLayoutKind.BALLOON,
            bounds = AidokuRect(300.0, 50.0, 460.0, 260.0),
            score = 0.95f,
        )
        val speechLine = makeLine(1, 350.0, 80.0, 380.0, 220.0, text = "えっ", confidence = 0.95f)
        val misflaggedSpeech = AidokuBlock(
            id = 1,
            lines = listOf(speechLine),
            bounds = speechLine.bounds,
            polygon = speechLine.polygon,
            vertical = true,
            readingOrder = 1,
            sourceText = "えっ",
            role = AidokuRole.SFX,
            translation = "어?",
            balloon = balloonLayout.bounds,
            detectedBalloon = balloonLayout.bounds,
        )
        val rescued = AidokuRoleFilter.rescuingSpeech(listOf(misflaggedSpeech), listOf(balloonLayout)).single()
        assertEquals(AidokuRole.DIALOGUE, rescued.role)
        assertFalse(AidokuRoleFilter.keepsSource(rescued))

        // Short low-confidence noise outside any balloon -> fragment (BACKGROUND).
        val noiseLine = makeLine(2, 10.0, 10.0, 26.0, 34.0, text = "ァ", confidence = 0.42f)
        val noiseBlock = AidokuBlock(
            id = 2,
            lines = listOf(noiseLine),
            bounds = noiseLine.bounds,
            polygon = noiseLine.polygon,
            vertical = true,
            readingOrder = 2,
            sourceText = "ァ",
        )
        assertTrue(AidokuRoleFilter.isFragment(noiseBlock, emptyList()))
    }

    @Test
    fun removalMaskSparesKeptLineInsideOversizedErasedNarrationLine() {
        val w = 200
        val h = 100
        val mask = ByteArray(w * h) { 0xFF.toByte() }
        val bigLine = makeLine(0, 10.0, 10.0, 190.0, 90.0, text = "大きなナレーション", vertical = false)
        val erasedBlock = AidokuBlock(
            id = 0,
            lines = listOf(bigLine),
            bounds = bigLine.bounds,
            polygon = bigLine.polygon,
            vertical = false,
            readingOrder = 0,
            sourceText = bigLine.text,
        )
        val smallKeptLine = makeLine(1, 40.0, 30.0, 70.0, 45.0, text = "NO.1", vertical = false)
        val keptBlock = AidokuBlock(
            id = 1,
            lines = listOf(smallKeptLine),
            bounds = smallKeptLine.bounds,
            polygon = smallKeptLine.polygon,
            vertical = false,
            readingOrder = 1,
            sourceText = smallKeptLine.text,
            role = AidokuRole.BACKGROUND,
        )
        AidokuRemovalMask.spare(mask, w, h, kept = listOf(keptBlock), erased = listOf(erasedBlock))
        assertEquals(0, mask[35 * w + 50].toInt() and 0xFF)
        assertEquals(255, mask[20 * w + 150].toInt() and 0xFF)
    }

    @Test
    fun dilateByteMaskFastVerticalPassMatchesNaiveReferenceAcrossRadii() {
        fun naiveDilate(src: ByteArray, w: Int, h: Int, r: Int): ByteArray {
            val out = ByteArray(w * h)
            for (y in 0 until h) {
                for (x in 0 until w) {
                    var hit: Byte = 0
                    val y0 = maxOf(0, y - r)
                    val y1 = minOf(h - 1, y + r)
                    val x0 = maxOf(0, x - r)
                    val x1 = minOf(w - 1, x + r)
                    loop@ for (yy in y0..y1) {
                        for (xx in x0..x1) {
                            if (src[yy * w + xx].toInt() != 0) {
                                hit = 1
                                break@loop
                            }
                        }
                    }
                    out[y * w + x] = hit
                }
            }
            return out
        }

        val rng = Random(20261213)
        for ((w, h) in listOf(1 to 1, 7 to 5, 37 to 29, 64 to 48)) {
            for (r in listOf(0, 1, 2, 3, 6, 12)) {
                val input = ByteArray(w * h) { if (rng.nextInt(17) == 0) 1 else 0 }
                // Pin corners & edges on sparse mask to catch boundary conditions.
                input[0] = 1
                input[w * h - 1] = 1
                val expected = naiveDilate(input, w, h, r)
                val actual = input.copyOf()
                AidokuRemovalMask.dilateByteMask(actual, w, h, r)
                assertArrayEquals("Mismatch for ${w}x$h radius=$r", expected, actual)
            }
        }
    }

    @Test
    fun pruneDisconnectedOutsideSeedRemovesBorderSpecksWhileKeepingConnectedStrokesAndRuby() {
        val w = 32
        val h = 32
        val seed = ByteArray(w * h)
        // Host glyph column seed x=8..14, y=6..24 and ruby seed x=18..22, y=8..18.
        for (y in 6..24) for (x in 8..14) seed[y * w + x] = 1
        for (y in 8..18) for (x in 18..22) seed[y * w + x] = 1

        val mask = ByteArray(w * h)
        // Host stroke extending slightly right of seed (x=10..17, y=10..12) + ruby stroke in seed.
        for (y in 10..12) for (x in 10..17) mask[y * w + x] = 1
        for (y in 9..16) for (x in 19..21) mask[y * w + x] = 1
        // Disconnected trailing punctuation inside extended lineEnds seed stays intact while lateral specks are pruned.
        for (y in 20..22) for (x in 15..16) seed[y * w + x] = 1
        for (y in 20..22) for (x in 15..16) mask[y * w + x] = 1
        // Disconnected border specks outside seed at top-right & bottom-left.
        for (y in 2..4) for (x in 25..29) mask[y * w + x] = 1
        mask[28 * w + 2] = 1

        AidokuRemovalMask.pruneDisconnectedOutsideSeed(mask, seed, w, h)
        assertEquals(1, mask[11 * w + 17].toInt() and 0xFF) // Connected overhang stays
        assertEquals(1, mask[12 * w + 20].toInt() and 0xFF) // Ruby stroke stays
        assertEquals(1, mask[21 * w + 15].toInt() and 0xFF) // Trailing punctuation in lineEnds stays
        assertEquals(0, mask[3 * w + 27].toInt() and 0xFF) // Disconnected speck pruned
        assertEquals(0, mask[28 * w + 2].toInt() and 0xFF) // Single-pixel speck pruned
    }

    @Test
    fun roleFilterSuppressesPurePunctuationPureDigitsAndNonBalloonRepeatingLatin() {
        fun mkBlock(id: Int, text: String, balloon: AidokuRect? = null): AidokuBlock {
            val line = makeLine(id, 100.0, 100.0, 140.0, 260.0, text = text, confidence = 0.99f)
            return AidokuBlock(
                id = id,
                lines = listOf(line),
                bounds = line.bounds,
                polygon = line.polygon,
                vertical = true,
                readingOrder = id,
                sourceText = text,
                balloon = balloon,
                detectedBalloon = balloon,
            )
        }
        val b = AidokuRect(80.0, 80.0, 200.0, 300.0)
        assertTrue(AidokuRoleFilter.isFragment(mkBlock(0, "9000000000000", balloon = null), emptyList()))
        assertTrue(AidokuRoleFilter.isFragment(mkBlock(1, "OOOOOOO", balloon = null), emptyList()))
        assertFalse(AidokuRoleFilter.isFragment(mkBlock(2, "AAAAAAA", balloon = b), emptyList()))

        // Matches upstream PipelineRoleFilter.swift:38-51: multi-mark punctuation and >8 digits
        // inside a balloon stay translatable; single narrow/square mark or non-balloon marks/runs keep source.
        assertFalse(AidokuRoleFilter.keepsSource(mkBlock(3, "……", balloon = b)))
        assertTrue(AidokuRoleFilter.keepsSource(mkBlock(4, "!!", balloon = null)))
        assertFalse(AidokuRoleFilter.keepsSource(mkBlock(5, "9000000000000", balloon = b)))
        assertTrue(AidokuRoleFilter.keepsSource(mkBlock(6, "OOOOOOO", balloon = null)))
        assertFalse(AidokuRoleFilter.keepsSource(mkBlock(7, "どうしたの？", balloon = b)))
        val squareMarkLine = makeLine(8, 100.0, 100.0, 140.0, 140.0, text = "…", confidence = 0.99f)
        val squareMarkBlock = AidokuBlock(
            id = 8,
            lines = listOf(squareMarkLine),
            bounds = squareMarkLine.bounds,
            polygon = squareMarkLine.polygon,
            vertical = true,
            readingOrder = 8,
            sourceText = "…",
            balloon = b,
            detectedBalloon = b,
        )
        assertTrue(AidokuRoleFilter.keepsSource(squareMarkBlock))
    }

    @Test
    fun tinySubEightPixelRegionAndTiltedHorizontalRegionValidateWithPageProgress() {
        // Sub-8px tiny line must be marked preserveOriginal/INTENTIONALLY_KEPT before Renderer/LLM.
        val tinyLine = makeLine(0, 10.0, 10.0, 15.0, 24.0, text = "あ", vertical = true)
        val tinyBlock = AidokuBlock(
            id = 0,
            lines = listOf(tinyLine),
            bounds = tinyLine.bounds,
            polygon = tinyLine.polygon,
            vertical = true,
            readingOrder = 0,
            sourceText = "あ",
        )
        val tinyReg = aidokuBlockToTextRegion(tinyBlock, pageWidth = 400, pageHeight = 400)
        assertTrue((tinyReg.x1 - tinyReg.x0) < 8f)

        // Tilted (~15 deg clockwise) horizontal lettering block computes matching angle & PageProgress geometry.
        val rad = Math.toRadians(15.0)
        val cos = kotlin.math.cos(rad).toFloat()
        val sin = kotlin.math.sin(rad).toFloat()
        val raw = listOf(-80f to -20f, 80f to -20f, 80f to 20f, -80f to 20f)
        val tiltedQuad = raw.map { (dx, dy) ->
            Pt(200f + dx * cos - dy * sin, 200f + dx * sin + dy * cos)
        }
        val tiltedLine = AidokuLine(
            id = 1,
            polygon = tiltedQuad,
            bounds = AidokuRect.fromPoints(tiltedQuad),
            vertical = false,
            detectionScore = 0.95f,
            text = "しっぽ…",
            confidence = 0.96f,
        )
        val tiltedBlock = AidokuBlock(
            id = 1,
            lines = listOf(tiltedLine),
            bounds = tiltedLine.bounds,
            polygon = tiltedQuad,
            vertical = false,
            readingOrder = 1,
            sourceText = "しっぽ…",
        )
        val tiltedReg = aidokuBlockToTextRegion(tiltedBlock, pageWidth = 400, pageHeight = 400)
        assertTrue("Expected abs(angle) >= 14, got ${tiltedReg.angle}", kotlin.math.abs(tiltedReg.angle - 15f) < 0.2f)
        tiltedReg.translatedText = "꼬리…"
        val progress = PageProgress.capture(400, 400, listOf(tiltedReg), listOf(RegionState.TRANSLATED), emptySet())
        progress.validateFor(400, 400)

        // Verify buildAidokuExtraAllow emits expanded PixelBounds for separated readingLines (furigana).
        val rubyLine = makeLine(2, 170.0, 20.0, 188.0, 90.0, text = "るび", vertical = true)
        val hostLine = makeLine(3, 120.0, 20.0, 150.0, 120.0, text = "漢字", vertical = true)
        val hostBlock = AidokuBlock(
            id = 3,
            lines = listOf(hostLine),
            bounds = hostLine.bounds,
            polygon = hostLine.polygon,
            vertical = true,
            readingOrder = 3,
            sourceText = "漢字",
            readingLines = listOf(rubyLine),
        )
        val hostReg = aidokuBlockToTextRegion(hostBlock, pageWidth = 400, pageHeight = 400)
        val extraAllow = buildAidokuExtraAllow(
            regions = listOf(hostReg),
            erasedFlags = booleanArrayOf(true),
            blocksSnapshot = listOf(hostBlock),
            refinedErased = listOf(hostBlock),
            pageW = 400,
            pageH = 400,
        )
        val hostExtras = extraAllow[hostReg]
        assertNotNull(hostExtras)
        assertTrue(hostExtras!!.any { it.left <= 166 && it.right >= 192 })
    }

    @Test
    fun s4DetectsHorizontalRubyOverKanjiAndKeepsFullSizeKanaColumnAsDialogue() {
        // Horizontal ruby: a small kana row just above a kanji row attaches as "base=reading".
        val hostH = makeLine(0, 100.0, 100.0, 500.0, 140.0, text = "青山素子です", vertical = false)
        val rubyH = makeLine(1, 100.0, 82.0, 230.0, 100.0, text = "あおやま", vertical = false)
        val blocksH = AidokuGrouping.group(listOf(hostH, rubyH), emptyList(), 1000.0, 1400.0)
        assertEquals(1, blocksH.size)
        assertEquals("青山素子です", blocksH[0].sourceText)
        assertEquals(listOf("青山=あおやま"), blocksH[0].readings)
        assertEquals(listOf(rubyH), blocksH[0].readingLines)

        // Full-size kana column (pitch > 0.8 * host pitch) stays dialogue text, not ruby.
        val hostV = makeLine(2, 400.0, 100.0, 444.0, 340.0, text = "条件ありや", vertical = true)
        val speechV = makeLine(3, 450.0, 100.0, 472.0, 250.0, text = "やから", vertical = true)
        val blocksV = AidokuGrouping.group(listOf(hostV, speechV), emptyList(), 1000.0, 1400.0)
        assertTrue(blocksV.any { it.sourceText.contains("やから") })
        assertTrue(blocksV.all { it.readings.isEmpty() && it.readingLines.isEmpty() })
    }

    @Test
    fun rubyCropsAndRereadRubyUpdateDuplicateKanjiSlotsAndRejectInvalidReads(): Unit = runBlocking {
        // Host: 4 kanji characters vertically from y=100 to y=300 (pitch = 50 per kanji).
        // Two rails both glossing "人" in the same host block, plus an initially clipped rail on another block.
        val hostDup = makeLine(0, 200.0, 100.0, 240.0, 300.0, text = "人を探人", vertical = true)
        val r0 = makeLine(1, 245.0, 105.0, 260.0, 145.0, text = "ひと", vertical = true)
        val r1 = makeLine(2, 245.0, 255.0, 260.0, 295.0, text = "ひ", vertical = true)

        // Second block: clipped ruby over "園咲甘" initially boxing only middle character "咲".
        val hostName = makeLine(3, 600.0, 100.0, 640.0, 300.0, text = "園咲甘莉", vertical = true)
        val rClipped = makeLine(4, 645.0, 160.0, 660.0, 195.0, text = "さき", vertical = true)

        val allLines = listOf(hostDup, r0, r1, hostName, rClipped)
        val blocks = AidokuGrouping.group(allLines, emptyList(), 1000.0, 1400.0)
        assertEquals(2, blocks.size)

        // Verify crops respect sibling rails on hostDup and expand across kanji run on hostName.
        val inputs = allLines.map {
            AidokuParagraphGrouping.Input(it.polygon, it.bounds, it.vertical, it.confidence.toDouble(), it.text)
        }
        val crops = AidokuParagraphGrouping.rubyCrops(inputs)
        assertEquals(3, crops.size)
        val nameCrop = crops.single { it.rail == 4 }
        // Host pitch is 50; 4 kanji contiguous -> crop covers [87.5, 312.5].
        assertTrue(nameCrop.crop.minY <= 100.0 && nameCrop.crop.maxY >= 300.0)

        val reread = AidokuGrouping.rereadRuby(blocks, allLines, minConfidence = 0.5) { poly ->
            val midY = poly.map { it.y }.average()
            val midX = poly.map { it.x }.average()
            when {
                midX > 500.0 -> {
                    // Trims leading/trailing non-kana noise (note: '・' U+30FB is in upstream PipelineReplyText.isKana 0x3040..0x30FF).
                    AidokuPpocrRecognizer.CharacterRead(
                        read = AidokuPpocrRecognizer.DecodedRead("!そのさき!", 0.92),
                        characters = listOf(
                            AidokuPpocrRecognizer.EmittedCharacter("!", 0.01, 0.04),
                            AidokuPpocrRecognizer.EmittedCharacter("そ", 0.12, 0.20),
                            AidokuPpocrRecognizer.EmittedCharacter("の", 0.25, 0.35),
                            AidokuPpocrRecognizer.EmittedCharacter("さ", 0.45, 0.55),
                            AidokuPpocrRecognizer.EmittedCharacter("き", 0.65, 0.78),
                            AidokuPpocrRecognizer.EmittedCharacter("!", 0.90, 0.95),
                        ),
                    )
                }
                midY < 200.0 -> {
                    // Reject read containing interior kanji -> keeps original "人=ひと".
                    AidokuPpocrRecognizer.CharacterRead(
                        read = AidokuPpocrRecognizer.DecodedRead("ひ人", 0.95),
                        characters = listOf(
                            AidokuPpocrRecognizer.EmittedCharacter("そ", 0.1, 0.3),
                            AidokuPpocrRecognizer.EmittedCharacter("人", 0.4, 0.6),
                            AidokuPpocrRecognizer.EmittedCharacter("と", 0.7, 0.9),
                        ),
                    )
                }
                else -> {
                    // Slot 2 updates "人=ひ" -> "人=ひと" without clobbering slot 0.
                    AidokuPpocrRecognizer.CharacterRead(
                        read = AidokuPpocrRecognizer.DecodedRead("ひと", 0.95),
                        characters = listOf(
                            AidokuPpocrRecognizer.EmittedCharacter("ひ", 0.58, 0.68),
                            AidokuPpocrRecognizer.EmittedCharacter("と", 0.72, 0.84),
                        ),
                    )
                }
            }
        }
        val dupAfter = reread.single { it.sourceText == "人を探人" }
        assertEquals(listOf("人=ひと", "人=ひと"), dupAfter.readings)
        val nameAfter = reread.single { it.sourceText == "園咲甘莉" }
        assertTrue(nameAfter.readings.single().endsWith("=そのさき"))
        assertTrue(nameAfter.readings.single().startsWith("園"))
    }

    @Test
    fun decodeTop4WithSpansPreservesSpansAcrossNGramSubstitution() {
        val dict = listOf("あ", "り", "が", "と", "う", "か")
        // 8 timesteps, bucketWidth = 64, resizedWidth = 64.
        // Greedy tokens: あ(step0), り(step1), か(step2..3), と(step5), う(step7).
        val t = 8
        val topIds = IntArray(t * NcnnBackend.PPOCR_TOP_K)
        val topProbs = FloatArray(t * NcnnBackend.PPOCR_TOP_K)
        fun setStep(step: Int, id0: Int, p0: Float, id1: Int = 0, p1: Float = 0f) {
            val base = step * NcnnBackend.PPOCR_TOP_K
            topIds[base] = id0
            topProbs[base] = p0
            topIds[base + 1] = id1
            topProbs[base + 1] = p1
        }
        setStep(0, 1, 0.95f) // あ
        setStep(1, 2, 0.95f) // り
        setStep(2, 6, 0.46f, 3, 0.44f) // か / が (uncertain!)
        setStep(3, 6, 0.45f, 3, 0.40f) // repeated か in same CTC run
        setStep(5, 4, 0.95f) // と
        setStep(7, 5, 0.95f) // う

        // Build minimal MNG3 favoring が over か.
        val lm = run {
            fun fp16(v: Double): Short {
                val fb = v.toFloat().toRawBits()
                val sign = (fb ushr 16) and 0x8000
                val exp = ((fb ushr 23) and 0xFF) - 127 + 15
                val mant = fb and 0x007FFFFF
                return (sign or (exp shl 10) or ((mant + 0x1000) ushr 13)).toShort()
            }
            val vocab = intArrayOf(0x02, 0x03, 'あ'.code, 'り'.code, 'が'.code, 'と'.code, 'う'.code, 'か'.code)
            fun k1(t0: Long) = (1L shl 60) or t0
            fun k2(h1: Long, t0: Long) = (2L shl 60) or h1 or (t0 shl 12)
            fun k3(h0: Long, h1: Long, t0: Long) = (3L shl 60) or h0 or (h1 shl 12) or (t0 shl 24)
            val grams = listOf(
                k1(3L) to kotlin.math.ln(0.20),
                k1(4L) to kotlin.math.ln(0.15),
                k1(5L) to kotlin.math.ln(0.20),
                k1(6L) to kotlin.math.ln(0.15),
                k1(7L) to kotlin.math.ln(0.15),
                k1(8L) to kotlin.math.ln(0.01),
                k2(3L, 4L) to kotlin.math.ln(0.85),
                k2(4L, 5L) to kotlin.math.ln(0.92),
                k2(5L, 6L) to kotlin.math.ln(0.92),
                k2(6L, 7L) to kotlin.math.ln(0.92),
                k3(3L, 4L, 5L) to kotlin.math.ln(0.96),
                k3(4L, 5L, 6L) to kotlin.math.ln(0.96),
                k3(5L, 6L, 7L) to kotlin.math.ln(0.96),
                k3(6L, 7L, 2L) to kotlin.math.ln(0.90),
            ).sortedWith { a, b -> java.lang.Long.compareUnsigned(a.first, b.first) }
            val contexts = listOf(
                (0L shl 60) to kotlin.math.ln(0.15),
                ((1L shl 60) or 3L) to kotlin.math.ln(0.10),
                ((1L shl 60) or 4L) to kotlin.math.ln(0.05),
                ((2L shl 60) or 3L or (4L shl 12)) to kotlin.math.ln(0.02),
            ).sortedWith { a, b -> java.lang.Long.compareUnsigned(a.first, b.first) }
            val buf = java.nio.ByteBuffer.allocate(28 + 4 * vocab.size + 10 * grams.size + 10 * contexts.size)
                .order(java.nio.ByteOrder.LITTLE_ENDIAN)
            buf.put("MNG3DATA".toByteArray(Charsets.UTF_8))
            buf.putInt(1); buf.putInt(3); buf.putInt(vocab.size); buf.putInt(grams.size); buf.putInt(contexts.size)
            for (cp in vocab) buf.putInt(cp)
            for ((k, _) in grams) buf.putLong(k)
            for ((_, lp) in grams) buf.putShort(fp16(lp))
            for ((k, _) in contexts) buf.putLong(k)
            for ((_, lp) in contexts) buf.putShort(fp16(lp))
            MangaNGram.fromBytes(buf.array())
        }

        val withLm = AidokuPpocrRecognizer.decodeTop4WithSpans(topIds, topProbs, t, 64, 64, dict, lm)
        assertEquals("ありがとう", withLm.read.text)
        assertEquals(5, withLm.characters.size)
        assertEquals("が", withLm.characters[2].text)
        // Run covering steps 2..3 out of 8 => [0.25, 0.50].
        assertEquals(0.25, withLm.characters[2].spanStart, 1e-6)
        assertEquals(0.50, withLm.characters[2].spanEnd, 1e-6)
    }

    @Test
    fun rereadRubySkipsNonRotatedCropsAndTryLoadOptionalNGramFallsBackOnMalformedFile(): Unit = runBlocking {
        // Multi-kanji vertical host with a genuine vertical ruby rail (width=15, height=40 -> crop height >= 1.5 * width)
        // exercises the rotatedCounterClockwise = false rejection guard in AidokuGrouping.rereadRuby.
        val host = makeLine(0, 200.0, 100.0, 240.0, 300.0, text = "人を探人", vertical = true)
        val ruby = makeLine(1, 245.0, 105.0, 260.0, 145.0, text = "ひと", vertical = true)
        val allLines = listOf(host, ruby)
        val blocks = AidokuGrouping.group(allLines, emptyList(), 500.0, 400.0)
        assertEquals(1, blocks.size)
        val initialReadings = blocks[0].readings
        assertTrue(initialReadings.isNotEmpty())

        val reread = AidokuGrouping.rereadRuby(blocks, allLines, minConfidence = 0.5) {
            AidokuPpocrRecognizer.CharacterRead(
                read = AidokuPpocrRecognizer.DecodedRead("ばけ", 0.99),
                characters = listOf(
                    AidokuPpocrRecognizer.EmittedCharacter("ば", 0.1, 0.4),
                    AidokuPpocrRecognizer.EmittedCharacter("け", 0.6, 0.9),
                ),
                rotatedCounterClockwise = false,
            )
        }
        assertEquals(initialReadings, reread.single().readings)

        // Malformed optional LM file falls back cleanly to null instead of crashing Ocr.init.
        val tmpLm = kotlin.io.path.createTempFile("bad-ngram", ".bin").toFile()
        try {
            tmpLm.writeBytes("NOT_MNG3DATA".toByteArray())
            assertEquals(null, tryLoadOptionalNGram(tmpLm))
        } finally {
            tmpLm.delete()
        }
    }
}
