package li.joye.yakuyomi.engine

import com.sun.net.httpserver.HttpServer
import kotlinx.coroutines.runBlocking
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.EOFException
import java.io.InterruptedIOException
import java.net.InetSocketAddress
import java.net.SocketException
import java.util.concurrent.atomic.AtomicInteger

class AidokuS4S5ParityTest {

    @Test
    fun c1ThinkingFlagControlsReasoningAndDynamicOutputCapAcrossProviders() = runBlocking {
        val segs = listOf(AidokuSegmentInput("v2-block-0", "こんにちは", doubleArrayOf(0.1, 0.1, 0.2, 0.2)))
        val expectedDynamic = AidokuTranslationProtocol.outputTokenLimit(
            segments = segs,
            translatesPageLettering = true,
            thinking = false,
        )
        assertTrue(expectedDynamic < AidokuTranslationProtocol.MAX_OUTPUT_TOKENS)

        // Direct protocol check for thinking=false vs thinking=true across all providers.
        for (provider in listOf("deepseek", "openai", "gemini", "groq", "qwen", "openrouter", "custom")) {
            val offJson = JSONObject(
                AidokuTranslationProtocol.buildRequestJson(
                    model = "test-model",
                    provider = provider,
                    apiProtocol = "chat_completions",
                    sourceLanguage = "Japanese",
                    targetLanguage = "Korean",
                    segments = segs,
                    temperature = 0.7,
                    thinking = false,
                    samplingSeed = 0,
                    imageBase64Jpeg = "AAAA",
                ),
            )
            val maxKey = if (provider == "openai") "max_completion_tokens" else "max_tokens"
            assertEquals("$provider thinking=false cap", expectedDynamic, offJson.getInt(maxKey))
            if (provider == "openai") {
                assertEquals("none", offJson.getString("reasoning_effort"))
            } else {
                assertFalse("$provider thinking=false must omit reasoning_effort", offJson.has("reasoning_effort"))
            }

            val onJson = JSONObject(
                AidokuTranslationProtocol.buildRequestJson(
                    model = "test-model",
                    provider = provider,
                    apiProtocol = "chat_completions",
                    sourceLanguage = "Japanese",
                    targetLanguage = "Korean",
                    segments = segs,
                    temperature = 0.7,
                    thinking = true,
                    samplingSeed = 0,
                    imageBase64Jpeg = "AAAA",
                ),
            )
            assertEquals("$provider thinking=true cap", AidokuTranslationProtocol.MAX_OUTPUT_TOKENS, onJson.getInt("max_completion_tokens"))
            assertEquals("medium", onJson.getString("reasoning_effort"))
        }

        // Wire-level regression: LlmProviders.requestParams puts "thinking" in thinkingOff for DeepSeek;
        // LlmTranslator MUST pass cfg.thinking directly rather than inspecting params.keys.
        val capturedBodies = mutableListOf<JSONObject>()
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/deepseek") { ex ->
            val reqJson = JSONObject(ex.requestBody.bufferedReader().readText())
            synchronized(capturedBodies) { capturedBodies.add(reqJson) }
            val env = """{"translations":[{"id":"v2-block-0","text":"안녕하세요","type":"dialogue"}]}"""
            val reply = JSONObject()
                .put("choices", listOf(mapOf("index" to 0, "finish_reason" to "stop", "message" to mapOf("content" to env))))
                .toString()
            val bytes = reply.toByteArray(Charsets.UTF_8)
            ex.responseHeaders.add("Content-Type", "application/json")
            ex.sendResponseHeaders(200, bytes.size.toLong())
            ex.responseBody.use { it.write(bytes) }
        }
        server.start()
        try {
            val port = server.address.port
            val offCfg = TranslatorConfig(
                provider = "deepseek",
                model = "deepseek-v4-flash",
                apiBase = "http://127.0.0.1:$port/deepseek",
                toLangName = "Korean",
                fromLangName = "Japanese",
                thinking = false,
                temperature = 0.8,
                aidokuProtocol = true,
            )
            LlmTranslator("", offCfg).use { tr ->
                val res = tr.translateAidokuPage(segs, imageBase64Jpeg = "AAAA")
                assertNull(res.error)
            }
            LlmTranslator("", offCfg.copy(thinking = true)).use { tr ->
                val res = tr.translateAidokuPage(segs, imageBase64Jpeg = "AAAA")
                assertNull(res.error)
            }
            assertEquals(2, capturedBodies.size)
            val offWire = capturedBodies[0]
            val onWire = capturedBodies[1]
            assertFalse(offWire.has("reasoning_effort"))
            assertEquals(expectedDynamic, offWire.getInt("max_tokens"))
            assertEquals("medium", onWire.getString("reasoning_effort"))
            assertEquals(AidokuTranslationProtocol.MAX_OUTPUT_TOKENS, onWire.getInt("max_completion_tokens"))
        } finally {
            server.stop(0)
        }
    }

    @Test
    fun c2EndpointUrlOfHandlesResponsesChatModelsAndPresets() {
        val custom = LlmProviders.byId("custom")
        assertEquals(
            "https://example.invalid/v1/responses",
            LlmProviders.endpointUrlOf(custom, "https://example.invalid/v1", "responses"),
        )
        assertEquals(
            "https://example.invalid/v1/chat/completions",
            LlmProviders.endpointUrlOf(custom, "https://example.invalid/v1", "chat_completions"),
        )
        assertEquals(
            "https://example.invalid/v1/responses?k=v",
            LlmProviders.endpointUrlOf(custom, "https://example.invalid/v1/responses?k=v#frag", "responses"),
        )
        assertEquals(
            "https://example.invalid/v1/chat/completions?k=v",
            LlmProviders.endpointUrlOf(custom, "https://example.invalid/v1/responses?k=v#frag", "chat_completions"),
        )
        assertEquals(
            "https://example.invalid/v1/responses?k=v",
            LlmProviders.endpointUrlOf(custom, "https://example.invalid/v1/chat/completions?k=v#frag", "responses"),
        )
        assertEquals(
            "https://example.invalid/team/v2/responses",
            LlmProviders.endpointUrlOf(custom, "https://example.invalid/team/v2/models", "responses"),
        )
        assertEquals(
            "https://example.invalid/team/v2/chat/completions",
            LlmProviders.endpointUrlOf(custom, "https://example.invalid/team/v2/models", "chat_completions"),
        )
        assertEquals(
            "https://example.invalid/v1/models",
            LlmProviders.modelsUrlOf(custom, "https://example.invalid/v1/responses?k=v#frag"),
        )
        assertEquals(
            LlmProviders.endpointUrlOf(custom, "https://example.invalid/v1", "chat_completions"),
            LlmProviders.chatUrlOf(custom, "https://example.invalid/v1"),
        )
        assertThrows(IllegalArgumentException::class.java) {
            LlmProviders.endpointUrlOf(custom, "https://user:pass@example.invalid/v1", "responses")
        }

        val openai = LlmProviders.byId("openai")
        assertEquals(
            "https://api.openai.com/v1/responses",
            LlmProviders.endpointUrlOf(openai, "", "responses"),
        )
        assertEquals(
            "https://api.openai.com/v1/chat/completions",
            LlmProviders.endpointUrlOf(openai, "", "chat_completions"),
        )
        val deepseek = LlmProviders.byId("deepseek")
        assertEquals(
            "https://api.deepseek.com/responses",
            LlmProviders.endpointUrlOf(deepseek, "", "responses"),
        )
        assertEquals(
            "https://api.deepseek.com/chat/completions",
            LlmProviders.endpointUrlOf(deepseek, "", "chat_completions"),
        )
    }

    @Test
    fun c3UntranslatedJapaneseReplyRecognizesKoreanDisplayNamesAndCodes() {
        val jpSource = "これは本当にすごいことだと思いますよ"
        val jpRepunctuated = "これは本当にすごいことだと思いますよ！"
        val jpWithClause = "진짜로 これは本当にすごいことだと思いますよ"

        for (target in listOf("Korean", "ko", "ko-KR", "ko_KR", "한국어", "kor", "  Korean  ")) {
            assertTrue(
                "Expected Japanese prose rejection for $target",
                AidokuReplyText.isUntranslatedJapaneseReply(jpSource, jpRepunctuated, target),
            )
            assertTrue(
                "Expected copied Japanese clause rejection for $target",
                AidokuReplyText.isUntranslatedJapaneseReply(jpSource, jpWithClause, target),
            )
            assertFalse(
                "Translated Hangul must pass for $target",
                AidokuReplyText.isUntranslatedJapaneseReply(jpSource, "이건 정말 대단한 일이라고 생각해요", target),
            )
        }
        assertFalse(AidokuReplyText.isUntranslatedJapaneseReply(jpSource, jpRepunctuated, "Japanese"))
        assertFalse(AidokuReplyText.isUntranslatedJapaneseReply(jpSource, jpRepunctuated, "English"))
    }

    @Test
    fun h1InteriorUsesErasableLinesIncludingRubyRail() {
        val mainLine = AidokuLine(
            id = 0,
            polygon = listOf(Pt(40f, 20f), Pt(60f, 20f), Pt(60f, 120f), Pt(40f, 120f)),
            bounds = AidokuRect(40.0, 20.0, 60.0, 120.0),
            vertical = true,
            detectionScore = 0.9f,
            text = "園咲",
            confidence = 0.95f,
        )
        val rubyLine = AidokuLine(
            id = 1,
            polygon = listOf(Pt(62f, 20f), Pt(70f, 20f), Pt(70f, 120f), Pt(62f, 120f)),
            bounds = AidokuRect(62.0, 20.0, 70.0, 120.0),
            vertical = true,
            detectionScore = 0.8f,
            text = "そのさき",
            confidence = 0.9f,
        )
        val wideMain = mainLine.copy(
            bounds = AidokuRect(30.0, 20.0, 60.0, 120.0),
        )
        val block = AidokuBlock(
            id = 0,
            lines = listOf(wideMain),
            readingLines = listOf(rubyLine),
            bounds = AidokuRect(30.0, 20.0, 70.0, 120.0),
            polygon = listOf(Pt(30f, 20f), Pt(70f, 20f), Pt(70f, 120f), Pt(30f, 120f)),
            vertical = true,
            readingOrder = 0,
            sourceText = "園咲",
        )
        // Sorted widths: [8.0, 30.0] -> upper-middle index 1 is 30.0.
        // With two narrow ruby rails [8.0, 8.0, 30.0] -> median becomes 8.0 (proves ruby included).
        val rubyLine2 = rubyLine.copy(id = 2, bounds = AidokuRect(72.0, 20.0, 80.0, 120.0))
        val blockWithTwoRuby = block.copy(readingLines = listOf(rubyLine, rubyLine2))
        assertEquals(8.0, AidokuInterior.lineThickness(blockWithTwoRuby), 1e-9)

        val raster = AidokuGrayRaster(ByteArray(160 * 160) { 255.toByte() }, 160, 160)
        val grid = AidokuLearnedInterior.Grid(raster, 1.0, 1.0)
        val own = AidokuLearnedInterior.ownBoxes(block, grid, pad = 2)
        assertEquals(2, own.size)
        assertEquals(AidokuInterior.Box(60, 18, 72, 122), own[1])

        val item = AidokuLearnedInterior.buildItem(
            index = 0,
            blocks = listOf(block),
            ruled = listOf(block),
            text = arrayOf(grid.cells(block.bounds)),
            grid = grid,
            balloons = emptyList(),
        )
        assertNotNull(item)
        assertEquals(2.0, item!!.general[3], 1e-9)
    }

    @Test
    fun h2RoleFilterKeepsSourceMatchesUpstreamMarkAndDigitRules() {
        val balloon = AidokuRect(0.0, 0.0, 200.0, 200.0)
        fun mkBlock(
            text: String,
            width: Double,
            height: Double,
            detectedBalloon: AidokuRect? = null,
            role: AidokuRole = AidokuRole.DIALOGUE,
        ): AidokuBlock {
            val rect = AidokuRect(20.0, 20.0, 20.0 + width, 20.0 + height)
            val poly = listOf(
                Pt(rect.minX.toFloat(), rect.minY.toFloat()),
                Pt(rect.maxX.toFloat(), rect.minY.toFloat()),
                Pt(rect.maxX.toFloat(), rect.maxY.toFloat()),
                Pt(rect.minX.toFloat(), rect.maxY.toFloat()),
            )
            return AidokuBlock(
                id = 0,
                lines = listOf(AidokuLine(0, poly, rect, vertical = height > width, detectionScore = 0.9f, text = text, confidence = 0.9f)),
                bounds = rect,
                polygon = poly,
                vertical = height > width,
                readingOrder = 0,
                sourceText = text,
                role = role,
                balloon = detectedBalloon,
                detectedBalloon = detectedBalloon,
            )
        }

        // Marks outside detected balloon keep source.
        assertTrue(AidokuRoleFilter.keepsSource(mkBlock("……", 20.0, 80.0, detectedBalloon = null)))
        assertTrue(AidokuRoleFilter.keepsSource(mkBlock("!?", 40.0, 20.0, detectedBalloon = null)))
        // Multiple marks inside detected balloon do NOT keep source.
        assertFalse(AidokuRoleFilter.keepsSource(mkBlock("…!?", 40.0, 60.0, detectedBalloon = balloon)))
        assertFalse(AidokuRoleFilter.keepsSource(mkBlock("!?", 40.0, 20.0, detectedBalloon = balloon)))
        // Single mark inside detected balloon keeps source only when box <= 1.5x square.
        assertTrue(AidokuRoleFilter.keepsSource(mkBlock("…", 30.0, 45.0, detectedBalloon = balloon)))
        assertFalse(AidokuRoleFilter.keepsSource(mkBlock("…", 20.0, 60.0, detectedBalloon = balloon)))
        // Digits: 1..8 keep source; >= 9 do not.
        assertTrue(AidokuRoleFilter.keepsSource(mkBlock("12345", 60.0, 20.0, detectedBalloon = balloon)))
        assertFalse(AidokuRoleFilter.keepsSource(mkBlock("123456789", 100.0, 20.0, detectedBalloon = balloon)))
    }

    @Test
    fun h6RetryBackoffAndFallbackUseOwnProtocolTemperatureAndThinking() = runBlocking {
        // Verify backoff schedule helper directly.
        assertEquals(0L, LlmTranslator.aidokuRetryDelayMs(SocketException("reset"), attempt = 0))
        // Matches upstream ReaderTranslationService.retryDelay: attempt=1 indexes retryDelays[1]=3_000L.
        assertEquals(3_000L, LlmTranslator.aidokuRetryDelayMs(SocketException("reset"), attempt = 1))
        assertEquals(3_000L, LlmTranslator.aidokuRetryDelayMs(SocketException("reset"), attempt = 2))
        assertEquals(0L, LlmTranslator.aidokuRetryDelayMs(EOFException("eof"), attempt = 0))
        assertEquals(1_000L, LlmTranslator.aidokuRetryDelayMs(InterruptedIOException("timeout"), attempt = 0))
        assertEquals(3_000L, LlmTranslator.aidokuRetryDelayMs(InterruptedIOException("timeout"), attempt = 1))
        assertEquals(2_000L, LlmTranslator.aidokuRetryDelayMs(HttpStatusFailure(429, false), attempt = 0))
        assertEquals(5_000L, LlmTranslator.aidokuRetryDelayMs(HttpStatusFailure(429, false), attempt = 1))
        assertEquals(10_000L, LlmTranslator.aidokuRetryDelayMs(HttpStatusFailure(429, false), attempt = 2))
        assertEquals(10_000L, LlmTranslator.aidokuRetryDelayMs(HttpStatusFailure(429, false), attempt = 5))

        val unusableSeeds = mutableListOf<Int>()
        val s503Calls = AtomicInteger(0)
        val retry2Seeds = mutableListOf<Int>()
        val fbCalls = AtomicInteger(0)
        var fbPath = ""
        var fbBody: JSONObject? = null
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/unusable") { ex ->
            val req = JSONObject(ex.requestBody.bufferedReader().readText())
            val attempt = synchronized(unusableSeeds) {
                unusableSeeds.add(req.getInt("seed"))
                unusableSeeds.size
            }
            val reply = if (attempt == 1) {
                """{"choices":[{"index":0,"finish_reason":"length","message":{"content":""}}]}"""
            } else {
                val env = """{"translations":[{"id":"v2-block-0","text":"완료","type":"dialogue"}]}"""
                JSONObject()
                    .put("choices", listOf(mapOf("index" to 0, "finish_reason" to "stop", "message" to mapOf("content" to env))))
                    .toString()
            }
            val bytes = reply.toByteArray(Charsets.UTF_8)
            ex.responseHeaders.add("Content-Type", "application/json")
            ex.sendResponseHeaders(200, bytes.size.toLong())
            ex.responseBody.use { it.write(bytes) }
        }
        server.createContext("/err503") { ex ->
            s503Calls.incrementAndGet()
            val bytes = """{"error":"down"}""".toByteArray(Charsets.UTF_8)
            ex.responseHeaders.add("Content-Type", "application/json")
            ex.sendResponseHeaders(503, bytes.size.toLong())
            ex.responseBody.use { it.write(bytes) }
        }
        server.createContext("/retry2") { ex ->
            val req = JSONObject(ex.requestBody.bufferedReader().readText())
            synchronized(retry2Seeds) { retry2Seeds.add(req.getInt("seed")) }
            val reply = """{"choices":[{"index":0,"finish_reason":"length","message":{"content":""}}]}"""
            val bytes = reply.toByteArray(Charsets.UTF_8)
            ex.responseHeaders.add("Content-Type", "application/json")
            ex.sendResponseHeaders(200, bytes.size.toLong())
            ex.responseBody.use { it.write(bytes) }
        }
        server.createContext("/fb") { ex ->
            fbCalls.incrementAndGet()
            fbPath = ex.requestURI.path
            fbBody = JSONObject(ex.requestBody.bufferedReader().readText())
            val env = """{"translations":[{"id":"v2-block-0","text":"폴백 성공","type":"dialogue"}]}"""
            val reply = JSONObject()
                .put("status", "completed")
                .put(
                    "output",
                    listOf(
                        mapOf(
                            "status" to "completed",
                            "content" to listOf(mapOf("type" to "output_text", "text" to env)),
                        ),
                    ),
                )
                .toString()
            val bytes = reply.toByteArray(Charsets.UTF_8)
            ex.responseHeaders.add("Content-Type", "application/json")
            ex.sendResponseHeaders(200, bytes.size.toLong())
            ex.responseBody.use { it.write(bytes) }
        }
        server.start()
        try {
            val port = server.address.port
            val seg = listOf(AidokuSegmentInput("v2-block-0", "こんにちは", doubleArrayOf(0.1, 0.1, 0.2, 0.2)))

            // retryCount=0, fallback=null -> single seed=1 retry on unusable reply.
            LlmTranslator(
                "",
                TranslatorConfig(
                    provider = "custom",
                    model = "m1",
                    apiBase = "http://127.0.0.1:$port/unusable",
                    retryCount = 0,
                    aidokuProtocol = true,
                ),
            ).use { tr ->
                val res = tr.translateAidokuPage(seg)
                assertNull(res.error)
                assertEquals("완료", res.translations.single().text)
                assertEquals(listOf(0, 1), unusableSeeds)
            }

            // retryCount=0, fallback=null -> NO retry on HTTP 503.
            LlmTranslator(
                "",
                TranslatorConfig(
                    provider = "custom",
                    model = "m1",
                    apiBase = "http://127.0.0.1:$port/err503",
                    retryCount = 0,
                    aidokuProtocol = true,
                ),
            ).use { tr ->
                val res = tr.translateAidokuPage(seg)
                assertNotNull(res.error)
                assertEquals(1, s503Calls.get())
            }

            // retryCount=2 -> seeds [0, 1, 2], then fallback with its own responses protocol/temp/thinking.
            LlmTranslator(
                "",
                TranslatorConfig(
                    provider = "custom",
                    model = "primary-m",
                    apiBase = "http://127.0.0.1:$port/retry2",
                    temperature = 0.2,
                    thinking = false,
                    retryCount = 2,
                    aidokuProtocol = true,
                    apiProtocol = "chat_completions",
                    fallback = FallbackTranslatorConfig(
                        provider = "custom",
                        model = "fb-m",
                        apiBase = "http://127.0.0.1:$port/fb/v1",
                        temperature = 1.4,
                        thinking = true,
                        retryCount = 0,
                        apiProtocol = "responses",
                    ),
                ),
            ).use { tr ->
                val res = tr.translateAidokuPage(seg)
                assertNull(res.error)
                assertEquals("폴백 성공", res.translations.single().text)
                assertEquals(listOf(0, 1, 2), retry2Seeds)
                assertEquals(1, fbCalls.get())
                assertEquals("/fb/v1/responses", fbPath)
                val body = requireNotNull(fbBody)
                assertEquals(1.4, body.getDouble("temperature"), 1e-9)
                assertEquals("medium", body.getJSONObject("reasoning").getString("effort"))
                assertEquals(AidokuTranslationProtocol.MAX_OUTPUT_TOKENS, body.getInt("max_output_tokens"))
            }
        } finally {
            server.stop(0)
        }
    }

    @Test
    fun h7AndH8ImageCapTemperatureClampAndOpenAiReasoningNone() {
        assertEquals(1024, AidokuTranslationProtocol.MAXIMUM_IMAGE_SIDE)
        val seg = listOf(AidokuSegmentInput("v2-block-0", "こんにちは", doubleArrayOf(0.1, 0.1, 0.2, 0.2)))

        val highTemp = JSONObject(
            AidokuTranslationProtocol.buildRequestJson(
                model = "gpt-test",
                provider = "openai",
                apiProtocol = "chat_completions",
                sourceLanguage = "Japanese",
                targetLanguage = "Korean",
                segments = seg,
                temperature = 3.5,
                thinking = false,
                samplingSeed = 0,
            ),
        )
        assertEquals(2.0, highTemp.getDouble("temperature"), 1e-9)
        assertEquals("none", highTemp.getString("reasoning_effort"))

        val lowTempResp = JSONObject(
            AidokuTranslationProtocol.buildRequestJson(
                model = "gpt-test",
                provider = "openai",
                apiProtocol = "responses",
                sourceLanguage = "Japanese",
                targetLanguage = "Korean",
                segments = seg,
                temperature = -0.5,
                thinking = false,
                samplingSeed = 0,
            ),
        )
        assertEquals(0.0, lowTempResp.getDouble("temperature"), 1e-9)
        assertEquals("none", lowTempResp.getJSONObject("reasoning").getString("effort"))

        val nanTemp = JSONObject(
            AidokuTranslationProtocol.buildRequestJson(
                model = "gpt-test",
                provider = "custom",
                apiProtocol = "responses",
                sourceLanguage = "Japanese",
                targetLanguage = "Korean",
                segments = seg,
                temperature = Double.NaN,
                thinking = false,
                samplingSeed = 0,
            ),
        )
        assertEquals(AidokuTranslationProtocol.SAMPLING_TEMPERATURE, nanTemp.getDouble("temperature"), 1e-9)
        assertFalse(nanTemp.has("reasoning"))
    }

    @Test
    fun m2IsRubyKanaIncludesDoubleHyphenAndMiddleDot() {
        assertTrue(AidokuParagraphGrouping.isRubyKana(0x30A0))
        assertTrue(AidokuParagraphGrouping.isRubyKana(0x30FB))
    }

    @Test
    fun m3GlossaryRuleEmittedWithoutCollectsTermsAndPerChunkManualOverride() {
        val noTermsInstr = AidokuTranslationProtocol.buildInstructions(
            sourceLanguage = "Japanese",
            targetLanguage = "Korean",
            translatesPageLettering = false,
            hasImage = false,
            filtersSFX = true,
            filtersBackground = true,
            collectsTerms = false,
            hasGlossary = true,
        )
        assertTrue(noTermsInstr.contains("glossary (in the input, one source=target per line)"))
        assertFalse(noTermsInstr.contains("terms: every person"))

        val termsNoImageInstr = AidokuTranslationProtocol.buildInstructions(
            sourceLanguage = "Japanese",
            targetLanguage = "Korean",
            translatesPageLettering = false,
            hasImage = false,
            filtersSFX = true,
            filtersBackground = true,
            collectsTerms = true,
            hasGlossary = false,
        )
        assertTrue(termsNoImageInstr.contains("terms: every person"))
        assertFalse(termsNoImageInstr.contains("Use the full-page image"))

        val autoGlossary = AidokuGlossary()
        autoGlossary.record(listOf(AidokuTerm("純太", "준타", read = true)))
        autoGlossary.record(listOf(AidokuTerm("園咲", "소노자키", read = true)))
        val manual = mapOf("純太" to "준태(수동)")

        val chunk1 = LlmTranslator.buildChunkGlossaryText(
            chunkTexts = listOf("純太だよ"),
            glossary = autoGlossary,
            manualGlossary = manual,
            fallbackGlossaryText = "fallback=val",
        )
        assertEquals("純太=준태(수동)", chunk1)

        val chunk2 = LlmTranslator.buildChunkGlossaryText(
            chunkTexts = listOf("園咲です"),
            glossary = autoGlossary,
            manualGlossary = manual,
            fallbackGlossaryText = "fallback=val",
        )
        assertEquals("園咲=소노자키", chunk2)

        val fallback = LlmTranslator.buildChunkGlossaryText(
            chunkTexts = listOf("純太だよ"),
            glossary = null,
            manualGlossary = emptyMap(),
            fallbackGlossaryText = "fallback=val",
        )
        assertEquals("fallback=val", fallback)
    }

    @Test
    fun m4ApplyBlockReplyUsesJapaneseTargetMatcher() {
        val block = AidokuBlock(
            id = 0,
            lines = emptyList(),
            bounds = AidokuRect(0.0, 0.0, 100.0, 40.0),
            polygon = emptyList(),
            vertical = false,
            readingOrder = 0,
            sourceText = "ハァ…っ",
        )
        val replyWithKana = AidokuTranslatedSegment("v2-block-0", "하아…っ", isSFX = false, textRole = AidokuTextRole.DIALOGUE)

        assertEquals("하아…", AidokuTranslationProtocol.applyBlockReply(block, replyWithKana, "한국어").translation)
        for (jaTarget in listOf("日本語", "일본어", "ja-JP", "jp", "jpn")) {
            assertEquals("하아…っ", AidokuTranslationProtocol.applyBlockReply(block, replyWithKana, jaTarget).translation)
        }
    }

    @Test
    fun glossaryRoundTripAndReadDoubleVoteAndTranslationContextStability() {
        val g = AidokuGlossary()
        g.record(listOf(AidokuTerm("茜純太", "아카네 준타", read = true)))
        assertEquals("아카네 준타", g.page(listOf("茜純太")).single().target)
        g.pin("茜純太", "준타(고정)")
        val restored = AidokuGlossary.fromJson(g.toJson())
        assertEquals(g.pages, restored.pages)
        assertEquals("준타(고정)", restored.page(listOf("茜純太")).single().target)

        val aidokuCfg = TranslatorConfig(aidokuProtocol = true, temperature = 0.3, thinking = false)
        val baseCtx = TranslationContext.fromTranslator(aidokuCfg)
        assertEquals(baseCtx, TranslationContext.fromTranslator(aidokuCfg.copy(temperature = 1.5, thinking = true)))
        assertNotEquals(baseCtx, TranslationContext.fromTranslator(aidokuCfg.copy(sendPageImage = true)))
        assertNotEquals(baseCtx, TranslationContext.fromTranslator(aidokuCfg.copy(apiProtocol = "responses")))
    }

    @Test
    fun openAiThinkingOffSelfHealsOnHttp400AndCachesOmission() = runBlocking {
        val chatBodies = mutableListOf<JSONObject>()
        val responsesBodies = mutableListOf<JSONObject>()
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/chat/completions") { ex ->
            val req = JSONObject(ex.requestBody.bufferedReader().readText())
            val attempt = synchronized(chatBodies) {
                chatBodies.add(req)
                chatBodies.size
            }
            val (code, reply) = if (attempt == 1) {
                400 to """{"error":{"message":"Unknown parameter: 'reasoning_effort'"}}"""
            } else {
                val env = """{"translations":[{"id":"v2-block-0","text":"성공","type":"dialogue"}]}"""
                200 to JSONObject()
                    .put("choices", listOf(mapOf("index" to 0, "finish_reason" to "stop", "message" to mapOf("content" to env))))
                    .toString()
            }
            val bytes = reply.toByteArray(Charsets.UTF_8)
            ex.responseHeaders.add("Content-Type", "application/json")
            ex.sendResponseHeaders(code, bytes.size.toLong())
            ex.responseBody.use { it.write(bytes) }
        }
        server.createContext("/responses") { ex ->
            val req = JSONObject(ex.requestBody.bufferedReader().readText())
            val attempt = synchronized(responsesBodies) {
                responsesBodies.add(req)
                responsesBodies.size
            }
            val (code, reply) = if (attempt == 1) {
                400 to """{"error":{"message":"Unknown parameter: 'reasoning'"}}"""
            } else {
                val env = """{"translations":[{"id":"v2-block-0","text":"응답 성공","type":"dialogue"}]}"""
                200 to JSONObject()
                    .put("status", "completed")
                    .put(
                        "output",
                        listOf(
                            mapOf(
                                "status" to "completed",
                                "content" to listOf(mapOf("type" to "output_text", "text" to env)),
                            ),
                        ),
                    )
                    .toString()
            }
            val bytes = reply.toByteArray(Charsets.UTF_8)
            ex.responseHeaders.add("Content-Type", "application/json")
            ex.sendResponseHeaders(code, bytes.size.toLong())
            ex.responseBody.use { it.write(bytes) }
        }
        server.start()
        try {
            val port = server.address.port
            val seg = listOf(AidokuSegmentInput("v2-block-0", "こんにちは", doubleArrayOf(0.1, 0.1, 0.2, 0.2)))

            val chatModel = "gpt-4o-chat-omit-${System.nanoTime()}"
            LlmTranslator(
                "sk-test",
                TranslatorConfig(
                    provider = "openai",
                    model = chatModel,
                    apiBase = "http://127.0.0.1:$port/chat/completions",
                    thinking = false,
                    apiProtocol = "chat_completions",
                    aidokuProtocol = true,
                ),
            ).use { tr ->
                val res1 = tr.translateAidokuPage(seg)
                assertNull(res1.error)
                assertEquals("성공", res1.translations.single().text)
                assertEquals(2, chatBodies.size)
                assertEquals("none", chatBodies[0].getString("reasoning_effort"))
                assertFalse(chatBodies[1].has("reasoning_effort"))

                val res2 = tr.translateAidokuPage(seg)
                assertNull(res2.error)
                assertEquals(3, chatBodies.size)
                assertFalse("Cached rejection must omit reasoning_effort immediately", chatBodies[2].has("reasoning_effort"))
            }

            val respModel = "gpt-4o-resp-omit-${System.nanoTime()}"
            LlmTranslator(
                "sk-test",
                TranslatorConfig(
                    provider = "openai",
                    model = respModel,
                    apiBase = "http://127.0.0.1:$port/responses",
                    thinking = false,
                    apiProtocol = "responses",
                    aidokuProtocol = true,
                ),
            ).use { tr ->
                val res1 = tr.translateAidokuPage(seg)
                assertNull(res1.error)
                assertEquals("응답 성공", res1.translations.single().text)
                assertEquals(2, responsesBodies.size)
                assertEquals("none", responsesBodies[0].getJSONObject("reasoning").getString("effort"))
                assertFalse(responsesBodies[1].has("reasoning"))

                val res2 = tr.translateAidokuPage(seg)
                assertNull(res2.error)
                assertEquals(3, responsesBodies.size)
                assertFalse("Cached rejection must omit reasoning immediately", responsesBodies[2].has("reasoning"))
            }
        } finally {
            server.stop(0)
        }
    }

    @Test
    fun fallbackThinkingExtendsClientTimeoutsAndGlossaryHelpersSnapshotCleanly() {
        LlmTranslator(
            "",
            TranslatorConfig(
                provider = "custom",
                model = "m1",
                apiBase = "http://127.0.0.1:8080/v1/chat/completions",
                thinking = false,
                fallback = FallbackTranslatorConfig(
                    provider = "custom",
                    model = "m2",
                    apiBase = "http://127.0.0.1:8081/v1/chat/completions",
                    thinking = true,
                ),
            ),
        ).use { tr ->
            val field = LlmTranslator::class.java.getDeclaredField("client").apply { isAccessible = true }
            val client = field.get(tr) as okhttp3.OkHttpClient
            assertEquals(300_000, client.readTimeoutMillis)
            assertEquals(330_000, client.callTimeoutMillis)
        }

        val glossary = AidokuGlossary()
        assertTrue(glossary.isEmpty())
        assertEquals(0, glossary.currentPages())
        glossary.record(listOf(AidokuTerm("霧島", "키리시마", read = true)))
        assertFalse(glossary.isEmpty())
        assertEquals(1, glossary.currentPages())
        val (snapPages, snapEntries) = glossary.snapshotEntries()
        assertEquals(1, snapPages)
        snapEntries.getValue("霧島").votes["키리시마"] = 99
        assertEquals(2, glossary.entries.getValue("霧島").votes["키리시마"])
    }

    @Test
    fun fallbackWithoutDedicatedKeyReusesPrimaryKeyOnlyOnSameOrigin() = runBlocking {
        val primaryAuths = mutableListOf<String?>()
        val sameOriginFbAuths = mutableListOf<String?>()
        val crossOriginFbAuths = mutableListOf<String?>()

        val primaryServer = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        primaryServer.createContext("/primary/chat/completions") { ex ->
            primaryAuths.add(ex.requestHeaders.getFirst("Authorization"))
            val body = """{"error":{"message":"unavailable"}}""".toByteArray(Charsets.UTF_8)
            ex.responseHeaders.add("Content-Type", "application/json")
            ex.sendResponseHeaders(500, body.size.toLong())
            ex.responseBody.use { it.write(body) }
        }
        primaryServer.createContext("/fallback/chat/completions") { ex ->
            sameOriginFbAuths.add(ex.requestHeaders.getFirst("Authorization"))
            val env = """{"translations":[{"id":"v2-block-0","text":"같은출처","type":"dialogue"}]}"""
            val body = JSONObject()
                .put("choices", listOf(mapOf("index" to 0, "finish_reason" to "stop", "message" to mapOf("content" to env))))
                .toString().toByteArray(Charsets.UTF_8)
            ex.responseHeaders.add("Content-Type", "application/json")
            ex.sendResponseHeaders(200, body.size.toLong())
            ex.responseBody.use { it.write(body) }
        }

        val crossServer = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        crossServer.createContext("/fallback/chat/completions") { ex ->
            crossOriginFbAuths.add(ex.requestHeaders.getFirst("Authorization"))
            val env = """{"translations":[{"id":"v2-block-0","text":"다른출처","type":"dialogue"}]}"""
            val body = JSONObject()
                .put("choices", listOf(mapOf("index" to 0, "finish_reason" to "stop", "message" to mapOf("content" to env))))
                .toString().toByteArray(Charsets.UTF_8)
            ex.responseHeaders.add("Content-Type", "application/json")
            ex.sendResponseHeaders(200, body.size.toLong())
            ex.responseBody.use { it.write(body) }
        }

        primaryServer.start()
        crossServer.start()
        try {
            val primaryPort = primaryServer.address.port
            val crossPort = crossServer.address.port
            val seg = listOf(AidokuSegmentInput("v2-block-0", "こんにちは", doubleArrayOf(0.1, 0.1, 0.2, 0.2)))

            LlmTranslator(
                "sk-primary-secret",
                TranslatorConfig(
                    provider = "custom",
                    model = "m1",
                    apiBase = "http://127.0.0.1:$primaryPort/primary/chat/completions",
                    aidokuProtocol = true,
                    fallback = FallbackTranslatorConfig(
                        provider = "custom",
                        model = "m2",
                        apiBase = "http://127.0.0.1:$primaryPort/fallback/chat/completions",
                    ),
                ),
            ).use { tr ->
                tr.setFallbackApiKey(null)
                val res = tr.translateAidokuPage(seg)
                assertNull(res.error)
                assertEquals("같은출처", res.translations.single().text)
            }
            assertEquals("Bearer sk-primary-secret", sameOriginFbAuths.single())

            LlmTranslator(
                "sk-primary-secret",
                TranslatorConfig(
                    provider = "custom",
                    model = "m1",
                    apiBase = "http://127.0.0.1:$primaryPort/primary/chat/completions",
                    aidokuProtocol = true,
                    fallback = FallbackTranslatorConfig(
                        provider = "custom",
                        model = "m2",
                        apiBase = "http://127.0.0.1:$crossPort/fallback/chat/completions",
                    ),
                ),
            ).use { tr ->
                tr.setFallbackApiKey(null)
                val res = tr.translateAidokuPage(seg)
                assertNull(res.error)
                assertEquals("다른출처", res.translations.single().text)
            }
            assertNull("Cross-origin fallback must not receive primary API key", crossOriginFbAuths.single())
        } finally {
            primaryServer.stop(0)
            crossServer.stop(0)
        }
    }
}
