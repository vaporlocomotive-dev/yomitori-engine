package li.joye.yakuyomi.engine

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test

class AidokuProtocolHardeningTest {
    private val id = "v2-block-0"
    private val envelope = """{"translations":[{"id":"v2-block-0","text":"안녕하세요","type":"dialogue"}]}"""

    private fun chatWithEnvelope(
        envelopeText: String = envelope,
        index: Int? = 0,
        finishReason: String? = "stop",
        partType: String = "text",
        partText: Any = envelopeText,
    ): String {
        val message = if (partType == "string") {
            JSONObject().put("role", "assistant").put("content", partText)
        } else {
            JSONObject().put("role", "assistant").put(
                "content",
                listOf(JSONObject().put("type", partType).put("text", partText)),
            )
        }
        val choice = JSONObject().put("message", message)
        if (index != null) choice.put("index", index)
        if (finishReason != null) choice.put("finish_reason", finishReason)
        return JSONObject().put("choices", listOf(choice)).toString()
    }

    private fun responseBody(envelopeText: String = envelope, outputText: Any = envelopeText): String {
        val part = JSONObject().put("type", "output_text").put("text", outputText)
        val item = JSONObject().put("type", "message").put("status", "completed").put("content", listOf(part))
        return JSONObject().put("status", "completed").put("output", listOf(item)).toString()
    }

    @Test
    fun `control and format only segment text is rejected with invalid response`() {
        for (bad in listOf("\u200B", "\u200B\u200E", "\u0001", "\u2060")) {
            val body = chatWithEnvelope(
                envelopeText = JSONObject().put(
                    "translations",
                    listOf(JSONObject().put("id", id).put("text", bad).put("type", "dialogue")),
                ).toString(),
            )
            val error = runCatching {
                AidokuTranslationProtocol.parseResponse(body, "chat_completions", listOf(id), true, false)
            }.exceptionOrNull() as? ClassifiedTranslationFailure
            assertNotNull("expected rejection for ${bad.codePointAt(0)}", error)
            assertEquals(FailureKind.INVALID_RESPONSE, error!!.failure.kind)
        }
        val mixed = chatWithEnvelope(
            envelopeText = JSONObject().put(
                "translations",
                listOf(JSONObject().put("id", id).put("text", "안녕\u200D하세요").put("type", "dialogue")),
            ).toString(),
        )
        val ok = AidokuTranslationProtocol.parseResponse(mixed, "chat_completions", listOf(id), true, false)
        assertEquals("안녕\u200D하세요", ok.translations.single().text)
    }

    @Test
    fun `malformed text field types map to invalid response for both protocols`() {
        val chat = chatWithEnvelope(partText = 123)
        val chatErr = runCatching {
            AidokuTranslationProtocol.parseResponse(chat, "chat_completions", listOf(id), true, false)
        }.exceptionOrNull() as? ClassifiedTranslationFailure
        assertNotNull(chatErr)
        assertEquals(FailureKind.INVALID_RESPONSE, chatErr!!.failure.kind)

        val resp = responseBody(outputText = 42)
        val respErr = runCatching {
            AidokuTranslationProtocol.parseResponse(resp, "responses", listOf(id), true, false)
        }.exceptionOrNull() as? ClassifiedTranslationFailure
        assertNotNull(respErr)
        assertEquals(FailureKind.INVALID_RESPONSE, respErr!!.failure.kind)
    }

    @Test
    fun `chat envelope tolerates omitted finish reason index and output_text content parts`() {
        val variants = listOf(
            chatWithEnvelope(finishReason = null),
            chatWithEnvelope(index = null),
            chatWithEnvelope(partType = "output_text"),
        )
        for (body in variants) {
            val parsed = AidokuTranslationProtocol.parseResponse(
                body,
                "chat_completions",
                listOf(id),
                true,
                false,
            )
            assertEquals("안녕하세요", parsed.translations.single().text)
            assertEquals(AidokuTextRole.DIALOGUE, parsed.translations.single().textRole)
        }
        // Explicit non-stop completion reasons remain rejected.
        val truncated = runCatching {
            AidokuTranslationProtocol.parseResponse(
                chatWithEnvelope(finishReason = "content_filter"),
                "chat_completions",
                listOf(id),
                true,
                false,
            )
        }.exceptionOrNull() as? ClassifiedTranslationFailure
        assertNotNull(truncated)
        assertEquals(FailureKind.INVALID_RESPONSE, truncated!!.failure.kind)
        assertTrue(
            runCatching {
                AidokuTranslationProtocol.parseResponse(
                    chatWithEnvelope(finishReason = "length"),
                    "chat_completions",
                    listOf(id),
                    true,
                    false,
                )
            }.exceptionOrNull().let { (it as? ClassifiedTranslationFailure)?.failure?.kind == FailureKind.OUTPUT_LIMIT },
        )
    }

    @Test
    fun `raw nul and non object choices or output items are rejected`() {
        val withNul = chatWithEnvelope(
            envelopeText = "{\"translations\":[{\"id\":\"$id\",\"text\":\"안녕\u0000하세요\",\"type\":\"dialogue\"}]}",
        )
        val nulErr = runCatching {
            AidokuTranslationProtocol.parseResponse(withNul, "chat_completions", listOf(id), true, false)
        }.exceptionOrNull() as? ClassifiedTranslationFailure
        assertNotNull(nulErr)
        assertEquals(FailureKind.INVALID_RESPONSE, nulErr!!.failure.kind)

        val validChoice = JSONObject()
            .put("index", 0)
            .put("finish_reason", "stop")
            .put("message", JSONObject().put("role", "assistant").put("content", envelope))
        val badChoices = JSONObject().put("choices", listOf(JSONObject.NULL, validChoice)).toString()
        val choicesErr = runCatching {
            AidokuTranslationProtocol.parseResponse(badChoices, "chat_completions", listOf(id), true, false)
        }.exceptionOrNull() as? ClassifiedTranslationFailure
        assertNotNull(choicesErr)
        assertEquals(FailureKind.INVALID_RESPONSE, choicesErr!!.failure.kind)

        val validItem = JSONObject()
            .put("type", "message")
            .put("status", "completed")
            .put("content", listOf(JSONObject().put("type", "output_text").put("text", envelope)))
        val badOutput = JSONObject().put("status", "completed").put("output", listOf(JSONObject.NULL, validItem)).toString()
        val outputErr = runCatching {
            AidokuTranslationProtocol.parseResponse(badOutput, "responses", listOf(id), true, false)
        }.exceptionOrNull() as? ClassifiedTranslationFailure
        assertNotNull(outputErr)
        assertEquals(FailureKind.INVALID_RESPONSE, outputErr!!.failure.kind)
    }

    @Test
    fun `applyBlockReply rejects control only or empty output after kana cleanup`() {
        val block = AidokuBlock(
            id = 0,
            lines = emptyList(),
            bounds = AidokuRect(0.0, 0.0, 100.0, 40.0),
            polygon = listOf(Pt(0f, 0f), Pt(100f, 0f), Pt(100f, 40f), Pt(0f, 40f)),
            vertical = false,
            readingOrder = 0,
            sourceText = "テスト",
        )
        for (bad in listOf("っ\u200B", "っ")) {
            val seg = AidokuTranslatedSegment(id = id, text = bad, textRole = AidokuTextRole.DIALOGUE)
            val err = runCatching {
                AidokuTranslationProtocol.applyBlockReply(block, seg, "Korean")
            }.exceptionOrNull() as? ClassifiedTranslationFailure
            assertNotNull("expected rejection for $bad", err)
            assertEquals(FailureKind.INVALID_RESPONSE, err!!.failure.kind)
        }
        val kept = AidokuTranslationProtocol.applyBlockReply(
            block,
            AidokuTranslatedSegment(id = id, text = "안녕\u200D하세요", textRole = AidokuTextRole.DIALOGUE),
            "Korean",
        )
        assertEquals("안녕\u200D하세요", kept.translation)
    }

    @Test
    fun `buildRequestJson respects provider param rules for reasoning models and temperature range`() {
        val segs = listOf(AidokuSegmentInput(id = id, text = "こんにちは"))
        for (protocol in listOf("chat_completions", "responses")) {
            val effortKey = if (protocol == "responses") "reasoning" else "reasoning_effort"
            val o3 = JSONObject(
                AidokuTranslationProtocol.buildRequestJson("o3", "openai", protocol, "Japanese", "Korean", segs, 0.5, false, 0),
            )
            assertTrue("o3 must omit temperature", !o3.has("temperature"))
            assertTrue("o3 must omit top_p", !o3.has("top_p"))
            val o3Effort = if (protocol == "responses") o3.getJSONObject(effortKey).getString("effort") else o3.getString(effortKey)
            assertEquals("low", o3Effort)

            val o1Mini = JSONObject(
                AidokuTranslationProtocol.buildRequestJson("o1-mini", "openai", protocol, "Japanese", "Korean", segs, 0.5, false, 0),
            )
            assertTrue("o1-mini must omit temperature", !o1Mini.has("temperature"))
            assertTrue("o1-mini must omit top_p", !o1Mini.has("top_p"))
            assertTrue("o1-mini must omit $effortKey", !o1Mini.has(effortKey))

            val gpt5Mini = JSONObject(
                AidokuTranslationProtocol.buildRequestJson("gpt-5-mini", "openai", protocol, "Japanese", "Korean", segs, 0.5, false, 0),
            )
            assertTrue("gpt-5-mini must omit temperature", !gpt5Mini.has("temperature"))
            assertTrue("gpt-5-mini must omit top_p", !gpt5Mini.has("top_p"))
            val g5mEffort = if (protocol == "responses") gpt5Mini.getJSONObject(effortKey).getString("effort") else gpt5Mini.getString(effortKey)
            assertEquals("minimal", g5mEffort)

            val gpt51 = JSONObject(
                AidokuTranslationProtocol.buildRequestJson("gpt-5.1", "openai", protocol, "Japanese", "Korean", segs, 0.5, false, 0),
            )
            assertTrue("gpt-5.1 must omit temperature", !gpt51.has("temperature"))
            assertTrue("gpt-5.1 must omit top_p", !gpt51.has("top_p"))
            val g51Effort = if (protocol == "responses") gpt51.getJSONObject(effortKey).getString("effort") else gpt51.getString(effortKey)
            assertEquals("none", g51Effort)

            val qwenLow = JSONObject(
                AidokuTranslationProtocol.buildRequestJson("qwen-plus", "qwen", protocol, "Japanese", "Korean", segs, 0.0, false, 0),
            )
            assertEquals(0.01, qwenLow.getDouble("temperature"), 1e-9)
            val qwenHigh = JSONObject(
                AidokuTranslationProtocol.buildRequestJson("qwen-plus", "qwen", protocol, "Japanese", "Korean", segs, 2.0, false, 0),
            )
            assertEquals(1.99, qwenHigh.getDouble("temperature"), 1e-9)
        }
    }
}
