package li.joye.yakuyomi.engine

import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import okhttp3.OkHttpClient
import okhttp3.Protocol
import okhttp3.Response
import okhttp3.ResponseBody.Companion.toResponseBody
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.ByteArrayOutputStream
import java.io.DataInputStream
import java.io.InputStream
import java.net.InetAddress
import java.net.ServerSocket
import java.net.Socket
import java.util.Locale
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference
import kotlin.concurrent.thread

class LlmTranslatorJvmTest {

    @Test
    fun trimsModelNameOnWireAndReturnsClassifiedFailureOnHttpErrorsWithoutAndroidLog() = runBlocking<Unit> {
        val queries = listOf("合成文です。")
        for ((status, expectedKind) in listOf(400 to FailureKind.HTTP_REQUEST, 500 to FailureKind.HTTP_SERVER)) {
            val reply = status to """{"error":{"message":"synthetic status $status"}}"""
            LoopbackServer(listOf(reply)).use { server ->
                val cfg = TranslatorConfig(
                    provider = "custom",
                    apiBase = server.url,
                    model = "  synthetic-model-v1  ",
                    fromLangName = "Japanese",
                    toLangName = "Korean",
                    sampleSource = "",
                    sampleTarget = "",
                )
                val result = LlmTranslator("", cfg).use { translator ->
                    withTimeout(CALL_DEADLINE_MS) { translator.translateDetailed(queries) }
                }
                server.assertFinished()
                assertEquals(1, server.bodies.size)
                assertTrue(
                    "Wire request must trim model name: ${server.bodies[0]}",
                    server.bodies[0].contains("\"model\":\"synthetic-model-v1\""),
                )
                assertFalse(server.bodies[0].contains("\"model\":\"  synthetic-model-v1  \""))
                assertEquals("HTTP $status", result.error)
                assertEquals(ProcessingFailure(ProcessingStage.TRANSLATE, expectedKind), result.failure)
                assertEquals(queries, result.translations)
                assertNull(result.raw)
                assertNull(result.usage)
            }
        }
    }

    @Test
    fun completionMustConsumeTheWholeResponseBody(): Unit = runBlocking {
        val envelope = """{"choices":[{"message":{"content":"<|1|>안녕하세요."}}]}"""
        val suffixes = listOf(envelope, "\n{", "\u0000", "\u000c")
        val whitespace = " \t\r\n"
        val replies = (suffixes + whitespace).map { 200 to ("\uFEFF" + envelope + it) }
        val queries = listOf("一行目です。")
        LoopbackServer(replies).use { server ->
            val cfg = TranslatorConfig(provider = "custom", apiBase = server.url, model = "synthetic-model")
            LlmTranslator("", cfg).use { translator ->
                withTimeout(CALL_DEADLINE_MS) {
                    repeat(suffixes.size) {
                        val failed = translator.translateDetailed(queries)
                        assertEquals(
                            ProcessingFailure(ProcessingStage.TRANSLATE, FailureKind.INVALID_RESPONSE),
                            failed.failure,
                        )
                        assertEquals(queries, failed.translations)
                        assertNull(failed.raw)
                        assertNull(failed.usage)
                    }
                    val accepted = translator.translateDetailed(queries)
                    assertNull(accepted.failure)
                    assertEquals(listOf("안녕하세요."), accepted.translations)
                }
            }
            server.assertFinished()
        }
    }

    @Test
    fun thinkingRejectionRetryUsesTrimmedModelAndSurvivesUnmockedAndroidLog() = runBlocking<Unit> {
        val queries = listOf("一行目です。")
        val replies = listOf(
            400 to """{"error":{"message":"thinking parameter is not supported for this model"}}""",
            400 to """{"error":{"message":"synthetic bad request"}}""",
        )
        LoopbackServer(replies).use { server ->
            val cfg = TranslatorConfig(
                provider = "deepseek",
                apiBase = server.url,
                model = "  deepseek-v4-flash  ",
                fromLangName = "Japanese",
                toLangName = "Korean",
                sampleSource = "",
                sampleTarget = "",
                thinking = false,
            )
            val result = LlmTranslator("", cfg).use { translator ->
                withTimeout(CALL_DEADLINE_MS) { translator.translateDetailed(queries) }
            }
            server.assertFinished()
            assertEquals(2, server.bodies.size)
            assertTrue(server.bodies[0].contains("\"model\":\"deepseek-v4-flash\""))
            assertTrue(server.bodies[0].contains("\"thinking\":{\"type\":\"disabled\"}"))
            assertTrue(server.bodies[1].contains("\"model\":\"deepseek-v4-flash\""))
            assertFalse(server.bodies[1].contains("\"thinking\":"))
            assertEquals("HTTP 400", result.error)
            assertEquals(ProcessingFailure(ProcessingStage.TRANSLATE, FailureKind.HTTP_REQUEST), result.failure)
            assertEquals(queries, result.translations)
        }
    }

    @Test
    fun retiredModelWithSurroundingSpacesMigratesAndTrimsOnWire() = runBlocking<Unit> {
        val queries = listOf("二行目です。")
        LoopbackServer(listOf(500 to """{"error":{"message":"synthetic server error"}}""")).use { server ->
            val cfg = TranslatorConfig(
                provider = "deepseek",
                apiBase = server.url,
                model = "  deepseek-chat  ",
                fromLangName = "Japanese",
                toLangName = "Korean",
                sampleSource = "",
                sampleTarget = "",
                thinking = true,
            )
            val result = LlmTranslator("", cfg).use { translator ->
                withTimeout(CALL_DEADLINE_MS) { translator.translateDetailed(queries) }
            }
            server.assertFinished()
            assertEquals(1, server.bodies.size)
            assertTrue(server.bodies[0].contains("\"model\":\"deepseek-v4-flash\""))
            assertEquals("HTTP 500", result.error)
            assertEquals(ProcessingFailure(ProcessingStage.TRANSLATE, FailureKind.HTTP_SERVER), result.failure)
        }
    }

    @Test
    fun pydanticNotPermittedThinkingRejectionRetriesWithoutThinkingParam(): Unit = runBlocking {
        val queries = listOf("三行目です。")
        val replies = listOf(
            400 to """{"detail":[{"type":"extra_forbidden","loc":["body","thinking"],"msg":"Extra inputs are not permitted"}]}""",
            400 to """{"error":{"message":"synthetic bad request"}}""",
        )
        LoopbackServer(replies).use { server ->
            val cfg = TranslatorConfig(
                provider = "deepseek",
                apiBase = server.url,
                model = "deepseek-v4-pro",
                fromLangName = "Japanese",
                toLangName = "Korean",
                sampleSource = "",
                sampleTarget = "",
                thinking = false,
            )
            val result = LlmTranslator("", cfg).use { translator ->
                withTimeout(CALL_DEADLINE_MS) { translator.translateDetailed(queries) }
            }
            server.assertFinished()
            assertEquals(2, server.bodies.size)
            assertTrue(server.bodies[0].contains("\"thinking\":{\"type\":\"disabled\"}"))
            assertFalse(server.bodies[1].contains("\"thinking\":"))
            assertEquals("HTTP 400", result.error)
            assertEquals(ProcessingFailure(ProcessingStage.TRANSLATE, FailureKind.HTTP_REQUEST), result.failure)
            assertEquals(queries, result.translations)
        }
    }

    @Test
    fun validateLlmEndpointUrlEnforcesSchemeCredentialsFragmentsAndPrivateRanges() {
        // Credentials and fragments are rejected everywhere, including editable and loopback URLs.
        for (bad in listOf(
            "https://user:pass@api.openai.com/v1/chat/completions",
            "https://user@api.openai.com/v1/chat/completions",
            "http://user:pass@127.0.0.1:8080/v1/chat/completions",
            "https://api.openai.com/v1/chat/completions#frag",
            "http://127.0.0.1:8080/v1/chat/completions#frag",
            "ftp://127.0.0.1/v1/chat/completions",
            "not-a-url",
            "",
        )) {
            assertThrows(bad, IllegalArgumentException::class.java) {
                LlmProviders.validateLlmEndpointUrl(bad, providerId = "custom", hasApiKey = false)
            }
            assertThrows(bad, IllegalArgumentException::class.java) {
                LlmProviders.validateLlmEndpointUrl(bad, providerId = "openai", hasApiKey = true)
            }
        }

        // Editable endpoint derivation rejects embedded credentials.
        val custom = LlmProviders.byId("custom")
        assertThrows(IllegalArgumentException::class.java) {
            LlmProviders.chatUrlOf(custom, "https://user:pass@example.test/v1")
        }
        assertThrows(IllegalArgumentException::class.java) {
            LlmProviders.modelsUrlOf(custom, "http://user@127.0.0.1:8080/v1")
        }

        // Non-editable cloud presets and requireHttps=true require HTTPS for all non-loopback hosts,
        // while allowing loopback HTTP for local test fixtures.
        for (nonLoopbackHttp in listOf(
            "http://api.openai.com/v1/chat/completions",
            "http://192.168.1.10:8080/v1/chat/completions",
            "http://10.0.0.5:8080/v1/chat/completions",
            "http://100.64.0.1:8080/v1/chat/completions",
            "http://ollama/v1/chat/completions",
        )) {
            assertThrows(nonLoopbackHttp, IllegalArgumentException::class.java) {
                LlmProviders.validateLlmEndpointUrl(nonLoopbackHttp, providerId = "openai", hasApiKey = false)
            }
            assertThrows(nonLoopbackHttp, IllegalArgumentException::class.java) {
                LlmProviders.validateLlmEndpointUrl(
                    nonLoopbackHttp,
                    providerId = "custom",
                    hasApiKey = false,
                    requireHttps = true,
                )
            }
        }
        for (loopbackHttp in listOf(
            "http://127.0.0.1:8080/v1/chat/completions",
            "http://127.0.1.2:8080/v1/chat/completions",
            "http://localhost:8080/v1/chat/completions",
            "http://[::1]:8080/v1/chat/completions",
        )) {
            LlmProviders.validateLlmEndpointUrl(loopbackHttp, providerId = "deepseek", hasApiKey = true)
            LlmProviders.validateLlmEndpointUrl(
                loopbackHttp,
                providerId = "custom",
                hasApiKey = true,
                requireHttps = true,
            )
        }

        // Editable providers allow cleartext only to loopback/private/LAN/VPN hosts regardless of API key.
        for (privateHttp in listOf(
            "http://127.0.0.1:8080/v1/chat/completions",
            "http://localhost:8080/v1/chat/completions",
            "http://[::1]:8080/v1/chat/completions",
            "http://10.0.0.1:8080/v1/chat/completions",
            "http://172.16.0.1:8080/v1/chat/completions",
            "http://172.31.255.254:8080/v1/chat/completions",
            "http://192.168.1.50:8080/v1/chat/completions",
            "http://169.254.1.1:8080/v1/chat/completions",
            "http://[fe80::1]:8080/v1/chat/completions",
            "http://[fc00::1]:8080/v1/chat/completions",
            "http://[fd12:3456::1]:8080/v1/chat/completions",
            "http://100.64.0.1:8080/v1/chat/completions",
            "http://100.127.255.254:8080/v1/chat/completions",
            "http://llm.local:8080/v1/chat/completions",
            "http://llm.internal:8080/v1/chat/completions",
            "http://llm.lan:8080/v1/chat/completions",
            "http://llm.home.arpa:8080/v1/chat/completions",
            "http://box.tailnet.ts.net:8080/v1/chat/completions",
            "http://sakura:8080/v1/chat/completions",
        )) {
            LlmProviders.validateLlmEndpointUrl(privateHttp, providerId = "custom", hasApiKey = true)
            LlmProviders.validateLlmEndpointUrl(privateHttp, providerId = "custom", hasApiKey = false)
            LlmProviders.validateLlmEndpointUrl(privateHttp, providerId = "sakura", hasApiKey = true)
            LlmProviders.validateLlmEndpointUrl(privateHttp, providerId = "sakura", hasApiKey = false)
        }
        for (publicHttp in listOf(
            "http://api.example.invalid/v1/chat/completions",
            "http://8.8.8.8/v1/chat/completions",
            "http://172.15.255.255/v1/chat/completions",
            "http://172.32.0.1/v1/chat/completions",
            "http://100.63.255.255/v1/chat/completions",
            "http://100.128.0.1/v1/chat/completions",
            "http://[2001:4860:4860::8888]/v1/chat/completions",
            "http://0.0.0.0/v1/chat/completions",
            "http://localhost.example.invalid/v1/chat/completions",
            "http://127.0.0.1.example.invalid/v1/chat/completions",
        )) {
            assertThrows(publicHttp, IllegalArgumentException::class.java) {
                LlmProviders.validateLlmEndpointUrl(publicHttp, providerId = "custom", hasApiKey = true)
            }
            assertThrows(publicHttp, IllegalArgumentException::class.java) {
                LlmProviders.validateLlmEndpointUrl(publicHttp, providerId = "custom", hasApiKey = false)
            }
            assertThrows(publicHttp, IllegalArgumentException::class.java) {
                LlmProviders.validateLlmEndpointUrl(publicHttp, providerId = "sakura", hasApiKey = true)
            }
            assertThrows(publicHttp, IllegalArgumentException::class.java) {
                LlmProviders.validateLlmEndpointUrl(publicHttp, providerId = "sakura", hasApiKey = false)
            }
            // HTTPS is always accepted for public hosts.
            LlmProviders.validateLlmEndpointUrl(
                publicHttp.replaceFirst("http://", "https://"),
                providerId = "custom",
                hasApiKey = true,
            )
            LlmProviders.validateLlmEndpointUrl(
                publicHttp.replaceFirst("http://", "https://"),
                providerId = "custom",
                hasApiKey = false,
            )
        }
    }

    @Test
    fun translatorRejectsCleartextPublicHostWithApiKeyBeforeNetwork(): Unit = runBlocking {
        val cfg = TranslatorConfig(
            provider = "custom",
            apiBase = "http://api.example.invalid/v1/chat/completions",
            model = "synthetic-model",
            fromLangName = "Japanese",
            toLangName = "Korean",
            sampleSource = "",
            sampleTarget = "",
        )
        val result = LlmTranslator("synthetic-api-key", cfg).use { translator ->
            withTimeout(CALL_DEADLINE_MS) { translator.translateDetailed(listOf("合成文です。")) }
        }
        assertEquals("IllegalArgumentException", result.error)
        assertEquals(ProcessingFailure(ProcessingStage.TRANSLATE, FailureKind.UNKNOWN), result.failure)
    }

    @Test
    fun translatorRejectsCleartextPublicHostWithoutApiKeyBeforeNetwork(): Unit = runBlocking {
        val cfg = TranslatorConfig(
            provider = "custom",
            apiBase = "http://api.example.invalid/v1/chat/completions",
            model = "synthetic-model",
            fromLangName = "Japanese",
            toLangName = "Korean",
            sampleSource = "",
            sampleTarget = "",
        )
        val result = LlmTranslator("", cfg).use { translator ->
            withTimeout(CALL_DEADLINE_MS) { translator.translateDetailed(listOf("合成文です。")) }
        }
        assertEquals("IllegalArgumentException", result.error)
        assertEquals(ProcessingFailure(ProcessingStage.TRANSLATE, FailureKind.UNKNOWN), result.failure)
    }

    @Test
    fun appendJsonStringEscapesLoneSurrogatesAndPreservesValidPairsOnWire(): Unit = runBlocking {
        val queries = listOf("合成文です。")
        LoopbackServer(listOf(400 to """{"error":{"message":"synthetic bad request"}}""")).use { server ->
            val modelWithSurrogates = "m-\uD83D\uDE00-\uD800-\uDC00-end"
            val cfg = TranslatorConfig(
                provider = "custom",
                apiBase = server.url,
                model = modelWithSurrogates,
                fromLangName = "Japanese",
                toLangName = "Korean",
                sampleSource = "",
                sampleTarget = "",
            )
            LlmTranslator("", cfg).use { translator ->
                withTimeout(CALL_DEADLINE_MS) { translator.translateDetailed(queries) }
            }
            server.assertFinished()
            assertEquals(1, server.bodies.size)
            val wire = server.bodies[0]
            assertTrue("Valid emoji pair must be preserved: $wire", wire.contains("\"model\":\"m-\uD83D\uDE00-\\ud800-\\udc00-end\""))
            assertFalse("Lone surrogates must not become U+FFFD: $wire", wire.contains('\uFFFD'))
        }
    }

    @Test
    fun deeplyNestedJsonResponsesFailWithInvalidResponseWithoutStackOverflow(): Unit = runBlocking {
        val deepArray = "[".repeat(10_000) + "]".repeat(10_000)
        val deepObject = "{\"a\":".repeat(10_000) + "1" + "}".repeat(10_000)
        assertThrows(IllegalArgumentException::class.java) { checkJsonNestingDepth(deepArray) }
        assertThrows(IllegalArgumentException::class.java) { checkJsonNestingDepth(deepObject) }
        // Strings containing thousands of brackets do not count toward nesting depth.
        checkJsonNestingDepth("{\"text\":\"${"[".repeat(5_000)}\\\"[[[\"}")
        checkJsonNestingDepth("[".repeat(64) + "]".repeat(64))
        assertThrows(IllegalArgumentException::class.java) {
            checkJsonNestingDepth("[".repeat(65) + "]".repeat(65))
        }

        // LlmTranslator returns FailureKind.INVALID_RESPONSE instead of StackOverflowError.
        LoopbackServer(listOf(200 to deepObject)).use { server ->
            val cfg = TranslatorConfig(
                provider = "custom",
                apiBase = server.url,
                model = "synthetic-model",
                fromLangName = "Japanese",
                toLangName = "Korean",
                sampleSource = "",
                sampleTarget = "",
            )
            val result = LlmTranslator("", cfg).use { translator ->
                withTimeout(CALL_DEADLINE_MS) { translator.translateDetailed(listOf("一行目")) }
            }
            server.assertFinished()
            assertEquals(ProcessingFailure(ProcessingStage.TRANSLATE, FailureKind.INVALID_RESPONSE), result.failure)
            assertEquals(listOf("一行目"), result.translations)
        }

        for (source in listOf(ModelSource.OPENAI, ModelSource.GEMINI)) {
            val result = fetchModels(source, deepArray)
            assertEquals(FailureKind.INVALID_RESPONSE, result.failure)
            assertTrue(result.models.isEmpty())
        }
    }

    @Test
    fun modelDiscoveryRejectsConcatenatedListsForBothProviders(): Unit = runBlocking {
        val responses = mapOf(
            ModelSource.OPENAI to """{"data":[{"id":"sample"}]}""",
            ModelSource.GEMINI to """{"models":[{"name":"models/sample","supportedGenerationMethods":["generateContent"]}]}""",
        )
        for ((source, response) in responses) {
            val failed = fetchModels(source, response + response)
            assertEquals(FailureKind.INVALID_RESPONSE, failed.failure)
            assertTrue(failed.models.isEmpty())
            val accepted = fetchModels(source, response + "\r\n")
            assertNull(accepted.failure)
            assertEquals(listOf("sample"), accepted.models.map { it.id })
        }
    }

    private suspend fun fetchModels(source: ModelSource, body: String): LlmModels.ListResult {
        val client = OkHttpClient.Builder()
            .addInterceptor { chain ->
                Response.Builder()
                    .request(chain.request())
                    .protocol(Protocol.HTTP_1_1)
                    .code(200)
                    .message("OK")
                    .body(body.toResponseBody())
                    .build()
            }
            .build()
        try {
            return LlmModels.listDetailed("https://example.test/v1/models", source, "", client)
        } finally {
            client.dispatcher.executorService.shutdownNow()
            client.connectionPool.evictAll()
        }
    }

    @Test
    fun llmModelsRejectsUnsafeCleartextAndCredentialUrlsBeforeTransport(): Unit = runBlocking {
        var calls = 0
        val client = OkHttpClient.Builder()
            .addInterceptor {
                calls++
                error("Unsafe URL must not reach transport")
            }
            .build()
        try {
            val geminiPublicHttp = LlmModels.listDetailed(
                "http://generativelanguage.example.com/v1beta/models",
                ModelSource.GEMINI,
                "",
                client,
            )
            assertTrue(geminiPublicHttp.models.isEmpty())
            assertEquals(FailureKind.UNKNOWN, geminiPublicHttp.failure)

            val openAiPublicHttpWithKey = LlmModels.listDetailed(
                "http://api.example.invalid/v1/models",
                ModelSource.OPENAI,
                "synthetic-key",
                client,
            )
            assertTrue(openAiPublicHttpWithKey.models.isEmpty())
            assertEquals(FailureKind.UNKNOWN, openAiPublicHttpWithKey.failure)

            val openAiPublicHttpWithoutKey = LlmModels.listDetailed(
                "http://api.example.invalid/v1/models",
                ModelSource.OPENAI,
                "",
                client,
            )
            assertTrue(openAiPublicHttpWithoutKey.models.isEmpty())
            assertEquals(FailureKind.UNKNOWN, openAiPublicHttpWithoutKey.failure)

            val embeddedCreds = LlmModels.listDetailed(
                "https://user:pass@api.example.com/v1/models",
                ModelSource.OPENAI,
                "",
                client,
            )
            assertTrue(embeddedCreds.models.isEmpty())
            assertEquals(FailureKind.UNKNOWN, embeddedCreds.failure)
            assertEquals(0, calls)
        } finally {
            client.dispatcher.executorService.shutdownNow()
            client.connectionPool.evictAll()
        }
    }

    @Test
    fun thinkingRejectedCacheIsBoundedAndNormalizedWithoutQueryStrings() {
        val cacheField = LlmTranslator::class.java.getDeclaredField("thinkingRejected").apply { isAccessible = true }
        @Suppress("UNCHECKED_CAST")
        val cache = cacheField.get(null) as MutableSet<String>
        synchronized(cache) {
            cache.clear()
        }
        try {
            val urlA = LlmProviders.validateLlmEndpointUrl(
                "https://api.example.test/v1/chat/completions?secret=token1",
                providerId = "custom",
                hasApiKey = true,
            )
            val normalizedKey = "${urlA.scheme}://${urlA.host}:${urlA.port}${urlA.encodedPath}|custom|m0"
            assertFalse(normalizedKey.contains("secret"))
            LlmTranslator.rememberThinkingRejected(normalizedKey)
            for (i in 1..150) {
                LlmTranslator.rememberThinkingRejected(
                    "https://api.example.test:443/v1/chat/completions|custom|m$i",
                )
            }
            val size = synchronized(cache) { cache.size }
            assertEquals(128, size)
            assertFalse(LlmTranslator.isThinkingRejected(normalizedKey))
            assertTrue(
                LlmTranslator.isThinkingRejected(
                    "https://api.example.test:443/v1/chat/completions|custom|m150",
                ),
            )
        } finally {
            synchronized(cache) {
                cache.clear()
            }
        }
    }

    @Test
    fun translatorAndModelsNeverFollowRedirectsOrForwardCredentials(): Unit = runBlocking {
        val targetHit = AtomicBoolean(false)
        ServerSocket(0, 4, InetAddress.getByName("127.0.0.1")).use { target ->
            val targetUrl = "http://127.0.0.1:${target.localPort}/stolen"
            val targetThread = thread(isDaemon = true) {
                runCatching {
                    target.soTimeout = 1_500
                    target.accept().use {
                        targetHit.set(true)
                    }
                }
            }
            try {
                // 1. LlmTranslator must not follow 302 redirects
                ServerSocket(0, 4, InetAddress.getByName("127.0.0.1")).use { redirector ->
                    val redirThread = thread(isDaemon = true) {
                        runCatching {
                            redirector.soTimeout = SOCKET_TIMEOUT_MS
                            redirector.accept().use { socket ->
                                val reader = socket.getInputStream().bufferedReader()
                                while (!reader.readLine().isNullOrEmpty()) { }
                                val resp = "HTTP/1.1 302 Found\r\nLocation: $targetUrl\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                                socket.getOutputStream().write(resp.toByteArray(Charsets.US_ASCII))
                                socket.getOutputStream().flush()
                            }
                        }
                    }
                    val cfg = TranslatorConfig(
                        provider = "custom",
                        apiBase = "http://127.0.0.1:${redirector.localPort}/v1/chat/completions",
                        model = "synthetic-model",
                    )
                    val result = LlmTranslator("secret-bearer-token", cfg).use { translator ->
                        withTimeout(CALL_DEADLINE_MS) { translator.translateDetailed(listOf("一行目")) }
                    }
                    redirThread.join(SERVER_DEADLINE_MS)
                    assertEquals("HTTP 302", result.error)
                    assertEquals(ProcessingFailure(ProcessingStage.TRANSLATE, FailureKind.HTTP_REQUEST), result.failure)
                    assertFalse("LlmTranslator must never follow redirects", targetHit.get())
                }

                // 2. LlmModels must refuse redirects even if caller injects a redirecting OkHttpClient
                ServerSocket(0, 4, InetAddress.getByName("127.0.0.1")).use { redirector ->
                    val redirThread = thread(isDaemon = true) {
                        runCatching {
                            redirector.soTimeout = SOCKET_TIMEOUT_MS
                            redirector.accept().use { socket ->
                                val reader = socket.getInputStream().bufferedReader()
                                while (!reader.readLine().isNullOrEmpty()) { }
                                val resp = "HTTP/1.1 307 Temporary Redirect\r\nLocation: $targetUrl\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                                socket.getOutputStream().write(resp.toByteArray(Charsets.US_ASCII))
                                socket.getOutputStream().flush()
                            }
                        }
                    }
                    val redirectingClient = OkHttpClient.Builder()
                        .followRedirects(true)
                        .followSslRedirects(true)
                        .build()
                    try {
                        val listResult = withTimeout(CALL_DEADLINE_MS) {
                            LlmModels.listDetailed(
                                "http://127.0.0.1:${redirector.localPort}/v1/models",
                                ModelSource.OPENAI,
                                "secret-bearer-token",
                                redirectingClient,
                            )
                        }
                        redirThread.join(SERVER_DEADLINE_MS)
                        assertTrue(listResult.models.isEmpty())
                        assertFalse("LlmModels must never follow redirects", targetHit.get())
                    } finally {
                        redirectingClient.dispatcher.executorService.shutdownNow()
                        redirectingClient.connectionPool.evictAll()
                    }
                }
            } finally {
                target.close()
                targetThread.join(SERVER_DEADLINE_MS)
            }
        }
    }

    @Test
    fun modelDiscoveryRejectsControlCharsOversizedIdsAndCapsModelCount(): Unit = runBlocking {
        val invalidOnly = """{"data":[{"id":"bad\nid"},{"id":"${"x".repeat(300)}"}]}"""
        val invalidResult = fetchModels(ModelSource.OPENAI, invalidOnly)
        assertEquals(FailureKind.INVALID_RESPONSE, invalidResult.failure)
        assertTrue(invalidResult.models.isEmpty())

        val mixed = """{"data":[{"id":"good-1"},{"id":"bad\u0007id"},{"id":"good-2"}]}"""
        val mixedResult = fetchModels(ModelSource.OPENAI, mixed)
        assertNull(mixedResult.failure)
        assertEquals(listOf("good-1", "good-2"), mixedResult.models.map { it.id })

        val manyEntries = (1..4200).joinToString(prefix = """{"data":[""", postfix = "]}") {
            """{"id":"m$it"}"""
        }
        val cappedResult = fetchModels(ModelSource.OPENAI, manyEntries)
        assertNull(cappedResult.failure)
        assertEquals(4096, cappedResult.models.size)
    }

    @Test
    fun translatorRejectsOversizedStreamingChunkedResponse(): Unit = runBlocking {
        ServerSocket(0, 4, InetAddress.getByName("127.0.0.1")).use { server ->
            val worker = thread(isDaemon = true) {
                runCatching {
                    server.soTimeout = SOCKET_TIMEOUT_MS
                    server.accept().use { socket ->
                        val reader = socket.getInputStream().bufferedReader()
                        while (!reader.readLine().isNullOrEmpty()) { }
                        val out = socket.getOutputStream()
                        out.write(
                            ("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n")
                                .toByteArray(Charsets.US_ASCII),
                        )
                        val chunk = "data: " + "a".repeat(8180) + "\n\n"
                        val chunkHeader = "${chunk.length.toString(16)}\r\n"
                        val chunkBytes = (chunkHeader + chunk + "\r\n").toByteArray(Charsets.US_ASCII)
                        repeat(160) {
                            out.write(chunkBytes)
                            out.flush()
                        }
                    }
                }
            }
            val cfg = TranslatorConfig(
                provider = "custom",
                apiBase = "http://127.0.0.1:${server.localPort}/v1/chat/completions",
                model = "synthetic-model",
            )
            val result = LlmTranslator("", cfg).use { translator ->
                withTimeout(CALL_DEADLINE_MS) { translator.translateDetailed(listOf("一行目")) }
            }
            worker.join(SERVER_DEADLINE_MS)
            assertEquals("HTTP response exceeds 1 MiB", result.error)
            assertEquals(ProcessingFailure(ProcessingStage.TRANSLATE, FailureKind.INVALID_RESPONSE), result.failure)
        }
    }

    private class LoopbackServer(private val replies: List<Pair<Int, String>>) : AutoCloseable {
        private val listener = ServerSocket(0, 4, InetAddress.getByName("127.0.0.1"))
        private val activeSocket = AtomicReference<Socket?>()
        private val closing = AtomicBoolean()
        private val finished = CountDownLatch(1)
        private val failure = AtomicReference<Throwable?>()
        val bodies = CopyOnWriteArrayList<String>()
        val url = "http://127.0.0.1:${listener.localPort}/v1/chat/completions"

        private val worker = thread(name = "llm-translator-jvm-test", isDaemon = true) {
            try {
                for ((status, bodyText) in replies) {
                    listener.soTimeout = SOCKET_TIMEOUT_MS
                    val socket = listener.accept()
                    activeSocket.set(socket)
                    if (closing.get()) socket.close()
                    try {
                        socket.use {
                            socket.soTimeout = SOCKET_TIMEOUT_MS
                            val input = socket.getInputStream().buffered()
                            bodies += readRequestBody(input)
                            val payload = bodyText.toByteArray(Charsets.UTF_8)
                            val headers = "HTTP/1.1 $status Synthetic\r\n" +
                                "Content-Type: application/json; charset=utf-8\r\n" +
                                "Content-Length: ${payload.size}\r\n" +
                                "Connection: close\r\n\r\n"
                            socket.getOutputStream().apply {
                                write(headers.toByteArray(Charsets.US_ASCII))
                                write(payload)
                                flush()
                            }
                        }
                    } finally {
                        activeSocket.compareAndSet(socket, null)
                    }
                }
            } catch (error: Throwable) {
                if (!closing.get()) failure.compareAndSet(null, error)
            } finally {
                try {
                    listener.close()
                } finally {
                    finished.countDown()
                }
            }
        }

        private fun readRequestBody(input: InputStream): String {
            fun readLine(): String {
                val out = ByteArrayOutputStream()
                while (true) {
                    val b = input.read()
                    check(b >= 0) { "Unexpected EOF while reading request headers" }
                    if (b == 10) return out.toString("UTF-8").trimEnd('\r')
                    out.write(b)
                }
            }
            check(readLine().startsWith("POST "))
            var contentLength = -1
            while (true) {
                val line = readLine()
                if (line.isEmpty()) break
                val colon = line.indexOf(':')
                if (colon > 0 && line.substring(0, colon).trim().lowercase(Locale.ROOT) == "content-length") {
                    contentLength = line.substring(colon + 1).trim().toInt()
                }
            }
            check(contentLength in 1..MAX_BODY_BYTES) { "Invalid Content-Length: $contentLength" }
            val bytes = ByteArray(contentLength)
            DataInputStream(input).readFully(bytes)
            return bytes.toString(Charsets.UTF_8)
        }

        fun assertFinished() {
            assertTrue("Loopback server did not finish", finished.await(SERVER_DEADLINE_MS, TimeUnit.MILLISECONDS))
            failure.get()?.let { throw AssertionError("Loopback server failed", it) }
        }

        override fun close() {
            closing.set(true)
            try {
                listener.close()
            } finally {
                try {
                    activeSocket.getAndSet(null)?.close()
                } finally {
                    worker.join(SERVER_DEADLINE_MS)
                }
            }
        }
    }

    private companion object {
        const val MAX_BODY_BYTES = 64 * 1024
        const val SOCKET_TIMEOUT_MS = 5_000
        const val CALL_DEADLINE_MS = 10_000L
        const val SERVER_DEADLINE_MS = 10_000L
    }
}
