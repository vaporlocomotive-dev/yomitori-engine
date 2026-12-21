package li.joye.yakuyomi.engine

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import kotlinx.coroutines.yield
import okhttp3.HttpUrl.Companion.toHttpUrl
import okhttp3.Interceptor
import okhttp3.OkHttpClient
import okhttp3.Protocol
import okhttp3.Request
import okhttp3.Response
import okhttp3.ResponseBody
import okhttp3.ResponseBody.Companion.toResponseBody
import okio.Buffer
import okio.Source
import okio.Timeout
import okio.buffer
import org.junit.Assert.*
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.IOException
import java.lang.reflect.Proxy
import java.nio.file.Files
import java.security.MessageDigest
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger

class ModelDownloaderTest {
    private fun model(bytes: ByteArray, name: String = "ocr.bin", role: String = "ocr") = RemoteModel(
        role, name, "https://models.example/$name", bytes.size.toLong(),
        MessageDigest.getInstance("SHA-256").digest(bytes).joinToString("") { "%02x".format(it) },
    )

    private fun client(body: () -> ResponseBody) = OkHttpClient.Builder().addInterceptor { chain ->
        Response.Builder().request(chain.request()).protocol(Protocol.HTTP_1_1)
            .code(200).message("OK").body(body()).build()
    }.build()

    private fun routedClient(handler: (String) -> Pair<Int, ResponseBody>) = OkHttpClient.Builder().addInterceptor { chain ->
        val (code, body) = handler(chain.request().url.encodedPathSegments.last())
        Response.Builder().request(chain.request()).protocol(Protocol.HTTP_1_1)
            .code(code).message(if (code == 200) "OK" else "Error").body(body).build()
    }.build()

    private fun unknownLength(bytes: ByteArray) = object : ResponseBody() {
        private val data = Buffer().write(bytes)
        override fun contentType() = null
        override fun contentLength() = -1L
        override fun source() = data
    }

    @Test fun rejectsUnsafeMetadataBeforeNetworkOrFileMutation() = runBlocking {
        val valid = model(byteArrayOf(1, 2, 3))
        val invalid = listOf(
            valid.copy(name = "../escape.bin"), valid.copy(name = "a/b.bin"),
            valid.copy(name = "a\\b.bin"), valid.copy(name = "/absolute.bin"),
            valid.copy(size = 0), valid.copy(size = Long.MAX_VALUE), valid.copy(sha256 = "bad"),
            valid.copy(url = "http://models.example/ocr.bin"),
            valid.copy(url = "https://secret@models.example/ocr.bin"),
        )
        invalid.forEach { candidate ->
            assertThrows(IllegalArgumentException::class.java) { ModelDownloader.validateModels(listOf(candidate)) }
        }
        assertThrows(IllegalArgumentException::class.java) {
            ModelDownloader.validateModels(listOf(valid, valid.copy(name = "OCR.BIN")))
        }
        ModelDownloader.validateModels(listOf(valid))
    }

    @Test fun clampsOutOfRangeNumericRetryAfterFor503And408() {
        val beyondInt = (Int.MAX_VALUE.toLong() + 1).toString()
        for (code in listOf(503, 408)) {
            val response = Response.Builder()
                .request(okhttp3.Request.Builder().url("https://models.example/models.json").build())
                .protocol(Protocol.HTTP_1_1)
                .code(code)
                .message("Retry")
                .header("Retry-After", beyondInt)
                .body("".toResponseBody())
                .build()
            with(ModelDownloader) {
                val normalized = response.withBoundedRetryAfter()
                assertEquals(Int.MAX_VALUE.toString(), normalized.header("Retry-After"))
            }
        }
    }

    @Test fun corruptedResponsePreservesPreviousModel() = verifyRejected(byteArrayOf(7, 7, 7), false)

    @Test fun oversizedUnknownLengthResponsePreservesPreviousModel() = verifyRejected(byteArrayOf(1, 2, 3, 4), true)

    @Test fun truncatedUnknownLengthResponsePreservesPreviousModel() = verifyRejected(byteArrayOf(1), true)

    private fun verifyRejected(bytes: ByteArray, chunked: Boolean) = runBlocking {
        val dir = Files.createTempDirectory("model-download").toFile()
        val target = dir.resolve("ocr.bin").apply { writeBytes(byteArrayOf(9, 8)) }
        val http = client { if (chunked) unknownLength(bytes) else bytes.toResponseBody() }
        try {
            try {
                ModelDownloader.ensure(listOf(model(byteArrayOf(1, 2, 3))), dir, http)
                fail("Invalid response must fail")
            } catch (_: IllegalArgumentException) {
                assertArrayEquals(byteArrayOf(9, 8), target.readBytes())
                assertEquals(listOf("ocr.bin"), dir.list()!!.toList())
            }
        } finally {
            dir.deleteRecursively()
            http.dispatcher.executorService.shutdown()
            http.connectionPool.evictAll()
        }
    }

    @Test fun verifiedResponseReplacesOldModelAndNextCallSkipsNetwork() = runBlocking {
        val dir = Files.createTempDirectory("model-download").toFile()
        val bytes = byteArrayOf(1, 2, 3)
        val target = dir.resolve("ocr.bin").apply { writeBytes(byteArrayOf(9, 8)) }
        var requests = 0
        val http = client { requests++; unknownLength(bytes) }
        try {
            ModelDownloader.ensure(listOf(model(bytes)), dir, http)
            assertArrayEquals(bytes, target.readBytes())
            ModelDownloader.ensure(listOf(model(bytes)), dir, http)
            assertEquals(1, requests)
            assertEquals(listOf("ocr.bin"), dir.list()!!.toList())
        } finally {
            dir.deleteRecursively()
            http.dispatcher.executorService.shutdown()
            http.connectionPool.evictAll()
        }
    }

    @Test fun publishedFileIsReportedBeforeLaterFileFailureAndCacheIsNotReported() = runBlocking {
        val dir = Files.createTempDirectory("model-published").toFile()
        val fresh = byteArrayOf(1, 2, 3)
        val first = model(fresh).copy(name = "dictionary.bin")
        val second = model(fresh).copy(name = "detector.bin")
        val firstFile = dir.resolve(first.name).apply { writeBytes(byteArrayOf(9)) }
        val secondFile = dir.resolve(second.name).apply { writeBytes(byteArrayOf(8)) }
        val requests = AtomicInteger()
        val http = client { if (requests.incrementAndGet() == 1) fresh.toResponseBody() else byteArrayOf(7, 7, 7).toResponseBody() }
        val published = mutableListOf<String>()
        val progress = mutableListOf<ModelProgress>()
        try {
            try {
                ModelDownloader.ensure(listOf(first, second), dir, http, { published += it.name }, { progress += it })
                fail("The second file must fail checksum validation")
            } catch (_: IllegalArgumentException) {
                assertEquals(listOf(first.name), published)
                assertArrayEquals(fresh, firstFile.readBytes())
                assertArrayEquals(byteArrayOf(8), secondFile.readBytes())
                assertEquals(setOf(first.name, second.name), dir.list()!!.toSet())
                assertEquals(1, progress.filterIsInstance<ModelProgress.Done>().size)
            }
            published.clear()
            ModelDownloader.ensure(listOf(first), dir, http, { published += it.name }, {})
            assertTrue(published.isEmpty())
            assertEquals(2, requests.get())
        } finally {
            dir.deleteRecursively()
            http.dispatcher.executorService.shutdown()
            http.connectionPool.evictAll()
        }
    }

    @Test fun firstChecksumFailureDoesNotPublish() = runBlocking {
        val dir = Files.createTempDirectory("model-invalid").toFile()
        val old = byteArrayOf(9)
        val target = dir.resolve("ocr.bin").apply { writeBytes(old) }
        val http = client { byteArrayOf(7, 7, 7).toResponseBody() }
        val published = mutableListOf<String>()
        try {
            try {
                ModelDownloader.ensure(listOf(model(byteArrayOf(1, 2, 3))), dir, http, { published += it.name }, {})
                fail("The invalid file must fail checksum validation")
            } catch (_: IllegalArgumentException) {
                assertTrue(published.isEmpty())
                assertArrayEquals(old, target.readBytes())
                assertEquals(listOf("ocr.bin"), dir.list()!!.toList())
            }
        } finally {
            dir.deleteRecursively()
            http.dispatcher.executorService.shutdown()
            http.connectionPool.evictAll()
        }
    }

    @Test fun singleFileObserverCanWaitForAnotherThreadToReadPublishedBytes(): Unit = runBlocking {
        val dir = Files.createTempDirectory("single-model-reader").toFile()
        val bytes = byteArrayOf(1, 2, 3)
        val http = client { bytes.toResponseBody() }
        val reader = Executors.newSingleThreadExecutor()
        try {
            ModelDownloader.ensure(listOf(model(bytes)), dir, http, { published ->
                val read = reader.submit<ByteArray> {
                    ModelFileAccess.withStableNames { dir.resolve(published.name).readBytes() }
                }
                assertArrayEquals(bytes, read.get(5, TimeUnit.SECONDS))
            }, {})
        } finally {
            reader.shutdownNow()
            dir.deleteRecursively()
            http.dispatcher.executorService.shutdown()
            http.connectionPool.evictAll()
        }
    }

    @Test fun cancellationWaitsForPublishedFileObserverToFinish() = runBlocking {
        val dir = Files.createTempDirectory("model-cancel-published").toFile()
        val bytes = byteArrayOf(1, 2, 3)
        val http = client { bytes.toResponseBody() }
        val entered = CompletableDeferred<Unit>()
        val release = CountDownLatch(1)
        val published = AtomicInteger()
        try {
            val job = launch {
                ModelDownloader.ensure(listOf(model(bytes)), dir, http, {
                    entered.complete(Unit)
                    check(release.await(10, TimeUnit.SECONDS))
                    published.incrementAndGet()
                }, {})
            }
            withTimeout(10_000) { entered.await() }
            job.cancel()
            yield()
            assertFalse("Cancellation returned before the publication observer finished", job.isCompleted)
            release.countDown()
            withTimeout(10_000) { job.join() }
            assertTrue(job.isCancelled)
            assertEquals(1, published.get())
            assertArrayEquals(bytes, dir.resolve("ocr.bin").readBytes())
        } finally {
            release.countDown()
            dir.deleteRecursively()
            http.dispatcher.executorService.shutdown()
            http.connectionPool.evictAll()
        }
    }

    @Test fun cancellationBeforeMovePreservesPreviousFileWithoutPublication() = runBlocking {
        val dir = Files.createTempDirectory("model-cancel-verify").toFile()
        val old = byteArrayOf(9)
        val target = dir.resolve("ocr.bin").apply { writeBytes(old) }
        val http = client { byteArrayOf(1, 2, 3).toResponseBody() }
        val entered = CompletableDeferred<Unit>()
        val release = CountDownLatch(1)
        val published = AtomicInteger()
        try {
            val job = launch {
                ModelDownloader.ensure(listOf(model(byteArrayOf(1, 2, 3))), dir, http, { published.incrementAndGet() }) {
                    if (it is ModelProgress.Verifying) {
                        entered.complete(Unit)
                        check(release.await(10, TimeUnit.SECONDS))
                    }
                }
            }
            withTimeout(10_000) { entered.await() }
            job.cancel()
            yield()
            assertFalse("Cancellation returned before the file writer finished", job.isCompleted)
            release.countDown()
            withTimeout(10_000) { job.join() }
            assertTrue(job.isCancelled)
            assertEquals(0, published.get())
            assertArrayEquals(old, target.readBytes())
            assertEquals(listOf("ocr.bin"), dir.list()!!.toList())
        } finally {
            release.countDown()
            dir.deleteRecursively()
            http.dispatcher.executorService.shutdown()
            http.connectionPool.evictAll()
        }
    }

    @Test fun ncnnPairFailurePreservesOldPairReusesStagingAndCacheSkipsPublication() = runBlocking {
        val dir = Files.createTempDirectory("model-pair-update").toFile()
        val userFile = dir.resolve("user-note.txt").apply { writeBytes(byteArrayOf(42)) }
        val v1Param = "param-v1".toByteArray()
        val v1Bin = "bin-v1".toByteArray()
        val v2Param = "param-v2-updated".toByteArray()
        val v2Bin = "bin-v2-updated".toByteArray()
        val v1Models = listOf(
            model(v1Param, name = "detector.ncnn.param", role = "detector"),
            model(v1Bin, name = "detector.ncnn.bin", role = "detector"),
        )
        val v2Models = listOf(
            model(v2Param, name = "detector.ncnn.param", role = "detector"),
            model(v2Bin, name = "detector.ncnn.bin", role = "detector"),
        )
        val requested = CopyOnWriteArrayList<String>()
        var failBin = false
        var payloads = mapOf("detector.ncnn.param" to v1Param, "detector.ncnn.bin" to v1Bin)
        val http = routedClient { name ->
            requested += name
            if (failBin && name == "detector.ncnn.bin") 503 to ByteArray(0).toResponseBody()
            else 200 to payloads.getValue(name).toResponseBody()
        }
        val published = mutableListOf<String>()
        try {
            ModelDownloader.ensure(v1Models, dir, http, { published += it.name }, {})
            assertEquals(listOf("detector.ncnn.bin", "detector.ncnn.param"), published)

            published.clear()
            requested.clear()
            ModelDownloader.ensure(v1Models, dir, http, { published += it.name }, {})
            assertTrue(published.isEmpty())
            assertTrue(requested.isEmpty())

            payloads = mapOf("detector.ncnn.param" to v2Param, "detector.ncnn.bin" to v2Bin)
            failBin = true
            try {
                ModelDownloader.ensure(v2Models, dir, http, { published += it.name }, {})
                fail("Second file HTTP 503 must fail")
            } catch (error: RuntimeException) {
                assertEquals("HTTP 503", error.message)
            }
            assertTrue(published.isEmpty())
            assertEquals(listOf("detector.ncnn.param", "detector.ncnn.bin"), requested.toList())
            assertArrayEquals(v1Param, dir.resolve("detector.ncnn.param").readBytes())
            assertArrayEquals(v1Bin, dir.resolve("detector.ncnn.bin").readBytes())
            assertArrayEquals(byteArrayOf(42), userFile.readBytes())

            val stage = dir.resolve(".yakuyomi-update-detector.ncnn.param")
            val interruptedBody = java.io.File.createTempFile("detector.ncnn.bin.", ".part", stage)
            interruptedBody.writeBytes(byteArrayOf(11))
            failBin = false
            requested.clear()
            ModelDownloader.ensure(v2Models, dir, http, { published += it.name }) { progress ->
                if (progress is ModelProgress.Verifying && progress.name == "detector.ncnn.bin") {
                    assertFalse("An interrupted body must be removed before verifying a retry", interruptedBody.exists())
                }
            }
            assertEquals(listOf("detector.ncnn.bin"), requested.toList())
            assertEquals(listOf("detector.ncnn.bin", "detector.ncnn.param"), published)
            assertArrayEquals(v2Param, dir.resolve("detector.ncnn.param").readBytes())
            assertArrayEquals(v2Bin, dir.resolve("detector.ncnn.bin").readBytes())
            assertEquals(setOf("detector.ncnn.param", "detector.ncnn.bin", "user-note.txt"), dir.list()!!.toSet())

            published.clear()
            requested.clear()
            ModelDownloader.ensure(v2Models, dir, http, { published += it.name }, {})
            assertTrue(published.isEmpty())
            assertTrue(requested.isEmpty())
        } finally {
            dir.deleteRecursively()
            http.dispatcher.executorService.shutdown()
            http.connectionPool.evictAll()
        }
    }

    @Test fun mixedOcrHidesBaseDuringBinPublicationAndResumesWithoutRedownload() = runBlocking {
        val dir = Files.createTempDirectory("model-ocr-mixed").toFile()
        val baseName = "ocr_48px_ctc.ncnn.param"
        val mixedName = "ocr_48px_ctc_mixed.ncnn.param"
        val binName = "ocr_48px_ctc.ncnn.bin"
        val v1 = mapOf(
            baseName to "ocr-base-v1".toByteArray(),
            mixedName to "ocr-mixed-v1".toByteArray(),
            binName to "ocr-bin-v1".toByteArray(),
        )
        val v2 = mapOf(
            baseName to "ocr-base-v2".toByteArray(),
            mixedName to "ocr-mixed-v2".toByteArray(),
            binName to "ocr-bin-v2".toByteArray(),
        )
        v1.forEach { (name, bytes) -> dir.resolve(name).writeBytes(bytes) }
        val v2Models = listOf(
            model(v2.getValue(baseName), name = baseName, role = "ocr"),
            model(v2.getValue(mixedName), name = mixedName, role = "ocr"),
            model(v2.getValue(binName), name = binName, role = "ocr"),
        )
        val requested = CopyOnWriteArrayList<String>()
        val http = routedClient { name ->
            requested += name
            200 to v2.getValue(name).toResponseBody()
        }
        try {
            // Remove only the staged bin after all three files verify, forcing the first rename to fail.
            try {
                ModelDownloader.ensure(v2Models, dir, http, {}, { progress ->
                    if (progress is ModelProgress.Done && progress.name == binName) {
                        assertTrue(dir.resolve(".yakuyomi-update-$baseName/$binName").delete())
                    }
                })
                fail("Missing staged bin must abort publication")
            } catch (_: java.nio.file.NoSuchFileException) {
                v1.forEach { (name, bytes) -> assertArrayEquals(bytes, dir.resolve(name).readBytes()) }
            }
            val publishedFirst = mutableListOf<String>()
            try {
                ModelDownloader.ensure(v2Models, dir, http, { published ->
                    publishedFirst += published.name
                    if (published.name == binName) {
                        assertArrayEquals(v2.getValue(binName), dir.resolve(binName).readBytes())
                        assertFalse("Base param must stay hidden while bin is published", dir.resolve(baseName).exists())
                        throw IllegalStateException("Interrupted after bin publication")
                    }
                }, {})
                fail("Simulated interruption after bin publication must propagate")
            } catch (error: IllegalStateException) {
                assertEquals("Interrupted after bin publication", error.message)
            }
            assertEquals(listOf(binName), publishedFirst)
            assertArrayEquals(v2.getValue(binName), dir.resolve(binName).readBytes())
            assertFalse("Stale v1 base param must not be restored over v2 bin", dir.resolve(baseName).exists())

            assertFalse("Stale mixed param must stay hidden", dir.resolve(mixedName).exists())

            requested.clear()
            val publishedRetry = mutableListOf<String>()
            ModelDownloader.ensure(v2Models, dir, http, { publishedRetry += it.name }, {})
            assertTrue("Staged mixed/base params should be reused without HTTP", requested.isEmpty())
            assertEquals(listOf(mixedName, baseName), publishedRetry)
            v2.forEach { (name, bytes) -> assertArrayEquals(bytes, dir.resolve(name).readBytes()) }
            assertEquals(setOf(baseName, mixedName, binName), dir.list()!!.toSet())
        } finally {
            dir.deleteRecursively()
            http.dispatcher.executorService.shutdown()
            http.connectionPool.evictAll()
        }
    }

    @Test fun mixedOnlyInstallUpdatesItsParamAndSharedBinTogether() = runBlocking {
        val dir = Files.createTempDirectory("model-mixed-only").toFile()
        val param = "ocr_mixed.ncnn.param"
        val bin = "ocr.ncnn.bin"
        val contents = mapOf(param to byteArrayOf(1), bin to byteArrayOf(2))
        val http = routedClient { 200 to contents.getValue(it).toResponseBody() }
        try {
            for (name in contents.keys) dir.resolve(name).writeBytes(byteArrayOf(0))
            ModelDownloader.ensure(contents.map { (name, bytes) -> model(bytes, name) }, dir, http, {
                if (it.name == bin) assertFalse(dir.resolve(param).exists())
            }, {})
            assertEquals(contents.keys, dir.list()!!.toSet())
            for ((name, bytes) in contents) assertArrayEquals(bytes, dir.resolve(name).readBytes())
        } finally {
            dir.deleteRecursively()
            http.dispatcher.executorService.shutdown()
            http.connectionPool.evictAll()
        }
    }

    @Test fun cancellationBetweenVerificationChunksReleasesInstallLock() = runBlocking {
        val dir = Files.createTempDirectory("model-hash-cancel").toFile()
        val bytes = ByteArray(4 * 65536)
        val item = model(bytes)
        dir.resolve(item.name).writeBytes(bytes)
        val http = client { error("Unexpected download") }
        val firstChunk = CompletableDeferred<Unit>()
        val release = CountDownLatch(1)
        val checks = AtomicInteger()
        val events = CopyOnWriteArrayList<ModelProgress>()
        try {
            val job = launch {
                ModelDownloader.ensure(listOf(item), dir, http, { file, checkActive ->
                    ModelDownloader.sha256(file) {
                        if (checks.incrementAndGet() == 2) {
                            firstChunk.complete(Unit)
                            check(release.await(5, TimeUnit.SECONDS))
                        }
                        checkActive()
                    }
                }, {}, { events += it })
            }
            withTimeout(5_000) { firstChunk.await() }
            val retry = async { ModelDownloader.ensure(listOf(item), dir, http) }
            job.cancel()
            release.countDown()
            withTimeout(5_000) { job.join(); retry.await() }
            assertEquals(2, checks.get())
            assertTrue(job.isCancelled)
            assertTrue(events.isEmpty())
        } finally {
            release.countDown()
            dir.deleteRecursively()
            http.dispatcher.executorService.shutdown()
            http.connectionPool.evictAll()
        }
    }

    @Test fun concurrentCallsToSameDirectorySerializeWithoutRedundantDownloads() = runBlocking {
        val dir = Files.createTempDirectory("model-concurrent").toFile()
        val paramBytes = "param-v1".toByteArray()
        val binBytes = "bin-v1".toByteArray()
        val models = listOf(
            model(paramBytes, name = "detector.ncnn.param", role = "detector"),
            model(binBytes, name = "detector.ncnn.bin", role = "detector"),
        )
        val entered = CompletableDeferred<Unit>()
        val release = CountDownLatch(1)
        val held = AtomicBoolean(false)
        val requests = AtomicInteger()
        val http = routedClient { name ->
            requests.incrementAndGet()
            if (held.compareAndSet(false, true)) {
                entered.complete(Unit)
                check(release.await(10, TimeUnit.SECONDS))
            }
            200 to (if (name == "detector.ncnn.param") paramBytes else binBytes).toResponseBody()
        }
        try {
            val publishedA = CopyOnWriteArrayList<String>()
            val publishedB = CopyOnWriteArrayList<String>()
            val first = async { ModelDownloader.ensure(models, dir, http, { publishedA += it.name }, {}) }
            withTimeout(10_000) { entered.await() }
            val second = async { ModelDownloader.ensure(models, dir, http, { publishedB += it.name }, {}) }
            yield()
            release.countDown()
            withTimeout(10_000) { awaitAll(first, second) }
            assertEquals(2, requests.get())
            assertEquals(listOf("detector.ncnn.bin", "detector.ncnn.param"), publishedA.toList())
            assertTrue(publishedB.isEmpty())
            assertEquals(setOf("detector.ncnn.param", "detector.ncnn.bin"), dir.list()!!.toSet())
        } finally {
            release.countDown()
            dir.deleteRecursively()
            http.dispatcher.executorService.shutdown()
            http.connectionPool.evictAll()
        }
    }

    @Test fun rejectsSymlinksAtDirectoryTargetAndStaging() = runBlocking {
        val root = Files.createTempDirectory("model-symlink").toFile()
        val outsideDir = root.resolve("outside").apply { check(mkdir()) }
        val outsideFile = outsideDir.resolve("secret.bin").apply { writeBytes("keep".toByteArray()) }
        val linkDir = root.resolve("link-dir")
        val realDir = root.resolve("real-dir").apply { check(mkdir()) }
        val symlinkSupported = runCatching { Files.createSymbolicLink(linkDir.toPath(), outsideDir.toPath()) }.isSuccess
        val requests = AtomicInteger()
        val http = client { requests.incrementAndGet(); byteArrayOf(1, 2, 3).toResponseBody() }
        try {
            assumeTrue("Filesystem does not allow creating symbolic links", symlinkSupported)
            val single = model(byteArrayOf(1, 2, 3), name = "ocr.bin")
            try {
                ModelDownloader.ensure(listOf(single), linkDir, http)
                fail("Symlinked destination directory must fail")
            } catch (_: IllegalArgumentException) {
                assertEquals(0, requests.get())
            }

            val targetLink = realDir.resolve("ocr.bin")
            Files.createSymbolicLink(targetLink.toPath(), outsideFile.toPath())
            try {
                ModelDownloader.ensure(listOf(single), realDir, http)
                fail("Symlinked target file must fail")
            } catch (_: IllegalArgumentException) {
                assertEquals(0, requests.get())
                assertTrue(Files.isSymbolicLink(targetLink.toPath()))
                assertArrayEquals("keep".toByteArray(), outsideFile.readBytes())
            }
            Files.delete(targetLink.toPath())

            val pair = listOf(
                model("p".toByteArray(), name = "detector.param", role = "detector"),
                model("b".toByteArray(), name = "detector.bin", role = "detector"),
            )
            val stagePath = realDir.resolve(".yakuyomi-update-detector.param")
            Files.createSymbolicLink(stagePath.toPath(), outsideDir.toPath())
            try {
                ModelDownloader.ensure(pair, realDir, http)
                fail("Symlinked staging directory must fail")
            } catch (_: IllegalStateException) {
                assertEquals(0, requests.get())
                assertTrue(Files.isSymbolicLink(stagePath.toPath()))
            }
            Files.delete(stagePath.toPath())

            check(stagePath.mkdir())
            val stagedFileLink = stagePath.resolve("detector.param")
            Files.createSymbolicLink(stagedFileLink.toPath(), outsideFile.toPath())
            try {
                ModelDownloader.ensure(pair, realDir, http)
                fail("Symlinked staging file must fail")
            } catch (_: IllegalArgumentException) {
                assertEquals(0, requests.get())
                assertTrue(Files.isSymbolicLink(stagedFileLink.toPath()))
                assertArrayEquals("keep".toByteArray(), outsideFile.readBytes())
            }
        } finally {
            root.deleteRecursively()
            http.dispatcher.executorService.shutdown()
            http.connectionPool.evictAll()
        }
    }

    @Test fun manifestResponseSizeIsBoundedBeforeJsonParsing() = runBlocking {
        val http = client { unknownLength(ByteArray(1024 * 1024 + 1)) }
        try {
            try {
                ModelDownloader.fetchManifest("https://models.example/manifest.json", http)
                fail("Oversized manifest must fail")
            } catch (error: IllegalArgumentException) {
                assertEquals("Model manifest too large", error.message)
            }
        } finally {
            http.dispatcher.executorService.shutdown()
            http.connectionPool.evictAll()
        }
    }

    @Test fun cancellationDoesNotEmitFailedProgress() = runBlocking {
        val dir = Files.createTempDirectory("model-cancel").toFile()
        val payload = byteArrayOf(1, 2, 3, 4, 5, 6)
        val item = model(payload)
        val started = CompletableDeferred<Unit>()
        val release = CountDownLatch(1)
        val events = CopyOnWriteArrayList<ModelProgress>()
        val http = OkHttpClient.Builder().addInterceptor { chain ->
            started.complete(Unit)
            release.await(5, TimeUnit.SECONDS)
            Response.Builder()
                .request(chain.request())
                .protocol(Protocol.HTTP_1_1)
                .code(200)
                .message("OK")
                .body(payload.toResponseBody())
                .build()
        }.build()
        try {
            val job = launch {
                ModelDownloader.ensure(listOf(item), dir, http) { events += it }
            }
            withTimeout(5_000) { started.await() }
            job.cancel()
            job.join()
            assertTrue("Cancelled job should not finish", job.isCancelled)
            assertFalse(
                "Cancellation must not emit ModelProgress.Failed: $events",
                events.any { it is ModelProgress.Failed },
            )
        } finally {
            release.countDown()
            dir.deleteRecursively()
            http.dispatcher.executorService.shutdown()
            http.connectionPool.evictAll()
        }
    }

    @Test
    fun defaultManifestUrlIsPinnedToImmutableCommit() {
        assertEquals(
            "https://raw.githubusercontent.com/vaporlocomotive-dev/yomitori-engine/models-v6/models.json",
            ModelDownloader.DEFAULT_MANIFEST_URL,
        )
        assertFalse(ModelDownloader.DEFAULT_MANIFEST_URL.contains("/main/"))
    }

    @Test
    fun redirectHopValidationRejectsUnsafeUrlsAsIoExceptionAndBoundsManifestTimeouts(): Unit = runBlocking {
        val observedReadTimeoutMs = AtomicInteger(-1)
        val observedCallTimeoutMs = AtomicInteger(-1)
        val baseHttp = OkHttpClient.Builder()
            .followSslRedirects(true)
            .readTimeout(120, TimeUnit.SECONDS)
            .callTimeout(15, TimeUnit.MINUTES)
            .addInterceptor { chain ->
                observedReadTimeoutMs.set(chain.readTimeoutMillis())
                observedCallTimeoutMs.set(
                    TimeUnit.NANOSECONDS.toMillis(chain.call().timeout().timeoutNanos()).toInt(),
                )
                Response.Builder()
                    .request(chain.request())
                    .protocol(Protocol.HTTP_1_1)
                    .code(503)
                    .message("Unavailable")
                    .body("".toResponseBody())
                    .build()
            }
            .build()
        try {
            // Manifest fetch derives shorter timeouts and disables cross-scheme redirects.
            try {
                ModelDownloader.fetchManifest("https://models.example/models.json", baseHttp)
                fail("HTTP 503 manifest fetch must fail")
            } catch (error: RuntimeException) {
                assertEquals("HTTP 503", error.message)
            }
            assertEquals(20_000, observedReadTimeoutMs.get())
            assertEquals(30_000, observedCallTimeoutMs.get())

            val derivedManifest = ModelDownloader.manifestClientFor(baseHttp)
            val derivedDownload = ModelDownloader.downloadClientFor(baseHttp)
            assertFalse(derivedManifest.followSslRedirects)
            assertFalse(derivedDownload.followSslRedirects)
            assertEquals(30_000, derivedManifest.callTimeoutMillis)
            assertEquals(20_000, derivedManifest.readTimeoutMillis)

            val unsafeTargets = listOf(
                "https://user:pass@objects.githubusercontent.com/model.bin",
                "https://user@objects.githubusercontent.com/model.bin",
                "https://objects.githubusercontent.com/model.bin#frag",
                "http://objects.githubusercontent.com/model.bin",
            )
            for (derived in listOf(derivedManifest, derivedDownload)) {
                assertTrue(derived.networkInterceptors.isNotEmpty())
                val guard = derived.networkInterceptors.last()
                for (unsafe in unsafeTargets) {
                    var proceeded = 0
                    val request = Request.Builder().url(unsafe.toHttpUrl()).get().build()
                    val chain = fakeChain(request) {
                        proceeded++
                        Response.Builder()
                            .request(request)
                            .protocol(Protocol.HTTP_1_1)
                            .code(200)
                            .message("OK")
                            .body("".toResponseBody())
                            .build()
                    }
                    assertThrows(unsafe, IOException::class.java) {
                        guard.intercept(chain)
                    }
                    assertEquals("Unsafe redirect hop must not proceed: $unsafe", 0, proceeded)
                }

                var safeProceeded = 0
                val safeRequest = Request.Builder()
                    .url("https://objects.githubusercontent.com/model.bin")
                    .get()
                    .build()
                val safeChain = fakeChain(safeRequest) {
                    safeProceeded++
                    Response.Builder()
                        .request(safeRequest)
                        .protocol(Protocol.HTTP_1_1)
                        .code(200)
                        .message("OK")
                        .body("".toResponseBody())
                        .build()
                }
                guard.intercept(safeChain).close()
                assertEquals(1, safeProceeded)
            }
        } finally {
            baseHttp.dispatcher.executorService.shutdown()
            baseHttp.connectionPool.evictAll()
        }
    }

    @Test fun sha256RejectsSymbolicLinks() {
        val dir = Files.createTempDirectory("model-sha256-symlink").toFile()
        try {
            val target = dir.resolve("real.bin").apply { writeBytes("model-bytes".toByteArray()) }
            val link = dir.resolve("link.bin")
            val symlinkSupported = runCatching { Files.createSymbolicLink(link.toPath(), target.toPath()) }.isSuccess
            assumeTrue("Filesystem does not allow creating symbolic links", symlinkSupported)

            assertEquals(ModelDownloader.sha256(target), ModelDownloader.sha256(target))
            assertThrows(IllegalArgumentException::class.java) {
                ModelDownloader.sha256(link)
            }
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test fun midTransferIoFailureResumesViaHttp206RangeWithoutRewritingDownloadedBytes() = runBlocking {
        val dir = Files.createTempDirectory("model-range-resume").toFile()
        val payload = ByteArray(4096) { i -> ((i * 31 + 7) and 0xff).toByte() }
        val entry = model(payload)
        val requests = CopyOnWriteArrayList<String?>()
        val http = OkHttpClient.Builder().addInterceptor { chain ->
            val range = chain.request().header("Range")
            requests.add(range)
            if (range == null) {
                val firstHalf = payload.copyOfRange(0, 1500)
                val failingBody = object : ResponseBody() {
                    override fun contentType() = null
                    override fun contentLength() = payload.size.toLong()
                    override fun source(): okio.BufferedSource {
                        var sent = false
                        return object : Source {
                            override fun read(sink: Buffer, byteCount: Long): Long {
                                if (!sent) {
                                    sent = true
                                    sink.write(firstHalf)
                                    return firstHalf.size.toLong()
                                }
                                throw IOException("simulated mid-stream reset")
                            }

                            override fun timeout() = Timeout.NONE
                            override fun close() = Unit
                        }.buffer()
                    }
                }
                Response.Builder()
                    .request(chain.request())
                    .protocol(Protocol.HTTP_1_1)
                    .code(200)
                    .message("OK")
                    .body(failingBody)
                    .build()
            } else {
                assertEquals("bytes=1500-4095", range)
                val rest = payload.copyOfRange(1500, payload.size)
                Response.Builder()
                    .request(chain.request())
                    .protocol(Protocol.HTTP_1_1)
                    .code(206)
                    .message("Partial Content")
                    .header("Content-Range", "bytes 1500-4095/4096")
                    .body(rest.toResponseBody())
                    .build()
            }
        }.build()
        val progress = CopyOnWriteArrayList<ModelProgress>()
        val published = CopyOnWriteArrayList<String>()
        try {
            val out = ModelDownloader.ensure(
                models = listOf(entry),
                destDir = dir,
                httpClient = http,
                hash = ModelDownloader::sha256,
                onFilePublished = { published += it.name },
                onProgress = { progress += it },
                retryDelay = {},
            )
            assertEquals(listOf<String?>(null, "bytes=1500-4095"), requests)
            assertArrayEquals(payload, out.getValue(entry.role).readBytes())
            assertEquals(listOf(entry.name), published)
            assertEquals(setOf(entry.name), dir.list()!!.toSet())
            assertTrue(progress.any { it is ModelProgress.Verifying })
            assertTrue(progress.any { it is ModelProgress.Done })
        } finally {
            dir.deleteRecursively()
            http.dispatcher.executorService.shutdown()
            http.connectionPool.evictAll()
        }
    }

    @Test fun midTransferResumeFallsBackCleanlyWhenServerReturnsHttp200InsteadOf206() = runBlocking {
        val dir = Files.createTempDirectory("model-range-200").toFile()
        val payload = ByteArray(2048) { i -> ((i * 17 + 3) and 0xff).toByte() }
        val entry = model(payload)
        var callCount = 0
        val http = OkHttpClient.Builder().addInterceptor { chain ->
            callCount++
            if (callCount == 1) {
                val partialSource = object : Source {
                    var sent = false
                    override fun read(sink: Buffer, byteCount: Long): Long {
                        if (!sent) {
                            sent = true
                            sink.write(payload, 0, 512)
                            return 512L
                        }
                        throw IOException("simulated drop after 512 bytes")
                    }

                    override fun timeout() = Timeout.NONE
                    override fun close() = Unit
                }
                Response.Builder()
                    .request(chain.request())
                    .protocol(Protocol.HTTP_1_1)
                    .code(200)
                    .message("OK")
                    .body(object : ResponseBody() {
                        override fun contentType() = null
                        override fun contentLength() = payload.size.toLong()
                        override fun source() = partialSource.buffer()
                    })
                    .build()
            } else {
                Response.Builder()
                    .request(chain.request())
                    .protocol(Protocol.HTTP_1_1)
                    .code(200)
                    .message("OK")
                    .body(payload.toResponseBody())
                    .build()
            }
        }.build()
        try {
            val out = ModelDownloader.ensure(
                models = listOf(entry),
                destDir = dir,
                httpClient = http,
                hash = ModelDownloader::sha256,
                onFilePublished = {},
                onProgress = {},
                retryDelay = {},
            )
            assertEquals(2, callCount)
            assertArrayEquals(payload, out.getValue(entry.role).readBytes())
        } finally {
            dir.deleteRecursively()
            http.dispatcher.executorService.shutdown()
            http.connectionPool.evictAll()
        }
    }

    @Test fun mismatchedHttp206ContentRangeFailsClosedAndPreservesExistingModel() = runBlocking {
        val dir = Files.createTempDirectory("model-range-bad").toFile()
        val payload = ByteArray(1024) { 5 }
        val entry = model(payload)
        val existing = dir.resolve(entry.name).apply { writeBytes(byteArrayOf(9, 9, 9)) }
        var callCount = 0
        val http = OkHttpClient.Builder().addInterceptor { chain ->
            callCount++
            if (callCount == 1) {
                val partialSource = object : Source {
                    var sent = false
                    override fun read(sink: Buffer, byteCount: Long): Long {
                        if (!sent) {
                            sent = true
                            sink.write(payload, 0, 256)
                            return 256L
                        }
                        throw IOException("simulated drop")
                    }

                    override fun timeout() = Timeout.NONE
                    override fun close() = Unit
                }
                Response.Builder()
                    .request(chain.request())
                    .protocol(Protocol.HTTP_1_1)
                    .code(200)
                    .message("OK")
                    .body(object : ResponseBody() {
                        override fun contentType() = null
                        override fun contentLength() = payload.size.toLong()
                        override fun source() = partialSource.buffer()
                    })
                    .build()
            } else {
                Response.Builder()
                    .request(chain.request())
                    .protocol(Protocol.HTTP_1_1)
                    .code(206)
                    .message("Partial Content")
                    .header("Content-Range", "bytes 0-1023/1024")
                    .body(payload.copyOfRange(256, 1024).toResponseBody())
                    .build()
            }
        }.build()
        try {
            assertThrows(IllegalArgumentException::class.java) {
                runBlocking {
                    ModelDownloader.ensure(
                        models = listOf(entry),
                        destDir = dir,
                        httpClient = http,
                        hash = ModelDownloader::sha256,
                        onFilePublished = {},
                        onProgress = {},
                        retryDelay = {},
                    )
                }
            }
            assertEquals(2, callCount)
            assertArrayEquals(byteArrayOf(9, 9, 9), existing.readBytes())
            assertEquals(listOf(entry.name), dir.list()!!.toList())
        } finally {
            dir.deleteRecursively()
            http.dispatcher.executorService.shutdown()
            http.connectionPool.evictAll()
        }
    }

    @Test fun cancellationDuringTransferPropagatesImmediatelyWithoutRetryAndDeletesPartFile() = runBlocking {
        val dir = Files.createTempDirectory("model-range-cancel").toFile()
        val payload = ByteArray(4096) { i -> ((i * 11 + 5) and 0xff).toByte() }
        val entry = model(payload)
        val callCount = AtomicInteger(0)
        val retryCalled = AtomicBoolean(false)
        val secondReadEntered = CountDownLatch(1)
        val allowSecondRead = CountDownLatch(1)
        val http = OkHttpClient.Builder().addInterceptor { chain ->
            callCount.incrementAndGet()
            var chunk = 0
            val blockingSource = object : Source {
                override fun read(sink: Buffer, byteCount: Long): Long {
                    chunk++
                    return if (chunk == 1) {
                        sink.write(payload, 0, 1024)
                        1024L
                    } else {
                        secondReadEntered.countDown()
                        allowSecondRead.await(5, TimeUnit.SECONDS)
                        sink.write(payload, 1024, 1024)
                        1024L
                    }
                }

                override fun timeout() = Timeout.NONE
                override fun close() = Unit
            }
            Response.Builder()
                .request(chain.request())
                .protocol(Protocol.HTTP_1_1)
                .code(200)
                .message("OK")
                .body(object : ResponseBody() {
                    override fun contentType() = null
                    override fun contentLength() = payload.size.toLong()
                    override fun source() = blockingSource.buffer()
                })
                .build()
        }.build()
        try {
            val captured = CompletableDeferred<Throwable?>()
            val job = launch(Dispatchers.IO) {
                try {
                    ModelDownloader.ensure(
                        models = listOf(entry),
                        destDir = dir,
                        httpClient = http,
                        hash = ModelDownloader::sha256,
                        onFilePublished = {},
                        onProgress = {},
                        retryDelay = { retryCalled.set(true) },
                    )
                    captured.complete(null)
                } catch (t: Throwable) {
                    captured.complete(t)
                }
            }
            assertTrue(secondReadEntered.await(5, TimeUnit.SECONDS))
            assertTrue(dir.listFiles().orEmpty().any { it.name.startsWith("${entry.name}.") && it.name.endsWith(".part") })
            job.cancel()
            allowSecondRead.countDown()
            job.join()
            assertTrue(captured.await() is CancellationException)
            assertEquals(1, callCount.get())
            assertFalse(retryCalled.get())
            assertEquals(emptyList<String>(), dir.list()!!.toList())
        } finally {
            allowSecondRead.countDown()
            dir.deleteRecursively()
            http.dispatcher.executorService.shutdown()
            http.connectionPool.evictAll()
        }
    }

    @Test fun rangeRetryRejectsSymlinkSwappedPartFileWithoutWritingThroughLink() = runBlocking {
        val dir = Files.createTempDirectory("model-range-symlink-swap").toFile()
        val victim = Files.createTempFile("model-range-victim", ".bin").toFile().apply {
            writeBytes("UNTOUCHED-VICTIM".toByteArray())
        }
        val payload = ByteArray(4096) { i -> ((i * 23 + 3) and 0xff).toByte() }
        val entry = model(payload)
        val http = OkHttpClient.Builder().addInterceptor { chain ->
            val range = chain.request().header("Range")
            if (range == null) {
                val firstHalf = payload.copyOfRange(0, 1024)
                val failingBody = object : ResponseBody() {
                    override fun contentType() = null
                    override fun contentLength() = payload.size.toLong()
                    override fun source(): okio.BufferedSource {
                        var sent = false
                        return object : Source {
                            override fun read(sink: Buffer, byteCount: Long): Long {
                                if (!sent) {
                                    sent = true
                                    sink.write(firstHalf)
                                    return firstHalf.size.toLong()
                                }
                                throw IOException("simulated mid-stream reset")
                            }

                            override fun timeout() = Timeout.NONE
                            override fun close() = Unit
                        }.buffer()
                    }
                }
                Response.Builder()
                    .request(chain.request())
                    .protocol(Protocol.HTTP_1_1)
                    .code(200)
                    .message("OK")
                    .body(failingBody)
                    .build()
            } else {
                Response.Builder()
                    .request(chain.request())
                    .protocol(Protocol.HTTP_1_1)
                    .code(206)
                    .message("Partial Content")
                    .header("Content-Range", "bytes 1024-4095/4096")
                    .body(payload.copyOfRange(1024, payload.size).toResponseBody())
                    .build()
            }
        }.build()
        try {
            val probeLink = dir.resolve(".symlink-probe")
            val symlinkSupported = runCatching { Files.createSymbolicLink(probeLink.toPath(), victim.toPath()) }.isSuccess
            probeLink.delete()
            assumeTrue("Filesystem does not allow creating symbolic links", symlinkSupported)
            assertThrows(IllegalArgumentException::class.java) {
                runBlocking {
                    ModelDownloader.ensure(
                        models = listOf(entry),
                        destDir = dir,
                        httpClient = http,
                        hash = ModelDownloader::sha256,
                        onFilePublished = {},
                        onProgress = {},
                        retryDelay = {
                            val part = dir.listFiles().orEmpty().single { it.name.endsWith(".part") }
                            assertTrue(part.delete())
                            Files.createSymbolicLink(part.toPath(), victim.toPath())
                        },
                    )
                }
            }
            assertArrayEquals("UNTOUCHED-VICTIM".toByteArray(), victim.readBytes())
            assertFalse(dir.resolve(entry.name).exists())
        } finally {
            victim.delete()
            dir.deleteRecursively()
            http.dispatcher.executorService.shutdown()
            http.connectionPool.evictAll()
        }
    }

    @Test fun rangeRetryRejectsOnDiskTamperedPartFileBeforePublication() = runBlocking {
        val dir = Files.createTempDirectory("model-range-tamper").toFile()
        val payload = ByteArray(4096) { i -> ((i * 29 + 1) and 0xff).toByte() }
        val entry = model(payload)
        val existing = dir.resolve(entry.name).apply { writeBytes(byteArrayOf(7, 7, 7)) }
        val http = OkHttpClient.Builder().addInterceptor { chain ->
            val range = chain.request().header("Range")
            if (range == null) {
                val firstHalf = payload.copyOfRange(0, 1024)
                val failingBody = object : ResponseBody() {
                    override fun contentType() = null
                    override fun contentLength() = payload.size.toLong()
                    override fun source(): okio.BufferedSource {
                        var sent = false
                        return object : Source {
                            override fun read(sink: Buffer, byteCount: Long): Long {
                                if (!sent) {
                                    sent = true
                                    sink.write(firstHalf)
                                    return firstHalf.size.toLong()
                                }
                                throw IOException("simulated mid-stream reset")
                            }

                            override fun timeout() = Timeout.NONE
                            override fun close() = Unit
                        }.buffer()
                    }
                }
                Response.Builder()
                    .request(chain.request())
                    .protocol(Protocol.HTTP_1_1)
                    .code(200)
                    .message("OK")
                    .body(failingBody)
                    .build()
            } else {
                Response.Builder()
                    .request(chain.request())
                    .protocol(Protocol.HTTP_1_1)
                    .code(206)
                    .message("Partial Content")
                    .header("Content-Range", "bytes 1024-4095/4096")
                    .body(payload.copyOfRange(1024, payload.size).toResponseBody())
                    .build()
            }
        }.build()
        try {
            assertThrows(IllegalArgumentException::class.java) {
                runBlocking {
                    ModelDownloader.ensure(
                        models = listOf(entry),
                        destDir = dir,
                        httpClient = http,
                        hash = ModelDownloader::sha256,
                        onFilePublished = {},
                        onProgress = {},
                        retryDelay = {
                            val part = dir.listFiles().orEmpty().single { it.name.endsWith(".part") }
                            val bytes = part.readBytes()
                            bytes[0] = (bytes[0].toInt() xor 0xff).toByte()
                            part.writeBytes(bytes)
                        },
                    )
                }
            }
            assertArrayEquals(byteArrayOf(7, 7, 7), existing.readBytes())
            assertEquals(listOf(entry.name), dir.list()!!.toList())
        } finally {
            dir.deleteRecursively()
            http.dispatcher.executorService.shutdown()
            http.connectionPool.evictAll()
        }
    }

    private fun fakeChain(request: Request, onProceed: (Request) -> Response): Interceptor.Chain =
        Proxy.newProxyInstance(
            Interceptor.Chain::class.java.classLoader,
            arrayOf(Interceptor.Chain::class.java),
        ) { _, method, args ->
            when (method.name) {
                "request" -> request
                "proceed" -> onProceed(args[0] as Request)
                else -> throw UnsupportedOperationException("Unexpected chain call: ${method.name}")
            }
        } as Interceptor.Chain
}
