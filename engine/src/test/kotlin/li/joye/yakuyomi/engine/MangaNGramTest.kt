package li.joye.yakuyomi.engine

import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.file.Files
import kotlin.math.ln

class MangaNGramTest {

    private fun doubleToFp16Short(value: Double): Short {
        val f = value.toFloat()
        val fbits = f.toRawBits()
        val sign = (fbits ushr 16) and 0x8000
        var exp = ((fbits ushr 23) and 0xFF) - 127 + 15
        var mant = fbits and 0x007FFFFF
        if (f == 0f) return sign.toShort()
        if (exp <= 0) {
            if (exp < -10) return sign.toShort()
            mant = (mant or 0x00800000) ushr (1 - exp)
            return (sign or ((mant + 0x1000) ushr 13)).toShort()
        } else if (exp >= 0x1F) {
            return (sign or 0x7C00).toShort()
        }
        return (sign or (exp shl 10) or ((mant + 0x1000) ushr 13)).toShort()
    }

    private fun buildSyntheticMng3Bytes(): ByteArray {
        // Vocab (1-based IDs): 1=BOS(\u0002), 2=EOS(\u0003), 3=あ, 4=り, 5=が, 6=と, 7=う, 8=か
        val vocab = intArrayOf(
            0x02,
            0x03,
            'あ'.code,
            'り'.code,
            'が'.code,
            'と'.code,
            'う'.code,
            'か'.code,
        )
        fun key1(t0: Long): Long = (1L shl 60) or t0
        fun key2(h1: Long, t0: Long): Long = (2L shl 60) or h1 or (t0 shl 12)
        fun key3(h0: Long, h1: Long, t0: Long): Long = (3L shl 60) or h0 or (h1 shl 12) or (t0 shl 24)

        val grams = listOf(
            key1(3L) to ln(0.20),
            key1(4L) to ln(0.15),
            key1(5L) to ln(0.20),
            key1(6L) to ln(0.15),
            key1(7L) to ln(0.15),
            key1(8L) to ln(0.01),
            key2(3L, 4L) to ln(0.85), // あ -> り
            key2(4L, 5L) to ln(0.92), // り -> が
            key2(5L, 6L) to ln(0.92), // が -> と
            key2(6L, 7L) to ln(0.92), // と -> う
            key3(3L, 4L, 5L) to ln(0.96), // あり -> が
            key3(4L, 5L, 6L) to ln(0.96), // りが -> と
            key3(5L, 6L, 7L) to ln(0.96), // がと -> う
            key3(6L, 7L, 2L) to ln(0.90), // とう -> EOS
        ).sortedWith { a, b -> java.lang.Long.compareUnsigned(a.first, b.first) }

        val contexts = listOf(
            (0L shl 60) to ln(0.15),
            ((1L shl 60) or 3L) to ln(0.10),
            ((1L shl 60) or 4L) to ln(0.05),
            ((2L shl 60) or 3L or (4L shl 12)) to ln(0.02),
            ((2L shl 60) or 4L or (8L shl 12)) to ln(0.01),
        ).sortedWith { a, b -> java.lang.Long.compareUnsigned(a.first, b.first) }

        val v = vocab.size
        val g = grams.size
        val c = contexts.size
        val totalSize = 28 + 4 * v + 10 * g + 10 * c
        val buf = ByteBuffer.allocate(totalSize).order(ByteOrder.LITTLE_ENDIAN)
        buf.put("MNG3DATA".toByteArray(Charsets.UTF_8))
        buf.putInt(1) // version
        buf.putInt(3) // order
        buf.putInt(v)
        buf.putInt(g)
        buf.putInt(c)
        for (cp in vocab) buf.putInt(cp)
        for ((k, _) in grams) buf.putLong(k)
        for ((_, logp) in grams) buf.putShort(doubleToFp16Short(logp))
        for ((k, _) in contexts) buf.putLong(k)
        for ((_, logp) in contexts) buf.putShort(doubleToFp16Short(logp))
        return buf.array()
    }

    private fun buildSyntheticMng3(): MangaNGram = MangaNGram.fromBytes(buildSyntheticMng3Bytes())

    @Test
    fun visuallyGatedArbiterSubstitutesUncertainDakutenWhileKeepingConfidentTokens() {
        val lm = buildSyntheticMng3()

        // Uncertain dakuten misread: "ありかとう" where "か" has p=0.46 (<0.9) and "が" has p=0.44 (>=0.25*0.46).
        val uncertain = listOf(
            listOf(MangaNGram.Choice("あ", 0.98)),
            listOf(MangaNGram.Choice("り", 0.97)),
            listOf(MangaNGram.Choice("か", 0.46), MangaNGram.Choice("が", 0.44)),
            listOf(MangaNGram.Choice("と", 0.96)),
            listOf(MangaNGram.Choice("う", 0.97)),
        )
        val fixed = lm.correct(uncertain)
        assertEquals(1, fixed.changedTokens)
        assertEquals("ありがとう", fixed.choices.joinToString("") { it.text })

        // Confident base token (p = 0.94 >= 0.90) is NEVER overridden by the LM.
        val confident = listOf(
            listOf(MangaNGram.Choice("あ", 0.98)),
            listOf(MangaNGram.Choice("り", 0.97)),
            listOf(MangaNGram.Choice("か", 0.94), MangaNGram.Choice("が", 0.05)),
            listOf(MangaNGram.Choice("と", 0.96)),
            listOf(MangaNGram.Choice("う", 0.97)),
        )
        val untouched = lm.correct(confident)
        assertEquals(0, untouched.changedTokens)
        assertEquals("ありかとう", untouched.choices.joinToString("") { it.text })
    }

    @Test
    fun rejectsMalformedMagicOrHeader() {
        assertThrows(IllegalArgumentException::class.java) {
            MangaNGram.fromBytes(ByteArray(32))
        }
    }

    @Test
    fun fromFileRejectsSymbolicLinks() {
        val dir = Files.createTempDirectory("manga-ngram-symlink").toFile()
        try {
            val target = File(dir, "real.bin").apply { writeBytes(buildSyntheticMng3Bytes()) }
            val link = File(dir, "link.bin")
            val symlinkSupported = runCatching { Files.createSymbolicLink(link.toPath(), target.toPath()) }.isSuccess
            assumeTrue("Filesystem does not allow creating symbolic links", symlinkSupported)

            // Regular file succeeds
            MangaNGram.fromFile(target)
            // Symbolic link pointing to the same valid payload must be rejected
            assertThrows(IllegalArgumentException::class.java) {
                MangaNGram.fromFile(link)
            }
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test
    fun loadsRealConvertedMangaNGramWhenArtifactIsPresent() {
        val realFile = File("../../../artifacts/aidoku-v2-models-20261213/out/manga_ngram_v03.bin")
        if (!realFile.isFile) return
        val lm = MangaNGram.fromFile(realFile)
        val result = lm.correct(
            listOf(
                listOf(MangaNGram.Choice("あ", 0.99)),
                listOf(MangaNGram.Choice("り", 0.99)),
                listOf(MangaNGram.Choice("か", 0.45), MangaNGram.Choice("が", 0.43)),
                listOf(MangaNGram.Choice("と", 0.99)),
                listOf(MangaNGram.Choice("う", 0.99)),
            ),
        )
        assertEquals(1, result.changedTokens)
        assertEquals("ありがとう", result.choices.joinToString("") { it.text })
    }
}
