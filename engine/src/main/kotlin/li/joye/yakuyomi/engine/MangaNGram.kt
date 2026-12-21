package li.joye.yakuyomi.engine

import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.file.Files
import java.nio.file.LinkOption
import java.nio.file.StandardOpenOption
import java.nio.file.attribute.BasicFileAttributes
import kotlin.math.ceil
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min

/**
 * Port of Aidoku V2 `NativeMangaNGram.swift` (`MNG3DATA` v1 binary format).
 * Visually-gated order-3 interpolated backoff character language model arbiter:
 * - Only substitutes uncertain (`p < 0.9`), visually plausible (`alt >= 0.25 * base`) single letters.
 * - Preserves greedy CTC token count and visual acceptance confidence.
 * - Never invents words or adds/drops tokens.
 */
class MangaNGram private constructor(
    private val ids: Map<String, Long>,
    private val gramKeys: LongArray,
    private val gramValuesFp16: ShortArray,
    private val contextKeys: LongArray,
    private val contextValuesFp16: ShortArray,
    private val vocabularySize: Int,
) {
    data class Choice(
        val text: String,
        val probability: Double,
    )

    data class Correction(
        val choices: List<Choice>,
        val changedTokens: Int,
    )

    fun correct(candidates: List<List<Choice>>): Correction {
        val original = candidates.mapNotNull { it.firstOrNull() }
        if (original.size != candidates.size || original.isEmpty() || original.size > 400) {
            return Correction(choices = original, changedTokens = 0)
        }
        fun mayChange(base: Choice): Boolean =
            base.probability < 0.9 && isLetter(base.text) && ids.containsKey(base.text)

        if (original.none(::mayChange)) {
            return Correction(choices = original, changedTokens = 0)
        }

        class Beam(
            val choices: List<Choice>,
            val h0: Long,
            val h1: Long,
            val score: Double,
            val changes: Int,
        )

        val weight = 0.25
        val maximumChanges = min(2, max(1, ceil(original.size.toDouble() * 0.15).toInt()))

        fun extend(beam: Beam, choice: Choice, changed: Boolean): Beam {
            val nextChoices = ArrayList<Choice>(beam.choices.size + 1)
            nextChoices.addAll(beam.choices)
            nextChoices.add(choice)
            var nextScore = beam.score + ln(max(1e-12, choice.probability))
            var prev0 = beam.h0
            var prev1 = beam.h1
            var cursor = 0
            val text = choice.text
            while (cursor < text.length) {
                val cp = text.codePointAt(cursor)
                val charCount = Character.charCount(cp)
                val chStr = text.substring(cursor, cursor + charCount)
                val token = ids[chStr] ?: 0L
                nextScore += weight * logProbability(token, prev0, prev1)
                prev0 = prev1
                prev1 = token
                cursor += charCount
            }
            return Beam(
                choices = nextChoices,
                h0 = prev0,
                h1 = prev1,
                score = nextScore,
                changes = beam.changes + if (changed) 1 else 0,
            )
        }

        var beams = listOf(Beam(emptyList(), h0 = 1L, h1 = 1L, score = 0.0, changes = 0))
        var greedy = beams[0]

        for (index in candidates.indices) {
            val choices = candidates[index]
            val base = original[index]
            greedy = extend(greedy, base, changed = false)
            val canChange = mayChange(base)
            val next = ArrayList<Beam>(beams.size * 4)
            for (beam in beams) {
                val limit = min(4, choices.size)
                for (rank in 0 until limit) {
                    val choice = choices[rank]
                    val changed = choice.text != base.text
                    if (!choice.probability.isFinite() || choice.probability <= 0.0) continue
                    if (changed) {
                        if (!canChange ||
                            beam.changes >= maximumChanges ||
                            choice.probability < base.probability * 0.25 ||
                            !isLetter(choice.text) ||
                            !ids.containsKey(choice.text)
                        ) {
                            continue
                        }
                    }
                    next.add(extend(beam, choice, changed = changed))
                }
            }
            next.sortWith { a, b ->
                if (a.score == b.score) {
                    a.changes.compareTo(b.changes)
                } else {
                    b.score.compareTo(a.score)
                }
            }
            beams = if (next.size <= 8) next else next.subList(0, 8).toList()
        }

        fun finalScore(beam: Beam): Double =
            beam.score + weight * logProbability(token = 2L, h0 = beam.h0, h1 = beam.h1)

        val winner = beams.maxByOrNull(::finalScore)
        if (winner == null || winner.changes <= 0 || finalScore(winner) < finalScore(greedy) + 0.35) {
            return Correction(choices = original, changedTokens = 0)
        }
        return Correction(choices = winner.choices, changedTokens = winner.changes)
    }

    private fun logProbability(token: Long, h0: Long, h1: Long): Double {
        var probability = 1.0 / vocabularySize.toDouble()
        // history always has 2 tokens (initialized to [1, 1] = [BOS, BOS]): orders 1, 2, 3.
        for (order in 1..3) {
            val packed: Long = when (order) {
                1 -> 0L
                2 -> h1
                else -> h0 or (h1 shl 12)
            }
            val key = (order.toLong() shl 60) or packed or (token shl (12 * (order - 1)))
            val context = ((order - 1).toLong() shl 60) or packed
            val seenLog = lookup(key, gramKeys, gramValuesFp16)
            val seen = if (seenLog.isNaN()) 0.0 else exp(seenLog)
            val backoffLog = lookup(context, contextKeys, contextValuesFp16)
            val backoff = if (backoffLog.isNaN()) 1.0 else exp(backoffLog)
            probability = seen + backoff * probability
        }
        return ln(max(1e-30, probability))
    }

    private fun lookup(key: Long, keys: LongArray, valuesFp16: ShortArray): Double {
        var low = 0
        var high = keys.size
        while (low < high) {
            val mid = (low + high) ushr 1
            if (java.lang.Long.compareUnsigned(keys[mid], key) < 0) {
                low = mid + 1
            } else {
                high = mid
            }
        }
        return if (low < keys.size && keys[low] == key) {
            fp16BitsToDouble(valuesFp16[low].toInt() and 0xFFFF)
        } else {
            Double.NaN
        }
    }

    private fun isLetter(text: String): Boolean {
        if (text.isEmpty()) return false
        val cp = text.codePointAt(0)
        if (Character.charCount(cp) != text.length) return false
        return when (Character.getType(cp).toByte()) {
            Character.UPPERCASE_LETTER,
            Character.LOWERCASE_LETTER,
            Character.TITLECASE_LETTER,
            Character.OTHER_LETTER,
            -> true
            else -> false
        }
    }

    companion object {
        private val MAGIC = "MNG3DATA".toByteArray(Charsets.UTF_8)
        private const val HEADER_BYTES = 28
        private const val MAX_BYTES = 32 * 1_048_576

        fun fromFile(file: File): MangaNGram {
            val path = file.toPath()
            val attrs = try {
                Files.readAttributes(path, BasicFileAttributes::class.java, LinkOption.NOFOLLOW_LINKS)
            } catch (_: Exception) {
                throw IllegalArgumentException("Invalid MangaNGram file: ${file.path}")
            }
            require(attrs.isRegularFile && !attrs.isSymbolicLink && attrs.size() in HEADER_BYTES.toLong()..MAX_BYTES.toLong()) {
                "Invalid MangaNGram file: ${file.path} (regular=${attrs.isRegularFile}, size=${attrs.size()})"
            }
            val bytes = Files.newInputStream(path, StandardOpenOption.READ, LinkOption.NOFOLLOW_LINKS).use { input ->
                val out = java.io.ByteArrayOutputStream(attrs.size().toInt().coerceIn(HEADER_BYTES, MAX_BYTES))
                val chunk = ByteArray(16 * 1024)
                var total = 0
                while (true) {
                    val read = input.read(chunk)
                    if (read <= 0) break
                    total += read
                    require(total <= MAX_BYTES) { "Malformed MNG3DATA size exceeds limit: >$MAX_BYTES" }
                    out.write(chunk, 0, read)
                }
                out.toByteArray()
            }
            return fromBytes(bytes)
        }

        fun fromBytes(bytes: ByteArray): MangaNGram {
            require(bytes.size in HEADER_BYTES..MAX_BYTES) {
                "Malformed MNG3DATA size: ${bytes.size}"
            }
            for (i in MAGIC.indices) {
                require(bytes[i] == MAGIC[i]) { "Malformed MNG3DATA magic header" }
            }
            val buf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
            buf.position(8)
            val version = buf.int
            val order = buf.int
            val v = buf.int
            val g = buf.int
            val c = buf.int
            require(
                version == 1 &&
                    order == 3 &&
                    v in 3 until 4096 &&
                    g in 0..1_000_000 &&
                    c in 0..500_000 &&
                    bytes.size.toLong() == HEADER_BYTES.toLong() + 4L * v + 10L * g + 10L * c,
            ) {
                "Malformed MNG3DATA header: version=$version order=$order v=$v g=$g c=$c size=${bytes.size}"
            }

            val characters = HashMap<String, Long>(v * 2)
            for (index in 0 until v) {
                val scalar = buf.int
                require(Character.isValidCodePoint(scalar) && (scalar !in 0xD800..0xDFFF)) {
                    "Malformed MNG3DATA code point at $index: $scalar"
                }
                val str = String(Character.toChars(scalar))
                characters[str] = (index + 1).toLong()
            }
            require(characters["\u0002"] == 1L && characters["\u0003"] == 2L) {
                "Malformed MNG3DATA BOS/EOS entries"
            }

            val gramKeys = LongArray(g) { buf.long }
            val gramValues = ShortArray(g) { buf.short }
            val contextKeys = LongArray(c) { buf.long }
            val contextValues = ShortArray(c) { buf.short }

            for (i in 0 until g) {
                val dv = fp16BitsToDouble(gramValues[i].toInt() and 0xFFFF)
                require(dv.isFinite() && dv <= 0.0) { "Malformed MNG3DATA gram value at $i: $dv" }
                if (i > 0) {
                    require(java.lang.Long.compareUnsigned(gramKeys[i - 1], gramKeys[i]) < 0) {
                        "Unsorted MNG3DATA gram keys at $i"
                    }
                }
            }
            for (i in 0 until c) {
                val dv = fp16BitsToDouble(contextValues[i].toInt() and 0xFFFF)
                require(dv.isFinite() && dv <= 0.0) { "Malformed MNG3DATA context value at $i: $dv" }
                if (i > 0) {
                    require(java.lang.Long.compareUnsigned(contextKeys[i - 1], contextKeys[i]) < 0) {
                        "Unsorted MNG3DATA context keys at $i"
                    }
                }
            }

            return MangaNGram(
                ids = characters,
                gramKeys = gramKeys,
                gramValuesFp16 = gramValues,
                contextKeys = contextKeys,
                contextValuesFp16 = contextValues,
                vocabularySize = v,
            )
        }

        /** IEEE-754 binary16 -> Double (exact, works identically on all Android API levels >= 26 and JVM 17+). */
        internal fun fp16BitsToDouble(bits: Int): Double {
            val sign = if ((bits and 0x8000) != 0) -1.0 else 1.0
            val exp = (bits ushr 10) and 0x1F
            val mant = bits and 0x03FF
            return when (exp) {
                0 -> if (mant == 0) {
                    if (sign < 0) -0.0 else 0.0
                } else {
                    sign * Math.scalb(mant.toDouble(), -24)
                }
                0x1F -> if (mant == 0) {
                    if (sign < 0) Double.NEGATIVE_INFINITY else Double.POSITIVE_INFINITY
                } else {
                    Double.NaN
                }
                else -> sign * Math.scalb((0x0400 or mant).toDouble(), exp - 25)
            }
        }
    }
}
