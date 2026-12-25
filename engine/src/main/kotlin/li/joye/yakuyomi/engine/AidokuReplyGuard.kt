package li.joye.yakuyomi.engine

import java.util.Locale
import kotlin.math.min

/**
 * Port of Aidoku V2 `TranslationHTTPCodec.decodingLeakedEscapes`, `PipelineReplyText`,
 * and `PipelineTranslationLengthCap`.
 *
 * NOTE: Do NOT call [AidokuTranslationLengthCap.capped] from `sanitizeModelTranslationArtifacts`,
 * `parseClassifiedTranslations`, or `TranslationResponseParser.parse` — Yomitori's
 * `ProcessingFailureTest` explicitly asserts 200,002-char pass-through there.
 * Apply only at post-parse reply application (Aidoku JSON path / `Pipeline.kt`).
 */
internal object AidokuReplyGuard {

    /**
     * Decodes JSON escapes a model double-encoded into literal text (`"\\uae68"` -> `"깨"`,
     * `"\\n"` -> newline). Only a single backslash escapes; `\u` must name a visible
     * non-ASCII scalar, `\n`/`\r\n` must not be followed by an ASCII letter or digit, and
     * an escape the source itself contains is kept.
     */
    fun decodingLeakedEscapes(text: String, source: String? = null): String {
        if (!text.contains('\\')) return text
        val n = text.length
        val out = StringBuilder(n)
        var i = 0
        var changed = false
        while (i < n) {
            if (text[i] != '\\') {
                out.append(text[i])
                i++
                continue
            }
            var run = 0
            while (i + run < n && text[i + run] == '\\') run++
            if (run == 1) {
                val decoded = decodeSingleEscape(text, i, source)
                if (decoded != null) {
                    out.append(decoded.first)
                    i += decoded.second
                    changed = true
                    continue
                }
            }
            out.append(text, i, i + run)
            i += run
        }
        return if (changed) out.toString() else text
    }

    private fun decodeSingleEscape(text: String, index: Int, source: String?): Pair<String, Int>? {
        if (index + 1 >= text.length) return null
        return when (text[index + 1]) {
            'u' -> {
                val high = hexValue(text, index + 2) ?: return null
                var value = high
                var length = 6
                if (high in 0xD800..0xDBFF) {
                    if (index + 11 >= text.length || text[index + 6] != '\\' || text[index + 7] != 'u') {
                        return null
                    }
                    val low = hexValue(text, index + 8) ?: return null
                    if (low !in 0xDC00..0xDFFF) return null
                    value = 0x10000 + ((high - 0xD800) shl 10) + (low - 0xDC00)
                    length = 12
                }
                if (value < 0xA0 || !Character.isValidCodePoint(value)) return null
                if (isNoncharacterCodePoint(value)) return null
                val type = Character.getType(value)
                if (
                    type == Character.CONTROL.toInt() ||
                    type == Character.FORMAT.toInt() ||
                    type == Character.SURROGATE.toInt() ||
                    type == Character.PRIVATE_USE.toInt() ||
                    type == Character.UNASSIGNED.toInt()
                ) {
                    return null
                }
                val literal = text.substring(index, index + length)
                if (source?.contains(literal) == true) return null
                String(Character.toChars(value)) to length
            }
            'n', 'r' -> {
                val crlf = text[index + 1] == 'r'
                if (crlf && !(index + 3 < text.length && text[index + 2] == '\\' && text[index + 3] == 'n')) {
                    return null
                }
                val length = if (crlf) 4 else 2
                if (index + length < text.length) {
                    val next = text[index + length]
                    if (next.code < 0x80 && (next in 'A'..'Z' || next in 'a'..'z' || next in '0'..'9')) {
                        return null
                    }
                }
                val literal = text.substring(index, index + length)
                if (source?.contains(literal) == true) return null
                "\n" to length
            }
            else -> null
        }
    }

    private fun hexValue(text: String, start: Int): Int? {
        if (start + 4 > text.length) return null
        var value = 0
        for (k in start until start + 4) {
            val c = text[k]
            val digit = when (c) {
                in '0'..'9' -> c - '0'
                in 'a'..'f' -> c - 'a' + 10
                in 'A'..'F' -> c - 'A' + 10
                else -> return null
            }
            value = (value shl 4) or digit
        }
        return value
    }

    private fun isNoncharacterCodePoint(cp: Int): Boolean =
        cp in 0xFDD0..0xFDEF || (cp and 0xFFFF) >= 0xFFFE

    /** Removes all Unicode whitespace and line-break characters (matches `PipelineTranslationReplay.normalized`). */
    fun normalizedNoWhitespace(text: String): String {
        if (text.isEmpty()) return ""
        val sb = StringBuilder(text.length)
        var i = 0
        while (i < text.length) {
            val cp = text.codePointAt(i)
            if (!Character.isWhitespace(cp) && cp != 0x00A0 && cp != 0x2007 && cp != 0x202F) {
                sb.appendCodePoint(cp)
            }
            i += Character.charCount(cp)
        }
        return sb.toString()
    }
}

/** Port of Aidoku V2 `PipelineReplyText`. */
internal object AidokuReplyText {
    private val KANA_MARK_REGEX = Regex(
        """(?<![\u3040-\u30FF\u3400-\u9FFF])[ぁぃぅぇぉっゃゅょゎァィゥェォッャュョヮ]+[\u3040-\u30FF]?(?![\u3040-\u30FF])""",
    )

    fun isKana(cp: Int): Boolean =
        cp in 0x3040..0x30FF || cp in 0xFF66..0xFF9D

    fun isJapanese(cp: Int): Boolean =
        isKana(cp) || cp in 0x3400..0x9FFF

    fun isHangul(cp: Int): Boolean =
        cp in 0xAC00..0xD7A3 || cp in 0x1100..0x11FF || cp in 0x3130..0x318F

    fun containsKana(text: String): Boolean {
        var i = 0
        while (i < text.length) {
            val cp = text.codePointAt(i)
            if (isKana(cp)) return true
            i += Character.charCount(cp)
        }
        return false
    }

    fun containsHangul(text: String): Boolean {
        var i = 0
        while (i < text.length) {
            val cp = text.codePointAt(i)
            if (isHangul(cp)) return true
            i += Character.charCount(cp)
        }
        return false
    }

    /**
     * Drops a source sound mark left in a reply (`"못 참겠어…っ"`, `"done…っと"`): a kana run
     * starting on a small kana with at most one more kana, not next to other kana or a kanji.
     */
    fun droppingKanaMarks(text: String): String {
        if (!containsKana(text)) return text
        return KANA_MARK_REGEX.replace(text, "")
    }

    private fun isKoreanTargetLanguage(target: String): Boolean {
        val norm = target.trim().lowercase(Locale.ROOT)
        return norm == "ko" ||
            norm == "korean" ||
            norm == "한국어" ||
            norm == "kor" ||
            norm.startsWith("ko-") ||
            norm.startsWith("ko_")
    }

    /**
     * Rejects Japanese prose re-punctuated by the provider when targeting Korean; exact copies,
     * short names, and quoted terms are preserved.
     */
    fun isUntranslatedJapaneseReply(source: String, translation: String, target: String): Boolean {
        if (!isKoreanTargetLanguage(target)) {
            return false
        }
        if (source.trim() == translation.trim()) return false
        if (containsCopiedJapaneseClause(source, translation)) return true
        var letterCount = 0
        var translationKana = 0
        var hasHangul = false
        var i = 0
        while (i < translation.length) {
            val cp = translation.codePointAt(i)
            if (Character.isAlphabetic(cp)) {
                letterCount++
                if (isKana(cp)) translationKana++
                if (isHangul(cp)) hasHangul = true
            }
            i += Character.charCount(cp)
        }
        if (letterCount < 20 || translationKana < 2 || hasHangul) return false
        var sourceKana = 0
        i = 0
        while (i < source.length) {
            val cp = source.codePointAt(i)
            if (isKana(cp)) sourceKana++
            i += Character.charCount(cp)
        }
        return sourceKana >= 2
    }

    internal fun containsCopiedJapaneseClause(source: String, translation: String): Boolean {
        fun normalizedJapanese(s: String): String {
            val sb = StringBuilder(s.length)
            var idx = 0
            while (idx < s.length) {
                val cp = s.codePointAt(idx)
                if (isJapanese(cp)) sb.appendCodePoint(cp)
                idx += Character.charCount(cp)
            }
            return sb.toString()
        }
        val sourceLetters = normalizedJapanese(source)
        fun copiedClause(run: String): Boolean {
            val text = run.trim()
            if (text.isEmpty()) return false
            val quotes = listOf("「" to "」", "『" to "』", "\"" to "\"", "“" to "”")
            for ((opening, closing) in quotes) {
                if (text.startsWith(opening) && text.endsWith(closing)) return false
            }
            val letters = normalizedJapanese(text)
            var jpCount = 0
            var hiraCount = 0
            var idx = 0
            while (idx < letters.length) {
                val cp = letters.codePointAt(idx)
                jpCount++
                if (cp in 0x3041..0x3096) hiraCount++
                idx += Character.charCount(cp)
            }
            return jpCount >= 10 && hiraCount >= 5 && sourceLetters.contains(letters)
        }
        val run = StringBuilder()
        var i = 0
        while (i < translation.length) {
            val cp = translation.codePointAt(i)
            val isPunct = isUnicodePunctuation(cp)
            if (isJapanese(cp) || Character.isWhitespace(cp) || isPunct) {
                run.appendCodePoint(cp)
            } else {
                if (copiedClause(run.toString())) return true
                run.setLength(0)
            }
            i += Character.charCount(cp)
        }
        return copiedClause(run.toString())
    }

    private fun isUnicodePunctuation(cp: Int): Boolean = when (Character.getType(cp).toByte()) {
        Character.CONNECTOR_PUNCTUATION,
        Character.DASH_PUNCTUATION,
        Character.START_PUNCTUATION,
        Character.END_PUNCTUATION,
        Character.INITIAL_QUOTE_PUNCTUATION,
        Character.FINAL_QUOTE_PUNCTUATION,
        Character.OTHER_PUNCTUATION,
        -> true
        else -> false
    }
}

/** Port of Aidoku V2 `PipelineTranslationLengthCap`. */
internal object AidokuTranslationLengthCap {
    const val MINIMUM_CHARACTERS = 256
    const val CHARACTERS_PER_SOURCE_CHARACTER = 8
    const val MAXIMUM_CHARACTERS = 4096

    /** Maximum translation length in grapheme clusters. */
    fun limit(sourceText: String): Int {
        val ceilingSource = MAXIMUM_CHARACTERS / CHARACTERS_PER_SOURCE_CHARACTER
        val sourceCount = if (sourceText.toByteArray(Charsets.UTF_8).size <= ceilingSource) {
            textClusters(sourceText).size
        } else {
            // Bound grapheme walk once we exceed ceilingSource clusters.
            val clusters = textClusters(sourceText.take(ceilingSource * 4))
            min(ceilingSource, clusters.size)
        }
        return min(MAXIMUM_CHARACTERS, maxOf(MINIMUM_CHARACTERS, sourceCount * CHARACTERS_PER_SOURCE_CHARACTER))
    }

    /**
     * Whether [translation] equals [source] (ignoring whitespace) and [source] has letters;
     * punctuation-only sources (`"……"`, `"!?"`) still paint.
     */
    fun copiesSource(translation: String, source: String): Boolean {
        val a = AidokuReplyGuard.normalizedNoWhitespace(translation)
        val b = AidokuReplyGuard.normalizedNoWhitespace(source)
        if (a.isEmpty() || a != b) return false
        var i = 0
        while (i < b.length) {
            val cp = b.codePointAt(i)
            if (Character.isLetter(cp)) return true
            i += Character.charCount(cp)
        }
        return false
    }

    /** [translation] unchanged when within limit, else its first `limit` grapheme clusters. */
    fun capped(translation: String, sourceText: String): String {
        val maxClusters = limit(sourceText)
        if (translation.toByteArray(Charsets.UTF_8).size <= maxClusters) return translation
        val clusters = textClusters(translation)
        if (clusters.size <= maxClusters) return translation
        return clusters.subList(0, maxClusters).joinToString("")
    }
}
