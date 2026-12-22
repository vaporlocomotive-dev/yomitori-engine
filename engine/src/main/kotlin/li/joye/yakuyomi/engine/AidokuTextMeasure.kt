package li.joye.yakuyomi.engine

import android.graphics.Paint
import android.graphics.Typeface
import android.os.Build
import kotlin.math.max

internal data class AidokuFontMetrics(
    val ascent: Double,
    val descent: Double,
)

/** Abstraction over platform text shaping/measurement so S9/S10 remain pure-JVM testable. */
internal interface AidokuTextMeasurer {
    fun metrics(): AidokuFontMetrics
    fun spaceWidth(bold: Boolean): Double
    fun measureWidth(text: String, bold: Boolean): Double
    fun measureWidthAtSize(text: String, size: Double, bold: Boolean): Double

    /** Cumulative caret offsets (size = `clusters.size + 1`) in reference units at `REFERENCE_SIZE`. */
    fun leadingCarets(text: String, clusters: List<String>, bold: Boolean): DoubleArray

    companion object {
        const val REFERENCE_SIZE = 100.0
    }
}

/**
 * Android `Paint` measurer backed by regular and Heavy/ExtraBold (800) variants of the app typeface.
 * Uses `ThreadLocal` paint pairs so concurrent page jobs share zero mutable `Paint` state.
 */
internal class AndroidAidokuTextMeasurer(
    baseTypeface: Typeface? = null,
) : AidokuTextMeasurer {
    private val regularTypeface: Typeface = baseTypeface ?: Typeface.DEFAULT
    private val boldTypeface: Typeface = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
        Typeface.create(regularTypeface, 800, false)
    } else {
        Typeface.create(regularTypeface, Typeface.BOLD)
    }

    private class PaintPair(regular: Typeface, bold: Typeface) {
        val regularPaint = makePaint(regular)
        val boldPaint = makePaint(bold)
        fun get(isBold: Boolean): Paint = if (isBold) boldPaint else regularPaint

        private fun makePaint(tf: Typeface): Paint = Paint().apply {
            typeface = tf
            isAntiAlias = true
            isSubpixelText = true
            isLinearText = true
            textSize = AidokuTextMeasurer.REFERENCE_SIZE.toFloat()
        }
    }

    private val paints = ThreadLocal.withInitial { PaintPair(regularTypeface, boldTypeface) }

    override fun metrics(): AidokuFontMetrics {
        val fm = paints.get()!!.regularPaint.fontMetrics
        // Android `ascent` is negative above baseline; Aidoku expects positive upward ascent.
        val asc = (-fm.ascent).toDouble() / AidokuTextMeasurer.REFERENCE_SIZE
        val desc = fm.descent.toDouble() / AidokuTextMeasurer.REFERENCE_SIZE
        return AidokuFontMetrics(ascent = max(0.0, asc), descent = max(0.0, desc))
    }

    override fun spaceWidth(bold: Boolean): Double =
        measureWidth(" ", bold)

    override fun measureWidth(text: String, bold: Boolean): Double {
        if (text.isEmpty()) return 0.0
        val p = paints.get()!!.get(bold)
        p.textSize = AidokuTextMeasurer.REFERENCE_SIZE.toFloat()
        return p.measureText(text).toDouble()
    }

    override fun measureWidthAtSize(text: String, size: Double, bold: Boolean): Double {
        if (text.isEmpty() || size <= 0.0) return 0.0
        val p = paints.get()!!.get(bold)
        val saved = p.textSize
        p.textSize = size.toFloat()
        return try {
            p.measureText(text).toDouble()
        } finally {
            p.textSize = saved
        }
    }

    override fun leadingCarets(text: String, clusters: List<String>, bold: Boolean): DoubleArray {
        val offsets = DoubleArray(clusters.size + 1)
        if (clusters.isEmpty()) return offsets
        val p = paints.get()!!.get(bold)
        p.textSize = AidokuTextMeasurer.REFERENCE_SIZE.toFloat()
        val total = p.measureText(text).toDouble()
        if (text.length > AidokuMeasuredText.LONG_WORD) {
            // O(N) enumeration for long strings via getTextWidths.
            val widths = FloatArray(text.length)
            p.getTextWidths(text, widths)
            var utf16 = 0
            var acc = 0.0
            for (i in clusters.indices) {
                val len = clusters[i].length
                val end = (utf16 + len).coerceAtMost(widths.size)
                while (utf16 < end) {
                    acc += widths[utf16].toDouble()
                    utf16++
                }
                offsets[i + 1] = acc
            }
        } else {
            var utf16 = 0
            for (i in clusters.indices) {
                utf16 += clusters[i].length
                offsets[i + 1] = p.measureText(text, 0, utf16).toDouble()
            }
        }
        offsets[clusters.size] = total
        return offsets
    }
}

/** Port of Aidoku V2 `PipelineLayout.displayText` and `koreanTypography`. */
internal object AidokuDisplayText {
    private val BR_REGEX = Regex("""<br\s*/?>""", RegexOption.IGNORE_CASE)
    private val HANGUL_LONG_VOWEL_REGEX = Regex("""(?<=[가-힣])[ーｰ]+""")
    private val SLASH_BREAK_REGEX = Regex("""(?<![A-Za-z0-9] ?)/(?! ?[A-Za-z0-9])""")
    private val MULTI_SPACE_REGEX = Regex("""[ \t]{2,}""")
    private val KO_TYPO_TRIGGERS = charArrayOf('！', '？', '～', '〜', '、', '，', '。', '．')

    fun displayText(text: String): String {
        var needsWork = false
        for (ch in text) {
            if (ch.code >= 0x80 || ch == '<' || ch == '|') {
                needsWork = true
                break
            }
        }
        if (!needsWork) return text

        var result = if (text.indexOf('<') >= 0) BR_REGEX.replace(text, " ") else text
        val hangul = result.any {
            it.code in 0xAC00..0xD7A3 || it.code in 0x1100..0x11FF || it.code in 0x3130..0x318F
        }
        val sb = StringBuilder(result.length)
        var i = 0
        while (i < result.length) {
            val cp = result.codePointAt(i)
            when {
                cp == 0x2028 || cp == 0x2029 || cp == 0x200B || cp == 0x2800 || cp == 0xFEFF -> sb.append(' ')
                cp == 0x7C && hangul -> sb.append(' ')
                else -> sb.appendCodePoint(cp)
            }
            i += Character.charCount(cp)
        }
        result = sb.toString()

        if (AidokuReplyText.containsKana(result)) {
            var latin = 0
            var kana = 0
            var other = false
            var kanji = false
            var idx = 0
            while (idx < result.length) {
                val cp = result.codePointAt(idx)
                if (Character.isAlphabetic(cp)) {
                    when {
                        AidokuReplyText.isKana(cp) -> kana++
                        AidokuReplyText.isJapanese(cp) || cp in 0xF900..0xFAFF || cp in 0x20000..0x3FFFF -> kanji = true
                        cp < 0x250 || cp in 0x1E00..0x1EFF -> latin++
                        else -> other = true
                    }
                }
                idx += Character.charCount(cp)
            }
            if (other || (!kanji && latin >= 3 * kana)) {
                result = AidokuReplyText.droppingKanaMarks(result)
            }
        }
        if (hangul) {
            if (result.indexOf('ー') >= 0 || result.indexOf('ｰ') >= 0) {
                result = HANGUL_LONG_VOWEL_REGEX.replace(result, "~")
            }
            if (result.indexOf('/') >= 0) {
                result = SLASH_BREAK_REGEX.replace(result, " ")
            }
            result = koreanTypography(result)
        }

        var blank = false
        var run = false
        for (ch in result) {
            val space = ch == ' ' || ch == '\t'
            if (space && run) {
                blank = true
                break
            }
            run = space
        }
        if (blank) {
            result = MULTI_SPACE_REGEX.replace(result, " ")
        }
        return result.split('\n').joinToString("\n") { it.trim() }
    }

    /** Korean manga lettering conventions: half-width `! ? ~ , .` for full-width forms. */
    fun koreanTypography(text: String): String {
        if (text.none { it in KO_TYPO_TRIGGERS }) return text
        val sb = StringBuilder(text.length)
        for (ch in text) {
            when (ch) {
                '！' -> sb.append('!')
                '？' -> sb.append('?')
                '～', '〜' -> sb.append('~')
                '、', '，' -> sb.append(',')
                '。', '．' -> sb.append('.')
                else -> sb.append(ch)
            }
        }
        return sb.toString()
    }
}

internal data class AidokuLayoutFit(
    val size: Double,
    val lines: List<String>,
    /** Text block extent excluding stroke. */
    val width: Double,
    val height: Double,
    val vertical: Boolean,
    val split: Boolean = false,
)

internal data class AidokuWrapResult(
    val lines: List<String>,
    val widest: Double,
    val widths: DoubleArray,
    val split: Boolean,
)

/** Per-call memo for one `AidokuLayout.place` invocation (no global mutable state). */
internal class AidokuLayoutMemo {
    val texts = HashMap<String, HashMap<Boolean, AidokuMeasuredText>>()
    val fits = HashMap<AidokuFitInput, AidokuPlacedText>()
    val lineWidths = HashMap<String, HashMap<Double, HashMap<Boolean, Double>>>()
    val wraps = HashMap<AidokuWrapKey, AidokuWrapResult>()
    var nextTextId = 0
}

internal data class AidokuWrapKey(
    val id: Int,
    val fill: Boolean,
    val strict: Boolean,
    val tidy: Boolean,
    val limit: Double,
)

internal data class AidokuFitInput(
    val block: AidokuBlock,
    val textId: Int?,
    val fill: Boolean,
    val strict: Boolean,
    val tidy: Boolean,
    val page: AidokuRect,
    val obstacles: List<AidokuRect>,
    val placedFrames: List<AidokuRect>,
    val source: Double,
    val cap: Double,
    val limit: Double?,
    val balloons: List<AidokuRect>,
    val spill: Boolean,
    val splitWords: Boolean,
    val flatSpans: Boolean,
    val hold: Boolean,
)

/** Port of Aidoku V2 `PipelineLayout.MeasuredText`. */
internal class AidokuMeasuredText(
    val paragraphs: List<List<Word>>,
    val spaceWidth: Double,
    val characterCount: Int,
    val strict: Boolean = true,
    val tidy: Boolean = false,
    val fill: Boolean = false,
    val id: Int? = null,
) {
    class Word(
        val text: String,
        val width: Double,
        val characters: List<String>,
        val offsets: DoubleArray,
        val couplesPrevious: Boolean,
        val breaks: ByteArray,
    )

    val widestWord: Double by lazy {
        var best = 0.0
        for (p in paragraphs) {
            for (w in p) if (w.width > best) best = w.width
        }
        best
    }

    fun copy(
        strict: Boolean = this.strict,
        tidy: Boolean = this.tidy,
        fill: Boolean = this.fill,
        id: Int? = this.id,
    ): AidokuMeasuredText = AidokuMeasuredText(
        paragraphs = paragraphs,
        spaceWidth = spaceWidth,
        characterCount = characterCount,
        strict = strict,
        tidy = tidy,
        fill = fill,
        id = id,
    )

    /** Greedy word wrap with per-line limit (reference units); only over-long words split. */
    fun wrap(limit: (Int) -> Double): AidokuWrapResult {
        val widths = ArrayList<Double>()
        val lines = ArrayList<String>()
        var split = false
        var widest = 0.0
        for (paragraph in paragraphs) {
            var current = ""
            var width = 0.0
            fun flush() {
                lines.add(current)
                widths.add(width)
                if (width > widest) widest = width
                current = ""
                width = 0.0
            }
            var last: Word? = null
            var lastStart = ""
            var lastStartWidth = 0.0
            for (word in paragraph) {
                val prev = last
                last = word
                if (current.isNotEmpty() && width + spaceWidth + word.width <= limit(lines.size)) {
                    lastStart = current
                    lastStartWidth = width
                    current += " " + word.text
                    width += spaceWidth + word.width
                    continue
                }
                // Korean phrase coupling: carry previous word down when the pair fits a line.
                if (
                    strict && word.couplesPrevious && prev != null && current.endsWith(" " + prev.text) &&
                    prev.width + spaceWidth + word.width <= limit(lines.size + 1)
                ) {
                    current = lastStart
                    width = lastStartWidth
                    flush()
                    current = prev.text + " " + word.text
                    width = prev.width + spaceWidth + word.width
                    lastStart = prev.text
                    lastStartWidth = prev.width
                    continue
                }
                var start = 0
                if (
                    fill && current.isNotEmpty() &&
                    (word.width > limit(lines.size) || textClusters(current).count { it != " " } < 2)
                ) {
                    var end = 0
                    while (end < word.characters.size && width + spaceWidth + word.offsets[end + 1] <= limit(lines.size)) {
                        end++
                    }
                    end = adjustedSplit(word, 0, end, strict, tidy)
                    if (end >= 2 && end < word.characters.size) {
                        current += " " + word.characters.subList(0, end).joinToString("")
                        width += spaceWidth + word.offsets[end]
                        start = end
                        split = true
                    }
                }
                if (current.isNotEmpty()) flush()
                lastStart = ""
                lastStartWidth = 0.0
                if (start == 0 && word.width <= limit(lines.size)) {
                    current = word.text
                    width = word.width
                    continue
                }
                split = true
                while (start < word.characters.size) {
                    var end = start + 1
                    while (
                        end < word.characters.size &&
                        word.offsets[end + 1] - word.offsets[start] <= limit(lines.size)
                    ) {
                        end++
                    }
                    end = adjustedSplit(word, start, end, strict, tidy)
                    current = word.characters.subList(start, end).joinToString("")
                    width = word.offsets[end] - word.offsets[start]
                    if (end < word.characters.size) flush()
                    start = end
                }
            }
            if (current.isNotEmpty()) flush()
        }
        return AidokuWrapResult(lines, widest, widths.toDoubleArray(), split)
    }

    /** Vertical columns of [cells] characters; words split only when longer. A space is half a cell. */
    fun columns(cells: Int): List<String> {
        if (cells <= 0) return emptyList()
        val result = ArrayList<String>()
        for (paragraph in paragraphs) {
            val current = ArrayList<String>()
            var used = 0.0
            for (word in paragraph) {
                val len = word.characters.size.toDouble()
                if (current.isNotEmpty() && used + 0.5 + len <= cells.toDouble()) {
                    current.add(" ")
                    current.addAll(word.characters)
                    used += 0.5 + len
                    continue
                }
                if (current.isNotEmpty()) {
                    result.add(current.joinToString(""))
                    current.clear()
                    used = 0.0
                }
                var start = 0
                while (word.characters.size - start > cells) {
                    val end = adjustedSplit(word, start, start + cells, strict, tidy)
                    result.add(word.characters.subList(start, end).joinToString(""))
                    start = end
                }
                current.addAll(word.characters.subList(start, word.characters.size))
                used = current.size.toDouble()
            }
            if (current.isNotEmpty()) result.add(current.joinToString(""))
        }
        return result
    }

    companion object {
        const val LONG_WORD = 256

        val CLOSING: Set<Int> = codePointSet("!?,.:;~)]}」』）】〉》〕〙〛’”。、，．！？：；～")
        val ELLIPSES: Set<Int> = codePointSet("…‥·・")
        val SUFFIX_MARKS: Set<Int> = codePointSet("♡♥❤♪♫♬♩☆★※†‡—–―─")
        val OPENING: Set<Int> = codePointSet("([{「『（【〈《〔〘〚‘“")
        val DETERMINERS: Set<String> = setOf(
            "몇", "한", "두", "세", "네", "각", "모든", "어떤", "무슨", "이런", "그런", "저런",
            "이", "그", "저", "못", "안", "더", "덜", "잘", "꼭", "좀",
        )
        val DEPENDENT_NOUNS: List<String> = listOf(
            "것", "거", "게", "걸", "건", "수", "줄", "데", "뿐", "때", "듯", "적", "척", "만큼", "대로", "채", "바", "리",
        )

        fun build(
            text: String,
            measurer: AidokuTextMeasurer,
            bold: Boolean,
            id: Int? = null,
        ): AidokuMeasuredText {
            val spaceWidth = measurer.spaceWidth(bold)
            var count = 0
            val paragraphs = text.split('\n').mapNotNull { para ->
                val rawPieces = splitWhitespacePieces(para)
                val words = glued(rawPieces)
                if (words.isEmpty()) return@mapNotNull null
                val measured = words.mapIndexed { idx, wText ->
                    val chars = textClusters(wText)
                    val offsets = measurer.leadingCarets(wText, chars, bold)
                    val width = offsets[chars.size]
                    count += chars.size
                    val couplesPrev = idx > 0 && couples(words[idx - 1], wText)
                    Word(
                        text = wText,
                        width = width,
                        characters = chars,
                        offsets = offsets,
                        couplesPrevious = couplesPrev,
                        breaks = breakFlags(chars),
                    )
                }
                measured
            }
            return AidokuMeasuredText(paragraphs, spaceWidth, count, id = id)
        }

        private fun splitWhitespacePieces(line: String): List<String> {
            val out = ArrayList<String>()
            val sb = StringBuilder()
            var i = 0
            while (i < line.length) {
                val cp = line.codePointAt(i)
                if (Character.isWhitespace(cp) || cp == 0x200B) {
                    if (sb.isNotEmpty()) {
                        out.add(sb.toString())
                        sb.setLength(0)
                    }
                } else {
                    sb.appendCodePoint(cp)
                }
                i += Character.charCount(cp)
            }
            if (sb.isNotEmpty()) out.add(sb.toString())
            return out
        }

        private fun codePointSet(s: String): Set<Int> {
            val set = HashSet<Int>(s.length)
            var i = 0
            while (i < s.length) {
                val cp = s.codePointAt(i)
                set.add(cp)
                i += Character.charCount(cp)
            }
            return set
        }

        private fun allCodePoints(s: String, pred: (Int) -> Boolean): Boolean {
            if (s.isEmpty()) return false
            var i = 0
            while (i < s.length) {
                val cp = s.codePointAt(i)
                if (!pred(cp)) return false
                i += Character.charCount(cp)
            }
            return true
        }

        private fun lastCodePoint(s: String): Int? =
            if (s.isEmpty()) null else s.codePointBefore(s.length)

        private fun firstCodePoint(s: String): Int? =
            if (s.isEmpty()) null else s.codePointAt(0)

        fun joinsLatinOrNumber(a: Int, b: Int): Boolean {
            fun isAsciiWord(cp: Int) = cp < 0x80 && (Character.isLetter(cp) || Character.isDigit(cp))
            return (isAsciiWord(a) && isAsciiWord(b)) ||
                (Character.isDigit(a) && (b == ','.code || b == '.'.code || b == '%'.code)) ||
                ((a == ','.code || a == '.'.code) && Character.isDigit(b))
        }

        fun couples(previous: String, next: String): Boolean {
            if (previous in DETERMINERS) return true
            val stemSb = StringBuilder()
            var i = 0
            while (i < next.length) {
                val cp = next.codePointAt(i)
                if (cp in CLOSING || cp in ELLIPSES) break
                stemSb.appendCodePoint(cp)
                i += Character.charCount(cp)
            }
            val stem = stemSb.toString()
            val stemCount = stem.codePointCount(0, stem.length)
            return DEPENDENT_NOUNS.any { dn ->
                stem.startsWith(dn) && stemCount <= dn.codePointCount(0, dn.length) + 2
            }
        }

        fun glued(pieces: List<String>): List<String> {
            val result = ArrayList<String>(pieces.size)
            var pendingOpen: String? = null
            for (piece in pieces) {
                if (allCodePoints(piece) { it in OPENING }) {
                    pendingOpen = if (pendingOpen != null) "$pendingOpen $piece" else piece
                    continue
                }
                val word = if (pendingOpen != null) "$pendingOpen $piece" else piece
                pendingOpen = null
                val last = result.lastOrNull()
                val numeric = last != null &&
                    allCodePoints(last) { Character.isDigit(it) || it == ','.code || it == '.'.code || it == '%'.code || it == '$'.code } &&
                    textClusters(word).size <= 3
                if (last != null && (numeric || allCodePoints(word) { it in CLOSING || it in ELLIPSES || it in SUFFIX_MARKS })) {
                    result[result.lastIndex] = "$last $word"
                } else {
                    result.add(word)
                }
            }
            if (pendingOpen != null) {
                if (result.isNotEmpty()) {
                    result[result.lastIndex] = "${result.last()} $pendingOpen"
                } else {
                    result.add(pendingOpen)
                }
            }
            return result
        }

        fun adjustedSplit(characters: List<String>, start: Int, end: Int, strict: Boolean = true): Int =
            adjustedSplitCore(characters.size, start, end) { breaksBadly(characters, it, strict) }

        fun adjustedSplit(word: Word, start: Int, end: Int, strict: Boolean, tidy: Boolean = false): Int {
            val mask = if (tidy) 4 else if (strict) 1 else 2
            return adjustedSplitCore(word.characters.size, start, end) { (word.breaks[it].toInt() and mask) != 0 }
        }

        fun breakFlags(characters: List<String>): ByteArray {
            fun dots(s: String) = allCodePoints(s) { it == '.'.code || it in ELLIPSES }
            fun mark(s: String) = allCodePoints(s) {
                Character.isWhitespace(it) || it in CLOSING || it in OPENING || it in ELLIPSES
            }
            val n = characters.size
            val segment = IntArray(n)
            val letters = ArrayList<Int>(4)
            var nextSeg = 0
            for (i in 0 until n) {
                if (i > 0 && dots(characters[i - 1]) && !dots(characters[i])) nextSeg++
                segment[i] = nextSeg
                if (letters.size <= nextSeg) letters.add(0)
                if (!mark(characters[i])) letters[nextSeg]++
            }
            val boundaries = HashSet<Int>()
            for (i in 1 until n) {
                if (dots(characters[i - 1]) && !dots(characters[i])) boundaries.add(i)
            }
            return ByteArray(n) { index ->
                if (index == 0) return@ByteArray 0
                val strict = breaksBadly(characters, index, true)
                val relaxed = breaksBadly(characters, index, false)
                val inDots = dots(characters[index - 1]) && dots(characters[index])
                var alone = true
                for (k in index until n) {
                    if (!mark(characters[k])) {
                        alone = false
                        break
                    }
                }
                val run = segment[index - 1]
                val total = letters[run]
                var head = 0
                for (k in 0 until index) {
                    if (segment[k] == run && !mark(characters[k])) head++
                }
                val lone = segment[index] == run && total >= 2 && (head == 1 || total - head == 1)
                val offBoundary = boundaries.isNotEmpty() && index !in boundaries
                val tidy = strict || inDots || alone || lone || offBoundary
                ((if (strict) 1 else 0) or (if (relaxed) 2 else 0) or (if (tidy) 4 else 0)).toByte()
            }
        }

        private fun adjustedSplitCore(count: Int, start: Int, end: Int, intrinsic: (Int) -> Boolean): Int {
            fun bad(index: Int) = index > start && index < count && intrinsic(index)
            if (!bad(end)) return end
            var candidate = end
            while (bad(candidate) && candidate - 1 > start) candidate--
            if (!bad(candidate)) return candidate
            candidate = end
            while (bad(candidate) && candidate < count) candidate++
            return if (bad(candidate)) end else candidate
        }

        private fun breaksBadly(characters: List<String>, index: Int, strict: Boolean): Boolean {
            val nextFirst = firstCodePoint(characters[index])
            val prevLast = lastCodePoint(characters[index - 1])
            val nextBad = nextFirst != null && (nextFirst in CLOSING || (strict && nextFirst in SUFFIX_MARKS))
            val prevBad = prevLast != null && prevLast in OPENING
            var alone = true
            for (k in index until characters.size) {
                if (!allCodePoints(characters[k]) { it in CLOSING || it in ELLIPSES }) {
                    alone = false
                    break
                }
            }
            val lone = strict && characters.size >= 3 && characters.size - index == 1
            val inside = strict && prevLast != null && nextFirst != null && joinsLatinOrNumber(prevLast, nextFirst)
            return nextBad || prevBad || alone || lone || inside
        }
    }
}
