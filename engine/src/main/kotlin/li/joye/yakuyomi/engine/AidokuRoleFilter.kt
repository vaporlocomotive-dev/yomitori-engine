package li.joye.yakuyomi.engine

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min

/**
 * Port of Aidoku V2 `PipelineRoleFilter.swift` (Stage S4 pre-LLM & post-LLM role filter):
 * - Pre-LLM `classify`: assigns `BACKGROUND` to non-balloon short low-confidence / kana / Latin noise fragments,
 *   `SFX` to confident RF-DETR SFX regions outside balloons/text, and `DIALOGUE` to everything else.
 * - Post-LLM `rescuingSpeech`, `keepingArt`, and `keepsSource`: rescues balloon speech, blocks non-text art
 *   ghosts from being erased/painted, and keeps unquoted short SFX / page numbers as original source pixels.
 */
internal object AidokuRoleFilter {
    private const val SFX_SCORE = 0.80f
    private const val SFX_COVERAGE = 0.50
    private const val BALLOON_SCORE = 0.50f
    private const val BALLOON_COVERAGE = 0.50
    private const val TEXT_SCORE = 0.25f
    private const val TEXT_COVERAGE = 0.30

    private const val FRAGMENT_CONFIDENCE = 0.60f
    private const val FRAGMENT_CHARACTERS = 4
    private const val LATIN_FRAGMENT_CONFIDENCE = 0.90f
    private const val KANA_FRAGMENT_SHARE = 0.80
    private const val KANA_FRAGMENT_EVIDENCE = 0.30

    private const val SFX_SPEECH_LETTERS = 16
    private const val LATIN_LETTERS = 8

    private const val RESCUE_BALLOON = 0.50
    private const val RESCUE_SFX = 0.10

    private const val LETTERING_TEXT = 0.50
    private const val LETTERING_TEXT_SCORE = 0.30f
    private const val LETTERING_SFX = 0.30
    private const val LETTERING_TILT = 0.50

    private val ART_WEIGHTS = doubleArrayOf(
        0.4213,
        -4.8491,
        -0.0153,
        0.4167,
        -0.8789,
        -2.4527,
        -1.3656,
        0.9817,
        0.5378,
    )
    private const val ART_BIAS = 4.9744
    private const val ART_ABOVE = 0.85

    private val KANA_FRAGMENT_PUNCTUATION: Set<Int> = run {
        val s = "!?！？…‥。、・「」『』～~―ー"
        val set = HashSet<Int>(32)
        var i = 0
        while (i < s.length) {
            val cp = s.codePointAt(i)
            set.add(cp)
            i += Character.charCount(cp)
        }
        set
    }

    internal fun isKana(cp: Int): Boolean =
        cp in 0x3040..0x30FF || cp in 0xFF66..0xFF9D

    internal fun isJapanese(cp: Int): Boolean =
        isKana(cp) || cp in 0x3400..0x9FFF

    private fun isHan(cp: Int): Boolean =
        cp in 0x3400..0x9FFF || cp in 0xF900..0xFAFF || cp in 0x20000..0x323AF

    private fun isLatin(cp: Int): Boolean =
        cp in 0x41..0x5A || cp in 0x61..0x7A || cp in 0xC0..0x24F

    private fun isLetterOrDigit(cp: Int): Boolean =
        Character.isLetterOrDigit(cp)

    private fun codePoints(text: String): IntArray {
        val out = ArrayList<Int>(text.length)
        var idx = 0
        while (idx < text.length) {
            val cp = text.codePointAt(idx)
            out.add(cp)
            idx += Character.charCount(cp)
        }
        return out.toIntArray()
    }

    fun classify(blocks: List<AidokuBlock>, layout: List<AidokuLayoutRegion>): List<AidokuBlock> =
        blocks.map { block ->
            val role = if (isFragment(block, layout)) {
                AidokuRole.BACKGROUND
            } else {
                roleOf(block.bounds, layout)
            }
            block.copy(role = role)
        }

    fun isFragment(block: AidokuBlock, layout: List<AidokuLayoutRegion> = emptyList()): Boolean {
        if (block.balloon != null || block.lines.isEmpty()) return false
        val cps = codePoints(block.sourceText).filter { !Character.isWhitespace(it) }
        if (cps.size >= 3 && cps.none(::isJapanese)) {
            if (cps.all { Character.isDigit(it) }) return true
            if (cps.all(::isLatin)) {
                val first = Character.toLowerCase(cps[0])
                if (cps.all { Character.toLowerCase(it) == first }) return true
            }
        }
        if (cps.size > FRAGMENT_CHARACTERS) return false
        val allLines = block.erasableLines
        val meanConf = allLines.sumOf { it.confidence.toDouble() }.toFloat() / allLines.size.toFloat()
        return meanConf < FRAGMENT_CONFIDENCE || isTextFragment(block, cps, meanConf, layout)
    }

    private fun isTextFragment(
        block: AidokuBlock,
        nonSpaceCps: List<Int>,
        confidence: Float,
        layout: List<AidokuLayoutRegion>,
    ): Boolean {
        if (nonSpaceCps.isEmpty() || nonSpaceCps.any(::isHan)) return false
        val kanaCount = nonSpaceCps.count(::isKana)
        if (kanaCount > 0) {
            if (nonSpaceCps.any { KANA_FRAGMENT_PUNCTUATION.contains(it) }) return false
            if (kanaCount.toDouble() < KANA_FRAGMENT_SHARE * nonSpaceCps.size.toDouble()) return false
            val ev = max(
                evidence(AidokuLayoutKind.TEXT, block.bounds, layout),
                evidence(AidokuLayoutKind.BALLOON, block.bounds, layout),
            )
            return ev < KANA_FRAGMENT_EVIDENCE
        }
        val letters = nonSpaceCps.filter { Character.isAlphabetic(it) }
        return letters.isNotEmpty() && letters.all(::isLatin) && confidence < LATIN_FRAGMENT_CONFIDENCE
    }

    fun roleOf(bounds: AidokuRect, layout: List<AidokuLayoutRegion>): AidokuRole {
        fun maxCoverage(kind: AidokuLayoutKind, minScore: Float): Double =
            layout.asSequence()
                .filter { it.kind == kind && it.score >= minScore }
                .map { covered(bounds, it.bounds) }
                .maxOrNull() ?: 0.0

        return if (
            maxCoverage(AidokuLayoutKind.SFX, SFX_SCORE) >= SFX_COVERAGE &&
            maxCoverage(AidokuLayoutKind.BALLOON, BALLOON_SCORE) < BALLOON_COVERAGE &&
            maxCoverage(AidokuLayoutKind.TEXT, TEXT_SCORE) < TEXT_COVERAGE
        ) {
            AidokuRole.SFX
        } else {
            AidokuRole.DIALOGUE
        }
    }

    fun keepsSource(block: AidokuBlock): Boolean {
        val text = block.sourceText
        val cps = codePoints(text)
        val letters = cps.count(::isLetterOrDigit)
        val alphaLetters = cps.filter { Character.isLetter(it) }
        val marks = cps.filter { !Character.isWhitespace(it) }
        val hasQuote = text.any { it == '「' || it == '」' || it == '『' || it == '』' }
        val maxSide = max(block.bounds.width, block.bounds.height)
        val minSide = min(block.bounds.width, block.bounds.height)
        if (!hasQuote && (
                (block.role == AidokuRole.SFX && letters < SFX_SPEECH_LETTERS) ||
                    (
                        letters == 0 &&
                            marks.isNotEmpty() &&
                            (
                                block.detectedBalloon == null ||
                                    (marks.size == 1 && maxSide <= 1.5 * minSide)
                                )
                        )
                )
        ) {
            return true
        }
        if (block.detectedBalloon == null && cps.none(::isJapanese) &&
            alphaLetters.size >= 3 && alphaLetters.all(::isLatin)
        ) {
            val first = Character.toLowerCase(alphaLetters[0])
            if (alphaLetters.all { Character.toLowerCase(it) == first }) {
                return true
            }
        }
        if ((block.role == AidokuRole.DIALOGUE || block.role == AidokuRole.NARRATION) &&
            alphaLetters.isNotEmpty()
        ) {
            return false
        }
        return letters in 1..LATIN_LETTERS && cps.none(::isJapanese)
    }

    fun rescuingSpeech(blocks: List<AidokuBlock>, layout: List<AidokuLayoutRegion>): List<AidokuBlock> {
        fun lettering(block: AidokuBlock): Boolean {
            if (block.balloon == null) return false
            if (!((block.role == AidokuRole.SFX && keepsSource(block)) || block.role == AidokuRole.BACKGROUND)) {
                return false
            }
            val textCov = layout.asSequence()
                .filter { it.kind == AidokuLayoutKind.TEXT && it.score >= LETTERING_TEXT_SCORE }
                .map { covered(block.bounds, it.bounds) }
                .maxOrNull() ?: 0.0
            return textCov >= LETTERING_TEXT &&
                evidence(AidokuLayoutKind.SFX, block.bounds, layout) < LETTERING_SFX &&
                block.erasableLines.all { tilt(it.polygon) < LETTERING_TILT }
        }

        return blocks.map { block ->
            if (block.translation == null) return@map block
            val speech = block.role == AidokuRole.SFX &&
                keepsSource(block) &&
                evidence(AidokuLayoutKind.BALLOON, block.bounds, layout) >= RESCUE_BALLOON &&
                evidence(AidokuLayoutKind.SFX, block.bounds, layout) < RESCUE_SFX
            val letters = codePoints(block.sourceText).count(::isLetterOrDigit)
            val boxed = block.role == AidokuRole.BACKGROUND && block.detectedBalloon != null && letters >= 10
            if (speech || lettering(block) || boxed) {
                block.copy(role = AidokuRole.DIALOGUE)
            } else {
                block
            }
        }
    }

    fun keepingArt(blocks: List<AidokuBlock>, layout: List<AidokuLayoutRegion>): List<AidokuBlock> {
        fun speaks(block: AidokuBlock): Boolean =
            block.translation != null && (block.role == AidokuRole.DIALOGUE || block.role == AidokuRole.NARRATION)

        fun blockThickness(block: AidokuBlock): Double =
            AidokuResources.median(block.erasableLines.map { min(it.bounds.width, it.bounds.height) })

        val pageMedian = AidokuResources.median(blocks.filter(::speaks).map(::blockThickness))
        return blocks.map { block ->
            if (!speaks(block) || block.lines.isEmpty()) return@map block
            val allLines = block.erasableLines
            val cps = codePoints(block.sourceText)
            val characters = cps.count { !Character.isWhitespace(it) }
            val confidence = allLines.sumOf { it.confidence.toDouble() } / allLines.size.toDouble()
            val x = doubleArrayOf(
                evidence(AidokuLayoutKind.SFX, block.bounds, layout),
                evidence(AidokuLayoutKind.TEXT, block.bounds, layout),
                evidence(AidokuLayoutKind.BALLOON, block.bounds, layout),
                ln(max(0.1, blockThickness(block) / max(1.0, pageMedian))),
                if (block.detectedBalloon != null) 1.0 else 0.0,
                ln(1.0 + characters.toDouble()),
                confidence,
                if (block.role == AidokuRole.NARRATION) 1.0 else 0.0,
                ln(1.0 + allLines.size.toDouble()),
            )
            var z = ART_BIAS
            for (i in x.indices) z += x[i] * ART_WEIGHTS[i]
            val misread = block.vertical &&
                confidence < 0.5 &&
                block.detectedBalloon == null &&
                cps.none(::isJapanese)
            if (1.0 / (1.0 + exp(-z)) >= ART_ABOVE || misread) {
                block.copy(role = AidokuRole.BACKGROUND)
            } else {
                block
            }
        }
    }

    fun evidence(kind: AidokuLayoutKind, bounds: AidokuRect, layout: List<AidokuLayoutRegion>): Double =
        layout.asSequence()
            .filter { it.kind == kind }
            .map { it.score.toDouble() * covered(bounds, it.bounds) }
            .maxOrNull() ?: 0.0

    fun tilt(polygon: List<Pt>): Double {
        if (polygon.size < 4) return 0.0
        val deg = abs(
            atan2(
                (polygon[1].y - polygon[0].y).toDouble(),
                (polygon[1].x - polygon[0].x).toDouble(),
            ),
        ) * 180.0 / PI
        val off = deg % 90.0
        return min(off, 90.0 - off)
    }

    fun covered(box: AidokuRect, region: AidokuRect): Double {
        if (box.isEmpty || !box.isFinite) return 0.0
        val overlap = box.intersection(region) ?: return 0.0
        return overlap.area / box.area
    }
}
