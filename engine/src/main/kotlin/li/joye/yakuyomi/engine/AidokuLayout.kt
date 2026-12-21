package li.joye.yakuyomi.engine

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.round

/** CoreGraphics-style non-null intersection helper returning an empty rect when disjoint. */
internal fun AidokuRect.intersectOrEmpty(other: AidokuRect): AidokuRect =
    intersection(other) ?: AidokuRect(0.0, 0.0, 0.0, 0.0)

internal fun AidokuRect.overlapArea(other: AidokuRect): Double =
    intersection(other)?.area ?: 0.0

/** Per-call execution context for [AidokuLayout] — zero global mutable state. */
internal class AidokuLayoutContext(
    val measurer: AidokuTextMeasurer,
    val tuning: AidokuLayoutTuning = AidokuLayoutTuning(),
    val renderConfig: RenderConfig? = null,
    val fixedObstacles: List<AidokuRect> = emptyList(),
    val memo: AidokuLayoutMemo = AidokuLayoutMemo(),
) {
    var holdDiverged = false
    var reliefDiverged = false

    val floorPixels: Double =
        if (renderConfig != null && renderConfig.fontSizeMin != 9) {
            renderConfig.fontSizeMin.toDouble().coerceAtLeast(1.0)
        } else {
            AidokuLayout.FLOOR_PIXELS
        }

    val capClamp: Double? =
        if (renderConfig != null && renderConfig.fontSizeMax != 60) {
            renderConfig.fontSizeMax.toDouble().coerceAtLeast(floorPixels)
        } else {
            null
        }

    val allowVerticalOption: Boolean = renderConfig?.orientation != TextOrientation.HORIZONTAL

    val preferVertical: Boolean = renderConfig?.orientation == TextOrientation.VERTICAL

    fun measured(block: AidokuBlock): AidokuMeasuredText {
        val text = AidokuDisplayText.displayText(
            AidokuTranslationLengthCap.capped(block.translation ?: "", sourceText = block.sourceText),
        )
        val bold = AidokuLayout.isBold(block)
        memo.texts[text]?.get(bold)?.let { return it }
        val built = AidokuMeasuredText.build(text, measurer, bold, id = memo.nextTextId++)
        memo.texts.getOrPut(text) { HashMap() }[bold] = built
        return built
    }

    fun strokeWidth(block: AidokuBlock, fontPixels: Double): Double =
        AidokuLayout.strokeWidth(block, fontPixels, renderConfig)

    fun withFixed(frames: List<AidokuRect>): List<AidokuRect> =
        if (fixedObstacles.isEmpty()) frames else frames + fixedObstacles

    fun capRatio(block: AidokuBlock, pageWidth: Double): Double =
        AidokuLayout.capRatio(block, pageWidth, tuning)
}

/**
 * Port of Aidoku V2 Stage S9 (`PipelineLayout.swift`):
 * places every paintable block at the largest quarter-pixel size that fits its balloon
 * (or grown lettering box), coordinating size cohorts, horizontal/vertical shaping,
 * row/stack alignment, balloon filling/widening/spilling/confining, and art avoidance.
 */
internal object AidokuLayout {
    const val FLOOR_PIXELS = 10.0
    const val ONE_LINE_WRAP_CAP = 1.05
    const val SPLIT_WORD_LENGTH = 5
    const val SPLIT_GAIN = 1.11
    const val OUTSIDE_REACH = 1.0
    const val OUTSIDE_GROWTH = 1.5
    const val SIDE_GAP = 1.0
    const val ONE_WORD_REACH = 1.5
    const val ROW_LINE_CAP = 7.0
    const val SPLIT_COLUMN = 12.0
    const val BALLOON_MARGIN = 0.3
    const val BALLOON_ROUNDNESS = 4.0
    const val BALLOON_OVERFLOW = 0.25
    const val SHOUT_SIZE = 0.055
    const val THIN_LINES = 1.5
    const val MARGIN_RATIO = 0.2
    const val LINE_HEIGHT_EM = 1.18
    const val INK_HEIGHT_EM = 0.94
    const val INK_ASCENT_EM = 0.83
    const val VERTICAL_ADVANCE_EM = 1.02
    const val WIDTH_SLACK = 0.97
    const val ROTATION_SIZE_RATIO = 0.9
    const val STRICT_RULE_RATIO = 0.9
    const val STACKED_VERTICAL_RATIO = 0.85
    const val SPILL_SHARE = 0.25
    const val SPILL_HEIGHT = 0.92
    const val SPILL_WIDTH = 1.25
    val SPILL_STEPS = doubleArrayOf(0.6, 0.55)
    const val SHORT_WORD = 3
    const val TITLE_SHARE = 0.1
    const val WIDEN_SIDE = 0.25
    const val LOOSEN_MAX = 0.92
    const val HORIZONTAL_REACH = 4.0
    const val CLUSTER_GAP = 1.5
    const val COLUMN_ASPECT = 8.0
    const val UPRIGHT_LEAN = 4.0 * PI / 180.0
    const val NARROW_PANEL = 3.0
    const val COMPACT_BREAK_WIDTH = 1.15
    const val EDGE_GAP = 0.5
    const val RELEVEL_SOURCE = 0.25
    const val RELEVEL_SPREAD = 1.45
    const val CONFINE_FLOOR = 0.6
    const val CONFINE_STEP = 0.95
    const val ART_DISTANCE = 20
    const val ART_EDGE = 24
    const val ART_COLUMN = 0.03
    const val ART_GATE = 30.0
    const val REFERENCE_SIZE = AidokuTextMeasurer.REFERENCE_SIZE

    fun capRatio(
        block: AidokuBlock,
        pageWidth: Double,
        tuning: AidokuLayoutTuning = AidokuLayoutTuning(),
    ): Double = if (block.balloon == null || isShout(block, pageWidth)) 1.0 else tuning.layoutBalloonCap

    fun isShout(block: AidokuBlock, pageWidth: Double): Boolean =
        block.detectedBalloon == null && pageWidth > 0.0 && sourcePixels(block) >= SHOUT_SIZE * pageWidth

    fun isThin(block: AidokuBlock): Boolean {
        if (block.lines.size != 1) return false
        val line = block.lines[0]
        val size = block.style?.fontPixels ?: return false
        return size > THIN_LINES * (if (block.vertical) line.bounds.width else line.bounds.height)
    }

    fun isPanel(block: AidokuBlock, page: AidokuRect): Boolean {
        val balloon = block.balloon ?: return false
        return block.detectedBalloon == null && balloon.width >= 0.95 * page.width &&
            block.lines.all { AidokuRoleFilter.tilt(it.polygon) < 5.0 }
    }

    fun isBold(block: AidokuBlock): Boolean = block.style?.bold == true

    fun strokeWidth(
        block: AidokuBlock,
        fontPixels: Double,
        renderConfig: RenderConfig? = null,
    ): Double {
        if (renderConfig?.fontBorder == false) return 0.0
        val style = block.style
        if (style != null) {
            if (style.strokeColor == null || !style.strokeWidth.isFinite() || style.strokeWidth <= 0.0) {
                return 0.0
            }
            val scaled = if (style.fontPixels > 0.0) {
                style.strokeWidth * fontPixels / style.fontPixels
            } else {
                style.strokeWidth
            }
            return min(max(scaled, fontPixels * 0.035), fontPixels * 0.25)
        }
        return max(1.0, fontPixels / 12.0)
    }

    fun isPaintable(block: AidokuBlock): Boolean {
        if (block.role == AidokuRole.BACKGROUND || AidokuRoleFilter.keepsSource(block)) return false
        val text = block.translation ?: return false
        return AidokuDisplayText.displayText(text).trim().isNotEmpty()
    }

    fun isStacked(fit: AidokuLayoutFit): Boolean {
        if (fit.vertical || fit.lines.size < 3) return false
        val graphemes = fit.lines.sumOf { line -> textClusters(line).count { it != " " } }
        return graphemes < fit.lines.size * 2
    }

    fun oneWord(item: AidokuPlacedText, block: AidokuBlock, text: AidokuMeasuredText): Boolean {
        if (!block.vertical || item.vertical || item.angle != null) return false
        val wordCount = text.paragraphs.sumOf { it.size }
        return wordCount == 1 ||
            (item.lines.size == 1 && textClusters(item.lines[0].filter { !it.isWhitespace() }).size <= SHORT_WORD)
    }

    fun shortStack(item: AidokuPlacedText, block: AidokuBlock): Boolean {
        if (!block.vertical || item.vertical || item.angle != null || item.lines.size < 2) return false
        return item.lines.all { line ->
            line.none { it.isWhitespace() } && textClusters(line).size in 2..SHORT_WORD
        }
    }

    fun loneLetter(item: AidokuPlacedText): Boolean =
        !item.vertical && item.lines.size >= 2 && item.lines.any { line ->
            textClusters(line.filter { it != ' ' }).size < 2
        }

    fun place(
        blocks: List<AidokuBlock>,
        pageWidth: Double,
        pageHeight: Double,
        measurer: AidokuTextMeasurer,
        rgbSource: AidokuRgbSource? = null,
        tuning: AidokuLayoutTuning = AidokuLayoutTuning(),
        renderConfig: RenderConfig? = null,
        fixedObstacles: List<AidokuRect> = emptyList(),
    ): List<AidokuPlacedText> {
        val ctx = AidokuLayoutContext(measurer, tuning, renderConfig, fixedObstacles)
        val page = AidokuRect.fromXYWH(0.0, 0.0, pageWidth, pageHeight)
        val placed = placeChosen(ctx, blocks, page).toMutableList()
        if (rgbSource != null) {
            AidokuLayoutBalloons.artRows(ctx, placed, blocks, rgbSource, page)
        }
        return placed
    }

    private fun placeChosen(
        ctx: AidokuLayoutContext,
        blocks: List<AidokuBlock>,
        page: AidokuRect,
    ): List<AidokuPlacedText> {
        ctx.holdDiverged = false
        val held = placeWithGround(ctx, blocks, page, hold = true)
        if (!ctx.holdDiverged) return tidied(ctx, held, blocks)
        val plain = placeWithGround(ctx, blocks, page, hold = false)
        return tidied(
            ctx,
            if (gains(plain, held, keep = { a, b -> !loneLetter(b) || loneLetter(a) })) held else plain,
            blocks,
        )
    }

    private fun tidied(
        ctx: AidokuLayoutContext,
        placed: List<AidokuPlacedText>,
        blocks: List<AidokuBlock>,
    ): List<AidokuPlacedText> {
        fun bad(lines: List<String>): Int {
            if (lines.size < 2) return 0
            val lone = lines.count { line ->
                textClusters(line).count { ch ->
                    ch.none { c ->
                        val cp = c.code
                        c.isWhitespace() || cp in AidokuMeasuredText.CLOSING ||
                            cp in AidokuMeasuredText.OPENING || cp in AidokuMeasuredText.ELLIPSES
                    }
                } == 1
            }
            val dotLed = lines.drop(1).count { line ->
                val first = line.firstOrNull()?.code ?: return@count false
                first == '.'.code || first in AidokuMeasuredText.ELLIPSES
            }
            return lone + dotLed
        }
        fun insideSpaces(lines: List<String>): Int = lines.sumOf { it.trim().count { ch -> ch == ' ' } }

        val byId = blocks.associateBy { it.id }
        return placed.map { item ->
            if (item.vertical || item.lines.size < 2) return@map item
            val block = byId[item.blockID] ?: return@map item
            val text = ctx.measured(block).copy(strict = true, tidy = true)
            val inset = ctx.strokeWidth(block, item.fontPixels)
            val fit = horizontalFit(ctx, text, item.fontPixels, max(1.0, item.frame.width - 2.0 * inset) / WIDTH_SLACK)
            val moreSplits = (fit.lines.size - item.lines.size) + (insideSpaces(fit.lines) - insideSpaces(item.lines)) > 0
            if (moreSplits || fit.lines.size > item.lines.size || bad(fit.lines) >= bad(item.lines) ||
                fit.width > item.frame.width - 2.0 * inset + 0.5 ||
                fit.height > item.frame.height - 2.0 * inset + 0.5
            ) {
                item
            } else {
                item.copy(lines = fit.lines)
            }
        }
    }

    internal fun gains(
        plain: List<AidokuPlacedText>,
        trial: List<AidokuPlacedText>,
        larger: Boolean = true,
        keep: (AidokuPlacedText, AidokuPlacedText) -> Boolean = { _, _ -> true },
    ): Boolean {
        val before = plain.associateBy { it.blockID }
        val after = trial.associateBy { it.blockID }
        if (before.keys.sorted() != after.keys.sorted()) return false
        for ((id, b) in before) {
            val a = after[id] ?: return false
            if (a.fontPixels < b.fontPixels - 0.01 || !keep(b, a)) return false
        }
        return !larger || before.any { (id, b) -> (after[id]?.fontPixels ?: 0.0) > b.fontPixels + 0.01 }
    }

    private fun placeWithGround(
        ctx: AidokuLayoutContext,
        blocks: List<AidokuBlock>,
        page: AidokuRect,
        hold: Boolean,
    ): List<AidokuPlacedText> {
        val plain = settle(ctx, blocks, page, hold)
        val before = plain.associateBy { it.blockID }
        val paintable = blocks.filter(::isPaintable)
        val rawSources = paintable.map(::sourcePixels)
        val plan = AidokuCohort.plan(
            paintable,
            rawSources,
            capRatio = { ctx.capRatio(it, page.width) },
            floorPixels = ctx.floorPixels,
            alone = ::isThin,
        )
        val lastStep = HashMap<Int, Double>()
        for (cohort in plan.cohorts) {
            for (member in cohort) {
                lastStep[paintable[member].id] = floor(plan.caps[member] * AidokuCohort.STEPS.last() * 4.0) / 4.0
            }
        }
        val widened = blocks.toMutableList()
        var changed = false
        for (index in blocks.indices) {
            val block = blocks[index]
            val ground = block.ground ?: continue
            val box = block.detectedBalloon ?: continue
            val item = before[block.id] ?: continue
            if (item.vertical || item.angle != null) continue
            val last = lastStep[block.id] ?: continue
            if (item.fontPixels >= last - 0.01) continue
            val em = item.fontPixels
            val others = blocks.indices.filter { it != index }.flatMap { i ->
                val list = ArrayList<AidokuRect>(2)
                list.add(blocks[i].bounds)
                blocks[i].detectedBalloon?.let(list::add)
                list
            }.filter { it != box }
            var grown = box
            if (ground.maxX > box.maxX && item.frame.maxX >= box.maxX - 0.5 * em) {
                val wide = AidokuRect(grown.minX, grown.minY, ground.maxX, grown.maxY)
                if (!intersectsAny(wide, others)) grown = wide
            }
            if (ground.minX < box.minX && item.frame.minX <= box.minX + 0.5 * em) {
                val wide = AidokuRect(ground.minX, grown.minY, grown.maxX, grown.maxY)
                if (!intersectsAny(wide, others)) grown = wide
            }
            if (grown != box) {
                widened[index] = block.copy(balloon = grown, detectedBalloon = grown)
                changed = true
            }
        }
        if (!changed) return plain
        val wide = settle(ctx, widened, page, hold)
        if (!gains(plain, wide, keep = { a, b -> !loneLetter(b) || loneLetter(a) })) return plain
        val boxes = widened.mapNotNull { it.detectedBalloon }
        val widenedById = widened.associateBy { it.id }
        for (item in wide) {
            val block = widenedById[item.blockID] ?: continue
            if (block.detectedBalloon != null) continue
            val old = before[item.blockID] ?: continue
            val near = item.frame.insetBy(-0.5 * item.fontPixels, -0.5 * item.fontPixels)
            val was = old.frame.insetBy(-0.5 * old.fontPixels, -0.5 * old.fontPixels)
            if (boxes.any { it.intersects(near) && !it.intersects(was) }) return plain
        }
        return wide
    }

    private fun settle(
        ctx: AidokuLayoutContext,
        blocks: List<AidokuBlock>,
        page: AidokuRect,
        hold: Boolean,
    ): List<AidokuPlacedText> {
        ctx.reliefDiverged = false
        val relieved = placeWithFill(ctx, blocks, page, relief = true, hold = hold)
        if (!ctx.reliefDiverged) return relieved
        val plain = placeWithFill(ctx, blocks, page, relief = false, hold = hold)
        return if (
            gains(plain, relieved, keep = { a, b -> b.lines.size <= a.lines.size + 1 }) &&
            !drifts(plain, relieved)
        ) {
            relieved
        } else {
            plain
        }
    }

    private fun drifts(plain: List<AidokuPlacedText>, grown: List<AidokuPlacedText>): Boolean {
        val tops = grown.associateBy { it.blockID }
        for (a in plain.indices) {
            for (b in a + 1 until plain.size) {
                if (abs(plain[a].fontPixels - plain[b].fontPixels) >= 0.01) continue
                if (abs(plain[a].frame.minY - plain[b].frame.minY) >= 0.5) continue
                val x = tops[plain[a].blockID] ?: continue
                val y = tops[plain[b].blockID] ?: continue
                if (abs(x.frame.minY - y.frame.minY) >= max(x.fontPixels, y.fontPixels)) return true
            }
        }
        return false
    }

    private fun placeWithFill(
        ctx: AidokuLayoutContext,
        blocks: List<AidokuBlock>,
        page: AidokuRect,
        relief: Boolean,
        hold: Boolean,
    ): List<AidokuPlacedText> {
        val candidates = HashSet<Int>()
        val plain = placeWithShort(ctx, blocks, page, emptySet(), candidates, relief, hold)
        if (candidates.isEmpty()) return plain
        val filled = placeWithShort(ctx, blocks, page, candidates, HashSet(), relief, hold)
        val before = plain.associateBy({ it.blockID }, { it.fontPixels })
        val after = filled.associateBy({ it.blockID }, { it.fontPixels })
        if (!gains(plain, filled, larger = false) || drifts(plain, filled)) return plain
        val grown = candidates.filter { id ->
            val a = after[id] ?: return@filter false
            val b = before[id] ?: Double.POSITIVE_INFINITY
            a >= b * 1.05
        }.toHashSet()
        if (grown.isEmpty()) return plain
        if (grown == candidates) return filled
        val kept = placeWithShort(ctx, blocks, page, grown, HashSet(), relief, hold)
        return if (gains(plain, kept, larger = false) && !drifts(plain, kept)) kept else plain
    }

    private fun placeWithShort(
        ctx: AidokuLayoutContext,
        blocks: List<AidokuBlock>,
        page: AidokuRect,
        fills: Set<Int>,
        candidates: MutableSet<Int>,
        relief: Boolean,
        hold: Boolean,
    ): List<AidokuPlacedText> {
        val found = candidates.toMutableSet()
        val freedRef = BooleanArray(1)
        var cohorts: List<List<Int>> = emptyList()
        var trial = placeCore(
            ctx, blocks, page, fills, found, relief, hold,
            short = true, ceilings = emptyMap(), freedOut = freedRef,
            cohortsOut = { cohorts = it },
        )
        if (!freedRef[0]) {
            candidates.clear()
            candidates.addAll(found)
            return trial
        }
        val unused = BooleanArray(1)
        val plain = placeCore(
            ctx, blocks, page, fills, candidates, relief, hold,
            short = false, ceilings = emptyMap(), freedOut = unused,
            cohortsOut = { cohorts = it },
        )
        val before = plain.associateBy({ it.blockID }, { it.fontPixels })
        val ceilings = HashMap<Int, Double>()
        for (attempt in 0 until 3) {
            if (!gains(plain, trial, larger = false)) break
            val after = trial.associateBy({ it.blockID }, { it.fontPixels })
            val split = cohorts.map { c -> c.filter { it in before } }.filter { ids ->
                ids.map { round((before[it] ?: 0.0) * 4.0) }.toSet().size == 1 &&
                    ids.map { round((after[it] ?: 0.0) * 4.0) }.toSet().size > 1
            }
            if (split.isEmpty()) {
                if (!gains(plain, trial)) break
                candidates.clear()
                candidates.addAll(found)
                return trial
            }
            if (attempt >= 2) break
            for (ids in split) {
                val low = ids.minOf { after[it] ?: Double.POSITIVE_INFINITY }
                for (id in ids) ceilings[id] = min(ceilings[id] ?: low, low)
            }
            found.clear()
            trial = placeCore(
                ctx, blocks, page, fills, found, relief, hold,
                short = true, ceilings = ceilings, freedOut = unused,
                cohortsOut = { cohorts = it },
            )
        }
        return plain
    }

    private fun placeCore(
        ctx: AidokuLayoutContext,
        blocks: List<AidokuBlock>,
        page: AidokuRect,
        fills: Set<Int>,
        candidates: MutableSet<Int>,
        relief: Boolean,
        hold: Boolean,
        short: Boolean,
        ceilings: Map<Int, Double>,
        freedOut: BooleanArray,
        cohortsOut: (List<List<Int>>) -> Unit,
    ): List<AidokuPlacedText> {
        if (page.width < 1.0 || page.height < 1.0) return emptyList()
        val tuning = ctx.tuning
        val paintable = blocks.filter(::isPaintable)
            .sortedWith(compareBy({ it.readingOrder }, { it.id }))
            .toMutableList()

        if (paintable.all { it.role == AidokuRole.NARRATION }) {
            for (i in paintable.indices) {
                paintable[i] = paintable[i].copy(keepsColumn = ctx.allowVerticalOption)
            }
            val single = paintable.indices.filter {
                paintable[it].vertical && paintable[it].lines.size == 1 && paintable[it].detectedBalloon == null
            }
            for (i in single) {
                val one = paintable[i].bounds
                val em = sourcePixels(paintable[i])
                val beside = single.any { other ->
                    if (other == i) return@any false
                    val two = paintable[other].bounds
                    abs(one.minY - two.minY) <= em && max(one.minX, two.minX) - min(one.maxX, two.maxX) <= 3.0 * em
                }
                if (beside) paintable[i] = paintable[i].copy(keepsColumn = false)
            }
        }
        if (!ctx.allowVerticalOption) {
            for (i in paintable.indices) {
                if (paintable[i].keepsColumn == true) paintable[i] = paintable[i].copy(keepsColumn = false)
            }
        }

        val sourceBounds = paintable.map { it.bounds.intersectOrEmpty(page) }
        val sourceSizes = paintable.map(::sourcePixels).toMutableList()
        val columns = paintable.indices.filter {
            paintable[it].vertical && paintable[it].lines.size == 1 && paintable[it].detectedBalloon != null
        }
        val misread = columns.filter { i ->
            val size = paintable[i].style?.fontPixels ?: return@filter false
            val line = paintable[i].lines.firstOrNull() ?: return@filter false
            size < line.bounds.width / 1.1 / 1.4
        }
        if (misread.size >= 2) {
            val low = misread.mapNotNull { paintable[it].lines.firstOrNull()?.bounds?.width }.minOrNull()
            if (low != null) {
                for (i in misread) sourceSizes[i] = low / 1.2
            }
        }

        var plan = AidokuCohort.plan(
            paintable,
            sourceSizes,
            capRatio = { ctx.capRatio(it, page.width) },
            floorPixels = ctx.floorPixels,
            alone = ::isThin,
        )
        ctx.capClamp?.let { clampVal ->
            for (i in plan.caps.indices) {
                plan.caps[i] = min(plan.caps[i], clampVal)
            }
        }
        cohortsOut(plan.cohorts.map { c -> c.map { paintable[it].id } })

        val texts = paintable.map { ctx.measured(it) }.toMutableList()
        fun obstacles(index: Int, frames: List<AidokuRect>): List<AidokuRect> {
            val out = ArrayList<AidokuRect>(frames.size + sourceBounds.size)
            out.addAll(frames)
            for (other in sourceBounds.indices) {
                if (other != index && !sourceBounds[other].isEmpty) out.add(sourceBounds[other])
            }
            return out
        }
        fun balloons(index: Int): List<AidokuRect> = paintable.indices.mapNotNull { other ->
            if (other != index && paintable[other].detectedBalloon != paintable[index].detectedBalloon) {
                paintable[other].detectedBalloon
            } else {
                null
            }
        }

        var placed: MutableList<AidokuPlacedText> = ArrayList(paintable.size)
        var frames: MutableList<AidokuRect> = ArrayList(paintable.size)
        for ((index, block) in paintable.withIndex()) {
            val res = placeBlock(
                ctx, block, texts[index], page,
                obstacles = obstacles(index, frames),
                placedFrames = ctx.withFixed(frames),
                source = plan.sources[index],
                cap = plan.caps[index],
            )
            placed.add(res)
            frames.add(res.bounds)
        }

        // Fill candidate per family.
        for (cohort in plan.cohorts) {
            val tight = cohort.minWithOrNull(compareBy({ placed[it].fontPixels }, { it })) ?: continue
            if (placed[tight].vertical || placed[tight].angle != null) continue
            val filled = texts[tight].copy(fill = true)
            val context = frames.subList(0, tight).toList()
            val others = ctx.withFixed(frames.indices.filter { it != tight }.map { frames[it] })
            val res = placeBlock(
                ctx, paintable[tight], filled, page,
                obstacles = obstacles(tight, context),
                placedFrames = ctx.withFixed(context),
                source = plan.sources[tight],
                cap = plan.caps[tight],
            )
            if (res.fontPixels < placed[tight].fontPixels * 1.05 || res.angle != null || intersectsAny(res.bounds, others)) {
                continue
            }
            candidates.add(paintable[tight].id)
            if (paintable[tight].id in fills) {
                placed[tight] = res
                frames[tight] = res.bounds
                texts[tight] = filled
            }
        }

        // Relief word splitting.
        val splitting = HashSet<Int>()
        if (relief) {
            for (cohort in plan.cohorts) {
                fun famSize(list: List<AidokuPlacedText>): Double =
                    AidokuCohort.familySize(
                        plan.caps[cohort[0]],
                        cohort.map { list[it].fontPixels },
                        cohort.map { paintable[it].vertical },
                        tuning.layoutFamilyShare,
                    ) ?: 0.0
                var trial = placed.toMutableList()
                val trialFrames = frames.toMutableList()
                val members = HashSet<Int>()
                val ordered = cohort.filter { !placed[it].vertical && placed[it].angle == null }
                    .sortedBy { placed[it].fontPixels }
                for (index in ordered.take(2)) {
                    if (placed[index].fontPixels >= plan.caps[index] - 0.01) continue
                    val prev = trialFrames.subList(0, index).toList()
                    val others = ctx.withFixed(trialFrames.indices.filter { it != index }.map { trialFrames[it] })
                    val res = placeBlock(
                        ctx, paintable[index], texts[index], page,
                        obstacles = obstacles(index, prev),
                        placedFrames = ctx.withFixed(prev),
                        source = plan.sources[index],
                        cap = plan.caps[index],
                        splitWords = true,
                    )
                    if (res.fontPixels < placed[index].fontPixels * SPLIT_GAIN || res.vertical ||
                        intersectsAny(res.bounds, others)
                    ) {
                        continue
                    }
                    trial[index] = res
                    trialFrames[index] = res.bounds
                    members.add(index)
                }
                if (members.isNotEmpty() && famSize(trial) > famSize(placed) + 0.01) {
                    ctx.reliefDiverged = true
                    placed = trial
                    frames = trialFrames
                    splitting.addAll(members)
                }
            }
        }

        val firstFits = placed.map { it.fontPixels }
        val sizes = plan.cohorts.map { cohort ->
            AidokuCohort.familySize(
                plan.caps[cohort[0]],
                cohort.map { placed[it].fontPixels },
                cohort.map { paintable[it].vertical },
                tuning.layoutFamilyShare,
            )
        }
        val firstSizes = sizes

        fun splits(index: Int): Boolean =
            texts[index].paragraphs.any { p -> p.any { it.characters.size >= SPLIT_WORD_LENGTH } }

        fun keepLines(result: AidokuPlacedText, index: Int, context: List<AidokuRect>): AidokuPlacedText {
            val before = placed[index]
            if (paintable[index].vertical || result.vertical || before.vertical ||
                result.angle != null || before.angle != null || result.lines.size >= before.lines.size
            ) {
                return result
            }
            val size = result.fontPixels
            val stroke = ctx.strokeWidth(paintable[index], size)
            val width = (before.frame.width - 2.0 * ctx.strokeWidth(paintable[index], before.fontPixels)) * size / before.fontPixels
            val fit = doubleArrayOf(1.0, 1.05, 1.1, 1.15, 1.2, 1.3, 1.4).asSequence()
                .map { horizontalFit(ctx, texts[index], size, width * it) }
                .firstOrNull { it.lines.size == before.lines.size } ?: return result
            val w = fit.width + 2.0 * stroke
            val h = fit.height + 2.0 * stroke
            val frame = AidokuRect.fromXYWH(before.frame.midX - w * 0.5, before.frame.midY - h * 0.5, w, h)
            if (fit.split || !page.containsRect(frame.insetByOrNull(0.5, 0.5)) || intersectsAny(frame, context)) {
                return result
            }
            return result.copy(frame = frame, lines = fit.lines)
        }

        fun refitted(
            index: Int,
            context: List<AidokuRect>,
            limit: Double,
            splitWords: Boolean = false,
            holdFlag: Boolean = false,
        ): AidokuPlacedText = placeBlock(
            ctx, paintable[index], texts[index], page,
            obstacles = obstacles(index, context),
            placedFrames = ctx.withFixed(context),
            source = plan.sources[index],
            cap = plan.caps[index],
            limit = limit,
            splitWords = splitWords,
            hold = holdFlag,
        )

        fun refit(
            index: Int,
            keep: (AidokuPlacedText) -> Boolean,
            fit: (List<AidokuRect>) -> AidokuPlacedText,
        ) {
            val others = frames.indices.filter { it != index }.map { frames[it] }
            val fixedOthers = ctx.withFixed(others)
            for (context in listOf(frames.subList(0, index).toList(), others)) {
                val res = fit(context)
                if (keep(res) && !intersectsAny(res.bounds, fixedOthers)) {
                    placed[index] = res
                    frames[index] = res.bounds
                    return
                }
            }
        }

        for (number in plan.cohorts.indices) {
            val cohort = plan.cohorts[number]
            var size = sizes[number] ?: continue
            val ceiling = cohort.mapNotNull { ceilings[paintable[it].id] }.minOrNull()
            if (ceiling != null) size = min(size, floor(ceiling * 4.0) / 4.0)
            for (index in cohort) {
                if (placed[index].fontPixels < size - 0.01 && splits(index) &&
                    texts[index].widestWord * size / REFERENCE_SIZE > placed[index].frame.width
                ) {
                    refit(index, keep = { it.fontPixels > placed[index].fontPixels + 0.01 }) {
                        refitted(index, it, size, splitWords = true)
                    }
                }
            }
            for (round in 0 until 4) {
                if (round > 0) {
                    val own = if (tuning.layoutFamilyShare < 1.0) firstSizes[number] ?: 0.0 else 0.0
                    val reached = cohort.filter { i ->
                        val minStep = floor(
                            min(plan.caps[i], plan.sources[i] * ONE_LINE_WRAP_CAP) *
                                AidokuCohort.STEPS.last() * 4.0,
                        ) / 4.0
                        firstFits[i] >= max(own, minStep) - 0.01
                    }
                    val fits = reached.map { index ->
                        val fitSize = placed[index].fontPixels
                        val det = paintable[index].detectedBalloon
                        if (fitSize < size - 0.01 && oneWord(placed[index], paintable[index], texts[index]) && det != null) {
                            val line = horizontalFit(ctx, texts[index], size, Double.MAX_VALUE)
                            val spans = min(
                                size,
                                size * det.width / (line.width + 2.0 * ctx.strokeWidth(paintable[index], size)),
                            )
                            if (spans > fitSize + 0.01) freedOut[0] = true
                            if (short) max(fitSize, spans) else fitSize
                        } else {
                            fitSize
                        }
                    }
                    val low = AidokuCohort.lowestFit(
                        fits,
                        reached.map { paintable[it].vertical },
                        reached.map { firstFits[it] },
                    ) ?: break
                    if (low >= size - 0.01) break
                    size = floor(low * 4.0) / 4.0
                }
                for (index in cohort) {
                    if (placed[index].fontPixels > size + 0.01) {
                        refit(index, keep = { it.fontPixels <= placed[index].fontPixels }) { context ->
                            var res = refitted(index, context, size, holdFlag = hold)
                            if (res.fontPixels < size - 0.01 && (splits(index) || index in splitting)) {
                                val sp = refitted(index, context, size, splitWords = true)
                                if (sp.fontPixels > res.fontPixels + 0.01) res = sp
                            }
                            keepLines(res, index, context)
                        }
                    }
                }
            }

            // Cluster rescue for side-by-side vertical columns flattened horizontally.
            val squeezed = cohort.filter {
                paintable[it].vertical && !placed[it].vertical && placed[it].fontPixels < size - 0.01
            }.minByOrNull { placed[it].fontPixels }
            if (squeezed != null) {
                val flat = cohort.filter {
                    paintable[it].vertical && !placed[it].vertical && placed[it].angle == null
                }
                fun beside(a: Int, b: Int): Boolean {
                    val x = sourceBounds[a]
                    val y = sourceBounds[b]
                    val overlap = min(x.maxY, y.maxY) - max(x.minY, y.minY)
                    val gap = max(x.minX, y.minX) - min(x.maxX, y.maxX)
                    return overlap >= 0.5 * min(x.height, y.height) && gap <= CLUSTER_GAP * max(plan.sources[a], plan.sources[b])
                }
                val group = mutableListOf(squeezed)
                var grew = true
                while (grew) {
                    grew = false
                    for (other in flat) {
                        if (other !in group && group.any { beside(it, other) }) {
                            group.add(other)
                            grew = true
                        }
                    }
                }
                if (group.size >= 2) {
                    group.sortBy { sourceBounds[it].minX }
                    val room = group.map { targetBox(ctx, paintable[it], page, plan.sources[it], emptyList()) }
                        .reduce { a, b -> a.union(b) }.intersectOrEmpty(page)
                    val outside = ctx.withFixed(frames.indices.filter { it !in group }.map { frames[it] })
                    val span = group.map { sourceBounds[it] }.reduce { a, b -> a.union(b) }
                    fun narrowest(index: Int, s: Double, height: Double): Pair<AidokuRect, AidokuLayoutFit>? {
                        val inset = ctx.strokeWidth(paintable[index], s)
                        var w = 2.0 * s
                        while (w <= room.width - 2.0 * inset + 0.01) {
                            val fit = horizontalFit(ctx, texts[index], s, w)
                            if (fit.height + 2.0 * inset <= height + 0.01 && fit.width <= w + 0.01 &&
                                (fit.lines.size == 1 || fit.lines.all { l -> l.count { it != ' ' } >= 2 })
                            ) {
                                return AidokuRect.fromXYWH(0.0, 0.0, fit.width + 2.0 * inset, fit.height + 2.0 * inset) to fit
                            }
                            w += 0.25 * s
                        }
                        return null
                    }
                    fun cluster(s: Double): List<AidokuPlacedText>? {
                        val gap = SIDE_GAP * s
                        var h = 1.5 * s
                        while (h <= room.height + 0.01) {
                            val items = group.mapNotNull { narrowest(it, s, h) }
                            if (items.size == group.size) {
                                val total = items.sumOf { it.first.width } + gap * (items.size - 1)
                                if (total <= room.width + 0.01) {
                                    var x = min(max(span.midX - total * 0.5, room.minX), room.maxX - total)
                                    val maxH = items.maxOf { it.first.height }
                                    val top = min(max(span.minY, room.minY), room.maxY - maxH)
                                    val res = ArrayList<AidokuPlacedText>(group.size)
                                    var ok = true
                                    for (gi in group.indices) {
                                        val idx = group[gi]
                                        val (rect, fit) = items[gi]
                                        val frame = AidokuRect.fromXYWH(x, top, rect.width, rect.height)
                                        if (!page.containsRect(frame.insetByOrNull(0.5, 0.5)) || intersectsAny(frame, outside)) {
                                            ok = false
                                            break
                                        }
                                        res.add(AidokuPlacedText(paintable[idx].id, frame, s, false, fit.lines))
                                        x += rect.width + gap
                                    }
                                    if (ok) return res
                                }
                            }
                            h += 0.5 * s
                        }
                        return null
                    }
                    val best = AidokuFontFitSearch.largestFitting(placed[squeezed].fontPixels + 0.25, size) { cluster(it) != null }
                    val found = best?.let(::cluster)
                    if (found != null) {
                        for (gi in group.indices) {
                            val idx = group[gi]
                            placed[idx] = found[gi]
                            frames[idx] = found[gi].bounds
                        }
                    }
                }
            }

            // Short-word one-line promotion.
            for (index in cohort) {
                if (placed[index].fontPixels < size - 0.01 && oneWord(placed[index], paintable[index], texts[index])) {
                    val others = ctx.withFixed(frames.indices.filter { it != index }.map { frames[it] })
                    val one = oneLine(ctx, placed[index], paintable[index], texts[index], size, page, others) ?: continue
                    placed[index] = one
                    frames[index] = one.frame
                }
            }

            val lowFlat = cohort.filter { paintable[it].vertical && !placed[it].vertical }
                .minOfOrNull { placed[it].fontPixels }
            if (lowFlat != null && lowFlat < size - 0.01) {
                for (index in cohort) {
                    if (placed[index].fontPixels > lowFlat + 0.01) {
                        refit(index, keep = { it.fontPixels <= placed[index].fontPixels }) {
                            keepLines(refitted(index, it, lowFlat), index, it)
                        }
                    }
                }
            }
        }

        // Ungrouped blocks never outgrow a larger-source family.
        val grouped = plan.cohorts.flatten().toHashSet()
        for (index in placed.indices) {
            if (index in grouped) continue
            val limit = plan.cohorts
                .filter { c -> AidokuCohort.median(c.map { plan.sources[it] }) > plan.sources[index] }
                .mapNotNull { c -> c.maxOfOrNull { placed[it].fontPixels } }
                .minOrNull() ?: continue
            plan.caps[index] = min(plan.caps[index], limit)
            if (placed[index].fontPixels > limit + 0.01) {
                refit(index, keep = { it.fontPixels <= limit + 0.01 }) { refitted(index, it, limit) }
            }
        }

        if (tuning.layoutGrow) {
            AidokuLayoutAlign.grow(ctx, placed, paintable, texts, plan, page, { obstacles(it, emptyList()) }, relief, between = false)
        }
        if (tuning.layoutBalloonSpill > 0.0) {
            AidokuLayoutBalloons.spill(ctx, placed, paintable, texts, plan, page, { obstacles(it, emptyList()) }, ::balloons)
        }
        if (tuning.layoutGrow) {
            AidokuLayoutAlign.grow(ctx, placed, paintable, texts, plan, page, { obstacles(it, emptyList()) }, relief = false, between = true)
        }

        val (lines, tops, rewrapped) = AidokuLayoutAlign.alignStarts(ctx, placed, paintable, plan.sources, page, plan.cohorts, texts)
        val leveled = lines.flatten().toHashSet()
        val lineTops = tops.map { line -> placed[line[0]].frame.minY }
        AidokuLayoutAlign.alignStacks(ctx, placed, paintable, plan.sources, page)
        if (tuning.layoutBalloonWide) {
            val before = placed.toList()
            AidokuLayoutBalloons.widen(ctx, placed, paintable, texts, page, plan.sources, late = false, rewrapped = rewrapped)
            AidokuLayoutBalloons.loosen(ctx, placed, paintable, texts, before, plan.cohorts, page)
        }
        AidokuLayoutBalloons.fillBalloons(ctx, placed, paintable, texts, page, leveled)
        if (tuning.layoutBalloonCentre) AidokuLayoutBalloons.centreInBalloons(ctx, placed, paintable, page, leveled)
        AidokuLayoutBalloons.spreadRows(ctx, placed, paintable, texts, page)
        if (tuning.layoutBalloonCentre) AidokuLayoutBalloons.centreInBalloons(ctx, placed, paintable, page, leveled)
        AidokuLayoutAlign.rejoinTops(ctx, placed, paintable, plan.sources, page, tops)
        AidokuLayoutAlign.spaceApart(ctx, placed, paintable, page)
        AidokuLayoutAlign.keepReadingOrder(ctx, placed, paintable, page)

        // Left-set multi-line horizontal source captions keep their left edge.
        for (index in placed.indices) {
            if (placed[index].vertical) continue
            placed[index] = placed[index].copy(leading = false)
            val srcLines = paintable[index].lines
            if (placed[index].angle != null || placed[index].lines.size < 2 ||
                paintable[index].vertical || paintable[index].detectedBalloon != null || srcLines.size < 2
            ) {
                continue
            }
            val tolerance = srcLines.map { it.bounds.height }.sorted()[srcLines.size / 2] * 0.5
            val starts = srcLines.map { it.bounds.minX }
            val ends = srcLines.map { it.bounds.maxX }
            if (starts.max() - starts.min() <= tolerance && ends.max() - ends.min() > tolerance) {
                val cur = placed[index]
                val x = min(max(paintable[index].bounds.minX, page.minX), page.maxX - cur.frame.width)
                val frame = AidokuRect.fromXYWH(x, cur.frame.minY, cur.frame.width, cur.frame.height)
                val others = ctx.withFixed(placed.indices.filter { it != index }.map { placed[it].bounds })
                placed[index] = if (!intersectsAny(frame, others)) {
                    cur.copy(leading = true, frame = frame)
                } else {
                    cur.copy(leading = true)
                }
            }
        }

        if (tuning.layoutConfine) AidokuLayoutBalloons.confine(ctx, placed, paintable, texts, page)
        AidokuLayoutAlign.relevel(ctx, placed, paintable, texts, page, tops, lineTops)

        for (line in lines) {
            if (!line.all { placed[it].angle == null }) continue
            val top = line.minOfOrNull { placed[it].frame.minY } ?: continue
            val rest = ctx.withFixed(placed.indices.filter { it !in line }.map { placed[it].bounds })
            for (index in line) {
                if (placed[index].frame.minY <= top + 0.5) continue
                val cur = placed[index]
                val frame = AidokuRect.fromXYWH(cur.frame.minX, top, cur.frame.width, cur.frame.height)
                if (page.containsRect(frame.insetByOrNull(0.5, 0.5)) && !intersectsAny(frame, rest)) {
                    placed[index] = cur.copy(frame = frame)
                }
            }
        }

        for (ti in tops.indices) {
            val line = tops[ti]
            val top = lineTops[ti]
            if (line.size < 2 || !line.all { placed[it].angle == null && !placed[it].vertical }) continue
            val atCount = line.count { abs(placed[it].frame.minY - top) < 0.5 }
            if (atCount * 2 <= line.size) continue
            for (index in line) {
                val cur = placed[index]
                if (abs(cur.frame.minY - top) < 0.5 || paintable[index].detectedBalloon != null ||
                    abs(cur.frame.minY - top) > cur.fontPixels
                ) {
                    continue
                }
                val frame = AidokuRect.fromXYWH(cur.frame.minX, top, cur.frame.width, cur.frame.height)
                val rest = ctx.withFixed(placed.indices.filter { it != index }.map { placed[it].bounds })
                val foreign = paintable.indices.filter { it != index }
                    .mapNotNull { paintable[it].detectedBalloon }
                    .filter { it != paintable[index].detectedBalloon }
                if (page.containsRect(frame.insetByOrNull(0.5, 0.5)) && !intersectsAny(frame, rest) &&
                    (!intersectsAny(frame, foreign) || intersectsAny(cur.frame, foreign))
                ) {
                    placed[index] = cur.copy(frame = frame)
                }
            }
        }

        for (index in placed.indices) {
            val det = paintable[index].detectedBalloon ?: continue
            val cur = placed[index]
            if (cur.angle != null || cur.vertical) continue
            val em = cur.fontPixels
            val src = paintable[index].bounds
            val other = placed.indices.firstOrNull { o ->
                o != index && paintable[o].detectedBalloon == null && placed[o].angle == null && !placed[o].vertical &&
                    abs(paintable[o].bounds.minY - src.minY) <= 0.1 * min(em, placed[o].fontPixels) &&
                    max(paintable[o].bounds.minX, src.minX) - min(paintable[o].bounds.maxX, src.maxX) <= 2.0 * min(em, placed[o].fontPixels)
            } ?: continue
            val shift = placed[other].frame.minY - cur.frame.minY
            if (abs(shift) < 0.5 || abs(shift) > 2.0 * em) continue
            val frame = cur.frame.offsetBy(0.0, shift)
            val rest = ctx.withFixed(placed.indices.filter { it != index }.map { placed[it].bounds })
            if (det.insetBy(-1.0, -1.0).containsRect(frame) &&
                page.containsRect(frame.insetByOrNull(0.5, 0.5)) && !intersectsAny(frame, rest)
            ) {
                placed[index] = cur.copy(frame = frame)
            }
        }

        // Free text split from one source region stacks in reading order.
        run {
            val free = placed.indices.filter { paintable[it].detectedBalloon == null && !placed[it].vertical }
            val parent = HashMap<Int, Int>(free.size)
            for (i in free) parent[i] = i
            fun root(x: Int): Int {
                var r = x
                while (parent[r] != r) r = parent[r]!!
                return r
            }
            for (a in free) {
                for (b in free) {
                    if (b == a) continue
                    val outer = paintable[a].bounds
                    val innerRect = paintable[b].bounds
                    val shared = outer.intersectOrEmpty(innerRect)
                    if (!shared.isEmpty && outer.area > innerRect.area && shared.area >= 0.8 * innerRect.area) {
                        parent[root(b)] = root(a)
                    }
                }
            }
            for (group in free.groupBy { root(it) }.values) {
                if (group.size < 2) continue
                val slant = group.filter { placed[it].angle != null }
                    .maxByOrNull { paintable[it].bounds.width }?.let { placed[it].angle }
                fun key(i: Int): Double {
                    if (slant == null) return paintable[i].readingOrder.toDouble()
                    return -kotlin.math.sin(slant) * paintable[i].bounds.midX + kotlin.math.cos(slant) * paintable[i].bounds.midY
                }
                val order = group.sortedWith(compareBy({ key(it) }, { paintable[it].id }))
                val inverted = (0 until order.size - 1).any {
                    placed[order[it + 1]].bounds.minY < placed[order[it]].bounds.minY - 0.5
                }
                if (!inverted) continue
                var trial = placed.toMutableList()
                var top = order.minOf { placed[it].bounds.minY }
                val first = top
                for ((rank, index) in order.withIndex()) {
                    if (slant != null) {
                        val ax = -kotlin.math.sin(slant)
                        val ay = kotlin.math.cos(slant)
                        val lx = kotlin.math.cos(slant)
                        val ly = kotlin.math.sin(slant)
                        fun span(item: AidokuPlacedText, vx: Double, vy: Double): Pair<Double, Double> {
                            val f = item.frame
                            val a = item.angle ?: 0.0
                            val ca = kotlin.math.cos(a)
                            val sa = kotlin.math.sin(a)
                            var lo = Double.POSITIVE_INFINITY
                            var hi = Double.NEGATIVE_INFINITY
                            val xs = doubleArrayOf(f.minX, f.maxX, f.minX, f.maxX)
                            val ys = doubleArrayOf(f.minY, f.minY, f.maxY, f.maxY)
                            for (k in 0 until 4) {
                                val dx = xs[k] - f.midX
                                val dy = ys[k] - f.midY
                                val px = f.midX + dx * ca - dy * sa
                                val py = f.midY + dx * sa + dy * ca
                                val p = px * vx + py * vy
                                if (p < lo) lo = p
                                if (p > hi) hi = p
                            }
                            return lo to hi
                        }
                        if (rank == 0) {
                            val cur = trial[index]
                            trial[index] = cur.copy(frame = cur.frame.offsetBy(0.0, first - cur.bounds.minY))
                            continue
                        }
                        val mine = span(trial[index], lx, ly)
                        val need = (0 until rank).maxOf { r ->
                            val eIdx = order[r]
                            val other = span(trial[eIdx], ax, ay)
                            val beside = span(trial[eIdx], lx, ly)
                            if (min(beside.second, mine.second) > max(beside.first, mine.first)) {
                                other.second + tuning.layoutFrameGap * trial[eIdx].fontPixels
                            } else {
                                other.second
                            }
                        }
                        val cur = trial[index]
                        trial[index] = cur.copy(frame = cur.frame.offsetBy(0.0, (need - span(cur, ax, ay).first) / ay))
                        continue
                    }
                    val cur = trial[index]
                    trial[index] = cur.copy(frame = cur.frame.offsetBy(0.0, top - cur.bounds.minY))
                    top = trial[index].bounds.maxY + tuning.layoutFrameGap * trial[index].fontPixels
                }
                val rest = ctx.withFixed(placed.indices.filter { it !in group }.map { placed[it].bounds })
                val allOk = order.all { page.containsRect(trial[it].frame.insetByOrNull(0.5, 0.5)) && !intersectsAny(trial[it].bounds, rest) } &&
                    (slant != null || order.all { a -> order.all { b -> a == b || !trial[a].bounds.intersects(trial[b].bounds) } })
                if (allOk) placed = trial
            }
        }

        // Balance squeezed free frames between above/below neighbors.
        for (index in placed.indices) {
            if (paintable[index].detectedBalloon != null || placed[index].angle != null || placed[index].vertical) continue
            val cur = placed[index]
            val frame = cur.frame
            val em = cur.fontPixels
            val rest = placed.indices.filter { it != index }.map { placed[it].bounds }
                .filter { min(it.maxX, frame.maxX) - max(it.minX, frame.minX) > 0.5 }
            val below = rest.filter { it.minY >= frame.maxY - 0.5 }.minByOrNull { it.minY } ?: continue
            val above = rest.filter { it.maxY <= frame.minY + 0.5 }.maxByOrNull { it.maxY } ?: continue
            val under = below.minY - frame.maxY
            val over = frame.minY - above.maxY
            if (under >= 0.2 * em || over <= 2.0 * under) continue
            val lift = min((over - under) * 0.5, max(0.0, frame.midY - paintable[index].bounds.midY))
            if (lift < 0.5) continue
            val moved = frame.offsetBy(0.0, -lift)
            val others = ctx.withFixed(placed.indices.filter { it != index }.map { placed[it].bounds })
            if (page.containsRect(moved.insetByOrNull(0.5, 0.5)) && !intersectsAny(moved, others)) {
                placed[index] = cur.copy(frame = moved)
            }
        }

        if (tuning.layoutBalloonWide) {
            AidokuLayoutBalloons.widen(ctx, placed, paintable, texts, page, plan.sources, late = true)
        }
        AidokuLayoutBalloons.makeRoom(ctx, placed, paintable, texts, page)
        AidokuLayoutBalloons.settleInRows(ctx, placed, paintable, page)
        AidokuLayoutBalloons.keepSourceLines(ctx, placed, paintable, texts, page)
        AidokuLayoutAlign.centreRows(ctx, placed, paintable, page)
        AidokuLayoutAlign.keepOffEdge(ctx, placed, paintable, page)
        return placed
    }

    internal fun horizontalFit(
        ctx: AidokuLayoutContext,
        text: AidokuMeasuredText,
        size: Double,
        width: Double,
    ): AidokuLayoutFit {
        val scale = size / REFERENCE_SIZE
        val limit = max(width * WIDTH_SLACK, 1.0) / scale
        val key = text.id?.let { AidokuWrapKey(it, text.fill, text.strict, text.tidy, limit) }
        val wrapped = key?.let { ctx.memo.wraps[it] } ?: text.wrap { limit }.also {
            if (key != null) ctx.memo.wraps[key] = it
        }
        val h = if (wrapped.lines.isEmpty()) 0.0 else ((wrapped.lines.size - 1) * LINE_HEIGHT_EM + INK_HEIGHT_EM) * size
        return AidokuLayoutFit(size, wrapped.lines, wrapped.widest * scale, h, vertical = false, split = wrapped.split)
    }

    internal fun verticalFit(text: AidokuMeasuredText, size: Double, height: Double): AidokuLayoutFit {
        val cells = max(1, (height / (size * VERTICAL_ADVANCE_EM)).toInt())
        val columns = text.columns(cells)
        val longest = columns.maxOfOrNull { textClusters(it).size.toDouble() } ?: 0.0
        val w = if (columns.isEmpty()) 0.0 else ((columns.size - 1) * LINE_HEIGHT_EM + 1.0) * size
        return AidokuLayoutFit(size, columns, w, longest * size * VERTICAL_ADVANCE_EM, vertical = true)
    }

    internal fun fits(fit: AidokuLayoutFit, boxW: Double, boxH: Double): Boolean =
        fit.width <= boxW + 0.01 && fit.height <= boxH + 0.01 && fit.lines.isNotEmpty()

    internal fun largestFit(
        ctx: AidokuLayoutContext,
        text: AidokuMeasuredText,
        boxW: Double,
        boxH: Double,
        vertical: Boolean,
        minimum: Double,
        maximum: Double,
    ): AidokuLayoutFit? {
        fun probe(size: Double): AidokuLayoutFit =
            if (vertical) verticalFit(text, size, boxH) else horizontalFit(ctx, text, size, boxW)
        val size = AidokuFontFitSearch.largestFitting(minimum, max(minimum, maximum)) {
            fits(probe(it), boxW, boxH)
        } ?: return null
        return probe(size)
    }

    internal fun clipExpansion(
        original: AidokuRect,
        expanded: AidokuRect,
        obstacles: List<AidokuRect>,
    ): AidokuRect {
        var minX = expanded.minX
        var maxX = expanded.maxX
        var minY = expanded.minY
        var maxY = expanded.maxY
        for (obs in obstacles) {
            if (obs.intersects(original)) continue
            val candidate = AidokuRect(minX, minY, maxX, maxY)
            if (!obs.intersects(candidate)) continue
            var bestSide = -1
            var bestLoss = Double.POSITIVE_INFINITY
            if (obs.minX >= original.maxX) {
                val loss = (maxX - obs.minX) * (maxY - minY)
                if (loss < bestLoss) { bestLoss = loss; bestSide = 0 }
            }
            if (obs.maxX <= original.minX) {
                val loss = (obs.maxX - minX) * (maxY - minY)
                if (loss < bestLoss) { bestLoss = loss; bestSide = 1 }
            }
            if (obs.minY >= original.maxY) {
                val loss = (maxY - obs.minY) * (maxX - minX)
                if (loss < bestLoss) { bestLoss = loss; bestSide = 2 }
            }
            if (obs.maxY <= original.minY) {
                val loss = (obs.maxY - minY) * (maxX - minX)
                if (loss < bestLoss) { bestLoss = loss; bestSide = 3 }
            }
            when (bestSide) {
                0 -> maxX = min(maxX, obs.minX)
                1 -> minX = max(minX, obs.maxX)
                2 -> maxY = min(maxY, obs.minY)
                3 -> minY = max(minY, obs.maxY)
            }
        }
        return AidokuRect.fromXYWH(minX, minY, max(0.0, maxX - minX), max(0.0, maxY - minY))
    }

    fun sourcePixels(block: AidokuBlock): Double {
        val thickness = block.lines.map { if (block.vertical) it.bounds.width else it.bounds.height }.sorted()
        val size = block.style?.fontPixels
        if (size != null && size.isFinite() && size > 0.0) {
            if (thickness.size >= 2 && size < thickness[thickness.size / 2] / 1.1 / 3.0) {
                return thickness[thickness.size / 2] / 1.2
            }
            if (!block.vertical && block.lines.size >= 2) {
                val pitch = block.bounds.height / block.lines.size.toDouble()
                if (size > pitch / 1.1) return pitch / 1.1
            }
            return size
        }
        if (thickness.isNotEmpty()) return max(FLOOR_PIXELS, thickness[thickness.size / 2] / 1.1)
        return max(FLOOR_PIXELS, min(block.bounds.width, block.bounds.height) / 3.0)
    }

    internal fun targetBox(
        ctx: AidokuLayoutContext,
        block: AidokuBlock,
        page: AidokuRect,
        source: Double,
        obstacles: List<AidokuRect>,
    ): AidokuRect {
        val bounds = block.bounds.intersectOrEmpty(page)
        val balloon = block.balloon?.intersection(page)
        if (!isPanel(block, page) && balloon != null && !balloon.isEmpty && balloon.width >= 8.0 && balloon.height >= 8.0) {
            val inset = min(balloon.width, balloon.height) * ctx.tuning.layoutBalloonInset
            return balloon.insetBy(inset, inset)
        }
        val base = if (bounds.isEmpty) AidokuRect.fromXYWH(page.midX, page.midY, 1.0, 1.0) else bounds
        val margin = min(24.0, max(4.0, source * MARGIN_RATIO))
        val expanded = base.insetBy(-margin, -margin).intersectOrEmpty(page)
        return clipExpansion(base, expanded, obstacles)
    }

    internal fun placeBlock(
        ctx: AidokuLayoutContext,
        block: AidokuBlock,
        text: AidokuMeasuredText,
        page: AidokuRect,
        obstacles: List<AidokuRect>,
        placedFrames: List<AidokuRect>,
        source: Double,
        cap: Double,
        limit: Double? = null,
        balloons: List<AidokuRect> = emptyList(),
        spill: Boolean = false,
        splitWords: Boolean = false,
        flatSpans: Boolean = false,
        hold: Boolean = false,
    ): AidokuPlacedText {
        val input = AidokuFitInput(
            block, text.id, text.fill, text.strict, text.tidy, page, obstacles, placedFrames,
            source, cap, limit, balloons, spill, splitWords, flatSpans, hold,
        )
        ctx.memo.fits[input]?.let { return it }
        fun once(frames: List<AidokuRect>): AidokuPlacedText = placeBlockOnce(
            ctx, block, text, page, obstacles, frames, source, cap,
            limit, balloons, spill, splitWords, flatSpans, hold,
        )
        val gap = ctx.tuning.layoutFrameGap * source
        var fit = once(placedFrames)
        if (gap > 0.0 && placedFrames.isNotEmpty()) {
            val spaced = once(placedFrames.map { it.insetBy(-gap, -gap) })
            if (spaced.fontPixels >= fit.fontPixels - 0.01) fit = spaced
        }
        ctx.memo.fits[input] = fit
        return fit
    }

    private fun placeBlockOnce(
        ctx: AidokuLayoutContext,
        block: AidokuBlock,
        text: AidokuMeasuredText,
        page: AidokuRect,
        obstacles: List<AidokuRect>,
        placedFrames: List<AidokuRect>,
        source: Double,
        cap: Double,
        limit: Double?,
        balloons: List<AidokuRect>,
        spillAllowed: Boolean,
        splitWords: Boolean,
        flatSpans: Boolean,
        hold: Boolean,
    ): AidokuPlacedText {
        var maximum = min(cap, limit ?: cap)
        val target = targetBox(ctx, block, page, source, obstacles)
        val held = block.detectedBalloon?.takeIf { source >= 0.75 * it.width }
        fun strokeInset(size: Double): Double = ctx.strokeWidth(block, size)
        fun oneLetter(f: AidokuLayoutFit): Boolean = f.lines.any { l -> textClusters(l.filter { it != ' ' }).size < 2 }
        fun lone(f: AidokuLayoutFit): Boolean = f.lines.size >= 2 && oneLetter(f)
        fun columnLike(f: AidokuLayoutFit): Boolean = f.vertical || (f.split && oneLetter(f))
        val loose = text.copy(strict = false)
        var active = text

        fun verticalOption(innerW: Double, innerH: Double, horizontal: AidokuLayoutFit?, t: AidokuMeasuredText): AidokuLayoutFit? {
            if (!ctx.allowVerticalOption) return null
            if (ctx.preferVertical) {
                largestFit(ctx, t, innerW, innerH, vertical = true, minimum = ctx.floorPixels, maximum = maximum)?.let {
                    return it
                }
            }
            if (!block.vertical || innerH < innerW * 1.5) return null
            val stacked = horizontal?.let(::isStacked) ?: false
            if (!stacked && !(innerH >= innerW * 3.0 && t.characterCount <= 24)) return null
            val vert = largestFit(ctx, t, innerW, innerH, vertical = true, minimum = ctx.floorPixels, maximum = maximum) ?: return null
            if (horizontal != null) {
                val reject = if (stacked) vert.size < horizontal.size * STACKED_VERTICAL_RATIO else horizontal.size * 1.5 >= vert.size
                if (reject) return null
            }
            return vert
        }

        fun fitWithText(bx: AidokuRect, t: AidokuMeasuredText): AidokuLayoutFit? {
            val inset = strokeInset(cap)
            var innerW = max(1.0, bx.width - 2.0 * inset)
            val innerH = max(1.0, bx.height - 2.0 * inset)
            if (block.balloon != null && block.bounds.height >= block.bounds.width * 1.4) {
                innerW = min(
                    innerW,
                    maxOf(block.bounds.width * ctx.tuning.layoutTallWidth, cap * 3.5, t.widestWord * cap / REFERENCE_SIZE),
                )
            }
            var horizontal = largestFit(ctx, t, innerW, innerH, vertical = false, minimum = ctx.floorPixels, maximum = maximum)
                ?: return verticalOption(innerW, innerH, null, t)
            val widest = t.widestWord
            val free = if (maximum < cap) {
                largestFit(ctx, t, innerW, innerH, vertical = false, minimum = ctx.floorPixels, maximum = cap) ?: horizontal
            } else {
                horizontal
            }
            if (widest > 0.0 && free.lines.size > 1 && !splitWords) {
                val whole = innerW * WIDTH_SLACK * REFERENCE_SIZE / widest
                if (whole < free.size && whole >= max(ctx.floorPixels, free.size * ctx.tuning.layoutWholeWordRatio)) {
                    largestFit(ctx, t, innerW, innerH, vertical = false, minimum = ctx.floorPixels, maximum = min(whole, maximum))?.let {
                        horizontal = it
                    }
                }
            }
            if (maximum < cap && horizontal.split && !horizontal.vertical && !free.vertical &&
                lone(horizontal) && !lone(free) && free.size > horizontal.size
            ) {
                val kept = horizontalFit(ctx, t, horizontal.size, free.width * horizontal.size / free.size + 0.01)
                if (kept.lines.size == free.lines.size && !lone(kept) && fits(kept, innerW, innerH)) {
                    horizontal = kept
                }
            }
            val keep = ctx.tuning.layoutOneLine
            if (keep < 1.0 && !ctx.preferVertical && !block.vertical && block.lines.size == 1 && horizontal.lines.size > 1 && !horizontal.vertical) {
                val wrapCap = max(ctx.floorPixels, source * ONE_LINE_WRAP_CAP)
                val oneLineSize = AidokuFontFitSearch.largestFitting(
                    max(ctx.floorPixels, min(horizontal.size, wrapCap) * keep),
                    horizontal.size,
                ) { s ->
                    val line = horizontalFit(ctx, t, s, innerW)
                    line.lines.size == 1 && fits(line, innerW, innerH)
                }
                if (oneLineSize != null) return horizontalFit(ctx, t, oneLineSize, innerW)
                if (horizontal.size > wrapCap + 0.01) {
                    largestFit(ctx, t, innerW, innerH, vertical = false, minimum = ctx.floorPixels, maximum = wrapCap)?.let {
                        horizontal = it
                    }
                }
            }
            return verticalOption(innerW, innerH, horizontal, t) ?: horizontal
        }

        fun fitBox(bx: AidokuRect): AidokuLayoutFit? {
            var chosen = fitWithText(bx, text)
            var base = text
            val strictSize = chosen?.size
            val relaxed = fitWithText(bx, loose)
            if (strictSize != null && relaxed != null && strictSize < relaxed.size * STRICT_RULE_RATIO) {
                chosen = relaxed
                base = loose
            }
            active = base
            return chosen
        }

        fun largest(roomW: Double, roomH: Double, make: (AidokuMeasuredText, Double) -> AidokuLayoutFit, holds: (AidokuLayoutFit) -> Boolean): Pair<AidokuLayoutFit, AidokuMeasuredText>? {
            for (cand in listOf(text, loose)) {
                val s = AidokuFontFitSearch.largestFitting(ctx.floorPixels, max(ctx.floorPixels, maximum)) { holds(make(cand, it)) }
                if (s != null) return make(cand, s) to cand
            }
            return null
        }

        fun clear(rect: AidokuRect): Boolean =
            !intersectsAny(rect, placedFrames) && page.containsRect(rect.insetByOrNull(0.5, 0.5))

        val start = carve(target, placedFrames, page)
        var box = start
        var chosen = fitBox(box)
        if (chosen == null) {
            val bounds = block.bounds.intersectOrEmpty(page)
            val anchor = if (start != target || bounds.isEmpty) start else bounds
            val panelBox = block.panel?.union(start) ?: page
            for (step in 1..6) {
                val dx = start.width * 0.2 * step + source * step
                val dy = start.height * 0.1 * step
                val expanded = start.insetBy(-dx, -dy).intersectOrEmpty(panelBox).intersectOrEmpty(page)
                box = clipExpansion(anchor, expanded, obstacles).union(start)
                val found = fitBox(box)
                if (found != null) { chosen = found; break }
            }
        }

        val spillDist = if (!spillAllowed) {
            0.0
        } else if (chosen != null && columnLike(chosen)) {
            min(ctx.tuning.layoutBalloonSpill * source, SPILL_SHARE * (block.detectedBalloon?.width ?: Double.MAX_VALUE))
        } else {
            ctx.tuning.layoutBalloonSpill * source
        }
        val small0 = chosen
        if (spillDist > 0.0 && block.balloon != null && box == start && small0 != null && small0.size < min(maximum, source) - 0.5) {
            val wide = start.insetBy(-spillDist, -spillDist)
                .intersectOrEmpty(block.panel?.union(start) ?: page).intersectOrEmpty(page)
            var grown = clipExpansion(start, wide, obstacles + placedFrames + balloons)
            if (held != null) {
                val lx = max(grown.minX, held.minX)
                val rx = min(grown.maxX, held.maxX)
                grown = AidokuRect.fromXYWH(lx, grown.minY, max(start.width, rx - lx), grown.height)
            }
            val prevMax = maximum
            val prevActive = active
            maximum = min(maximum, max(source, small0.size))
            val found = if (grown.width > start.width + 0.5 || grown.height > start.height + 0.5) fitBox(grown) else null
            if (found != null && found.size > small0.size + 0.5 &&
                !(ctx.preferVertical && small0.vertical && !found.vertical) &&
                (found.lines.size <= small0.lines.size || (small0.vertical && !found.vertical && !oneLetter(found)))
            ) {
                chosen = found
                box = grown
            } else {
                active = prevActive
            }
            maximum = prevMax
        }

        var flattened = false
        val isMargin = block.panel == null && block.role == AidokuRole.NARRATION &&
            (block.bounds.minX - page.minX < 0.05 * page.width || page.maxX - block.bounds.maxX < 0.05 * page.width)
        val strip = isMargin || (block.panel?.let { it.width < NARROW_PANEL * source } == true)
        val title = source >= TITLE_SHARE * page.width && block.bounds.height >= 2.0 * block.bounds.width
        val keepColumn = ctx.allowVerticalOption && block.vertical && block.detectedBalloon == null && block.lines.size == 1 &&
            (strip || title || (block.keepsColumn == true && block.bounds.height >= COLUMN_ASPECT * block.bounds.width))
        var columnLean = 0.0
        if (keepColumn) {
            val own = title && !strip && block.keepsColumn != true
            val run = if (own) block.bounds.insetBy(-0.5 * source, 0.0) else box.insetBy(-0.5 * source, -page.height)
            val tall = run.intersectOrEmpty(if (own) page else block.panel?.union(box) ?: page).intersectOrEmpty(page)
            val grown = clipExpansion(box, tall, obstacles + placedFrames + balloons)
            val inset = strokeInset(cap)
            val roomW = max(1.0, grown.width - 2.0 * inset)
            var roomH = max(1.0, grown.height - 2.0 * inset)
            if (own && block.lines.size == 1 && block.lines[0].polygon.size == 4) {
                val lean = AidokuRotation.angle(block)
                val q = block.lines[0].polygon
                if (abs(lean) >= UPRIGHT_LEAN) {
                    val ax = (q[0].x + q[1].x) * 0.5 - (q[3].x + q[2].x) * 0.5
                    val ay = (q[0].y + q[1].y) * 0.5 - (q[3].y + q[2].y) * 0.5
                    val cx = (q[1].x + q[2].x) * 0.5 - (q[0].x + q[3].x) * 0.5
                    val cy = (q[1].y + q[2].y) * 0.5 - (q[0].y + q[3].y) * 0.5
                    val axis = max(hypot(ax, ay), hypot(cx, cy))
                    roomH = min(roomH, max(1.0, axis - 2.0 * inset))
                    columnLean = lean
                }
            }
            largest(roomW, roomH, { t, s -> verticalFit(t, s, roomH) }, { it.lines.size == 1 && fits(it, roomW, roomH) })?.let {
                chosen = it.first
                active = it.second
                box = grown
            }
        }

        val colChoice = chosen
        if (colChoice != null && !(keepColumn && colChoice.vertical) && !(ctx.preferVertical && colChoice.vertical) && columnLike(colChoice)) {
            val panel = block.panel?.takeIf { it.width >= NARROW_PANEL * source }?.union(box) ?: page
            val wide = box.insetBy(-HORIZONTAL_REACH * source, 0.0)
                .intersectOrEmpty(panel)
                .intersectOrEmpty(AidokuLayoutAlign.inner(page, block.bounds, source).union(box))
            val grown = if (block.detectedBalloon != null) start else clipExpansion(box, wide, obstacles + placedFrames + balloons)
            val inset = strokeInset(cap)
            val roomW = max(1.0, grown.width - 2.0 * inset)
            val roomH = max(1.0, grown.height - 2.0 * inset)
            largest(roomW, roomH, { t, s -> horizontalFit(ctx, t, s, roomW) }, { fits(it, roomW, roomH) && !lone(it) })?.let {
                chosen = it.first
                active = it.second
                box = grown
                flattened = true
            }
        }

        var fitted: AidokuLayoutFit = if (chosen != null) {
            compact(ctx, chosen, active, box, strokeInset(chosen.size), block.bounds.height)
        } else {
            val inset = strokeInset(ctx.floorPixels)
            var size = ctx.floorPixels
            var candidate = horizontalFit(ctx, active, size, max(1.0, box.width - 2.0 * inset))
            var guardCount = 0
            while ((candidate.height + 2.0 * inset > page.height || candidate.width + 2.0 * inset > page.width) && guardCount < 6) {
                size /= 2.0
                candidate = horizontalFit(ctx, active, size, min(page.width, max(box.width, page.width * 0.5)))
                guardCount++
            }
            candidate
        }

        var current = fitted
        val anchorX = block.bounds.midX
        val anchorY = block.bounds.midY
        var frame = frameFor(current, box, strokeInset(current.size), page, anchorX, anchorY)

        var shaped = false
        val oneLineFlag = ctx.tuning.layoutOneLine < 1.0 && !block.vertical && block.lines.size == 1 && fitted.lines.size == 1
        val rows = block.rows
        if (rows != null && !fitted.vertical && !oneLineFlag && (!flattened || flatSpans) && box == target && target == start) {
            val whole = active.widestWord * fitted.size / REFERENCE_SIZE <= (box.width - 2.0 * strokeInset(fitted.size)) * WIDTH_SLACK
            var rescue = ctx.tuning.layoutSpanWhole
            var unsplit = false
            if (rescue > 0.0 && fitted.split &&
                AidokuFontFitSearch.largestFitting(fitted.size * rescue, maximum) { s ->
                    spanFit(active, s, rows, anchorY, strokeInset(s), whole = true) != null
                } != null
            ) {
                unsplit = true
                if (hold && maximum < cap - 0.01) {
                    val prevMax = maximum
                    val prevActive = active
                    maximum = cap
                    val free = fitBox(box)
                    if (free != null && free.split && !free.vertical &&
                        AidokuFontFitSearch.largestFitting(free.size * rescue, cap) { s ->
                            spanFit(active, s, rows, anchorY, strokeInset(s), whole = true) != null
                        } == null
                    ) {
                        rescue = 1.0
                        ctx.holdDiverged = true
                    }
                    maximum = prevMax
                    active = prevActive
                }
            }
            fun probe(s: Double): Pair<AidokuLayoutFit, Double>? {
                val res = spanFit(active, s, rows, anchorY, strokeInset(s), whole || unsplit) ?: return null
                if (held != null && res.first.width + 2.0 * strokeInset(s) > held.width + 0.5) return null
                if (splitWords && lone(res.first) && !lone(fitted)) return null
                return res
            }
            val bestSize = AidokuFontFitSearch.largestFitting(fitted.size * (if (unsplit) rescue else 1.03), maximum) {
                probe(it) != null
            }
            val found = bestSize?.let(::probe)
            if (found != null) {
                val stroke = strokeInset(bestSize)
                val cand = AidokuRect.fromXYWH(
                    rows.centre - found.first.width * 0.5 - stroke,
                    found.second - stroke,
                    found.first.width + 2.0 * stroke,
                    found.first.height + 2.0 * stroke,
                )
                val inside = !flattened || (block.detectedBalloon?.let {
                    AidokuLayoutBalloons.insideEllipse(cand, it, -BALLOON_OVERFLOW * bestSize)
                } ?: true)
                if (clear(cand) && inside) {
                    current = found.first
                    fitted = found.first
                    frame = cand
                    shaped = true
                }
            }
        }

        if (!shaped && intersectsAny(frame, placedFrames)) {
            var trial = current
            for (attempt in 0..4) {
                if (attempt > 0) {
                    val s = max(min(ctx.floorPixels, trial.size), trial.size * 0.85)
                    if (s >= trial.size) break
                    trial = if (trial.vertical) verticalFit(active, s, box.height)
                    else horizontalFit(ctx, active, s, box.width - 2.0 * strokeInset(s))
                }
                val free = alignedFrames(trial, box, strokeInset(trial.size), page).firstOrNull { !intersectsAny(it, placedFrames) }
                if (free != null) {
                    current = trial
                    frame = free
                    break
                }
            }
        }

        var result = AidokuPlacedText(block.id, frame, current.size, current.vertical, current.lines)
        if (columnLean != 0.0 && current.vertical) {
            val q = block.lines[0].polygon
            val cx = q.sumOf { it.x.toDouble() } * 0.25
            val cy = q.sumOf { it.y.toDouble() } * 0.25
            val turned = AidokuRect.fromXYWH(cx - frame.width * 0.5, cy - frame.height * 0.5, frame.width, frame.height)
            val outer = AidokuRotation.bounds(AidokuRect.fromXYWH(0.0, 0.0, turned.width, turned.height), columnLean)
            val rotBounds = AidokuRect.fromXYWH(cx - outer.width * 0.5, cy - outer.height * 0.5, outer.width, outer.height)
            if (clear(rotBounds)) {
                result = result.copy(frame = turned, angle = columnLean)
            }
        }

        val lean = if (shaped) 0.0 else AidokuRotation.angle(block)
        val angle = if (block.vertical && abs(lean) < UPRIGHT_LEAN) 0.0 else lean
        if (angle != 0.0 && !current.vertical) {
            val stroke = strokeInset(current.size)
            val innerW = box.width - 2.0 * stroke
            val innerH = box.height - 2.0 * stroke
            val capInset = strokeInset(cap)
            val room = AidokuRotation.inscribed(innerW, innerH, angle)
            if (room != null) {
                val found = fitBox(AidokuRect.fromXYWH(0.0, 0.0, room.first + 2.0 * capInset, room.second + 2.0 * capInset))
                if (found != null && !found.vertical && found.size <= current.size + 0.01 && found.size >= current.size * ROTATION_SIZE_RATIO) {
                    val tilted = compact(ctx, found, active, AidokuRect.fromXYWH(0.0, 0.0, room.first, room.second), 0.0, block.bounds.height)
                    val pad = 2.0 * strokeInset(tilted.size)
                    val tw = tilted.width + pad
                    val th = tilted.height + pad
                    val outer = AidokuRotation.bounds(AidokuRect.fromXYWH(0.0, 0.0, tw, th), angle)
                    val shell = AidokuLayoutFit(tilted.size, tilted.lines, outer.width, outer.height, false)
                    val rotBounds = frameFor(shell, box, 0.0, page, anchorX, anchorY)
                    if (clear(rotBounds)) {
                        result = AidokuPlacedText(
                            block.id,
                            AidokuRect.fromXYWH(rotBounds.midX - tw * 0.5, rotBounds.midY - th * 0.5, tw, th),
                            tilted.size, false, tilted.lines, angle = angle,
                        )
                    }
                }
            }
            if (result.angle == null && current.lines.size == 1 && block.detectedBalloon == null) {
                val pad = 2.0 * strokeInset(current.size)
                val tw = current.width + pad
                val th = current.height + pad
                val outer = AidokuRotation.bounds(AidokuRect.fromXYWH(0.0, 0.0, tw, th), angle)
                if (outer.width <= box.width + current.size && outer.height <= box.height + current.size) {
                    val x = min(max(frame.midX - outer.width * 0.5, page.minX), page.maxX - outer.width)
                    val y = min(max(frame.midY - outer.height * 0.5, page.minY), page.maxY - outer.height)
                    val rotBounds = AidokuRect.fromXYWH(x, y, outer.width, outer.height)
                    if (clear(rotBounds)) {
                        result = AidokuPlacedText(
                            block.id,
                            AidokuRect.fromXYWH(rotBounds.midX - tw * 0.5, rotBounds.midY - th * 0.5, tw, th),
                            current.size, false, current.lines, angle = angle,
                        )
                    }
                }
            }
        }
        return result
    }

    internal fun carve(box: AidokuRect, frames: List<AidokuRect>, page: AidokuRect): AidokuRect {
        var result = box
        for (frame in frames) {
            val overlap = result.intersectOrEmpty(frame)
            if (overlap.isEmpty || overlap.width <= 0.5 || overlap.height <= 0.5) continue
            val strips = listOf(
                AidokuRect.fromXYWH(result.minX, result.minY, frame.minX - result.minX, result.height),
                AidokuRect.fromXYWH(frame.maxX, result.minY, result.maxX - frame.maxX, result.height),
                AidokuRect.fromXYWH(result.minX, result.minY, result.width, frame.minY - result.minY),
                AidokuRect.fromXYWH(result.minX, frame.maxY, result.width, result.maxY - frame.maxY),
            ).filter { it.width > 0.0 && it.height > 0.0 }
            val best = strips.maxByOrNull { it.area }
            if (best != null) {
                result = best
                continue
            }
            val w = result.width
            val h = result.height
            val beside = listOf(
                AidokuRect.fromXYWH(frame.maxX, result.minY, w, h),
                AidokuRect.fromXYWH(frame.minX - w, result.minY, w, h),
                AidokuRect.fromXYWH(result.minX, frame.maxY, w, h),
                AidokuRect.fromXYWH(result.minX, frame.minY - h, w, h),
            ).map { clamp(it, page) }.filter { !intersectsAny(it, frames) }
            beside.minByOrNull { hypot(it.midX - box.midX, it.midY - box.midY) }?.let { result = it }
        }
        return result
    }

    internal fun intersectsAny(rect: AidokuRect, others: List<AidokuRect>): Boolean {
        for (other in others) {
            val overlap = rect.intersectOrEmpty(other)
            if (!overlap.isEmpty && overlap.width > 0.5 && overlap.height > 0.5) return true
        }
        return false
    }

    internal fun frameFor(
        fit: AidokuLayoutFit,
        box: AidokuRect,
        stroke: Double,
        page: AidokuRect,
        anchorX: Double = box.midX,
        anchorY: Double = box.midY,
    ): AidokuRect {
        val w = fit.width + 2.0 * stroke
        val h = fit.height + 2.0 * stroke
        fun axis(c: Double, len: Double, lo: Double, hi: Double): Double {
            if (len > hi - lo) return (lo + hi - len) * 0.5
            return min(max(c - len * 0.5, lo), hi - len)
        }
        val margin = min(12.0, max(2.0, ceil(fit.size * 0.12)))
        val inner = page.insetBy(margin, margin)
        val edge = if (inner.width >= w && inner.height >= h) inner else page
        return clamp(AidokuRect.fromXYWH(axis(anchorX, w, box.minX, box.maxX), axis(anchorY, h, box.minY, box.maxY), w, h), edge)
    }

    internal fun spanFit(
        text: AidokuMeasuredText,
        size: Double,
        rows: AidokuRowSpans,
        centreY: Double,
        stroke: Double,
        whole: Boolean,
    ): Pair<AidokuLayoutFit, Double>? {
        val pitch = size * LINE_HEIGHT_EM
        val ink = size * INK_HEIGHT_EM
        val scale = size / REFERENCE_SIZE
        val most = ((rows.bottom - rows.top - 2.0 * stroke - ink) / pitch).toInt() + 1
        if (most < 1 || scale <= 0.0) return null
        val maxCount = min(most, 40)
        for (count in 1..maxCount) {
            val h = (count - 1) * pitch + ink
            val top = min(max(centreY - h * 0.5, rows.top + stroke), rows.bottom - stroke - h)
            val halves = DoubleArray(count) { line ->
                rows.halfWidth(top + line * pitch - stroke, top + line * pitch + ink + stroke) - stroke
            }
            val wrapped = text.wrap { line -> if (line < count) max(0.0, 2.0 * halves[line] * WIDTH_SLACK / scale) else 0.0 }
            if (wrapped.lines.size != count || (whole && wrapped.split)) continue
            var ok = true
            for (i in 0 until count) {
                if (wrapped.widths[i] * scale > 2.0 * halves[i] + 0.01) { ok = false; break }
            }
            if (!ok) continue
            return AidokuLayoutFit(size, wrapped.lines, wrapped.widest * scale, h, false, wrapped.split) to top
        }
        return null
    }

    internal fun compact(
        ctx: AidokuLayoutContext,
        fit: AidokuLayoutFit,
        text: AidokuMeasuredText,
        box: AidokuRect,
        stroke: Double,
        sourceHeight: Double,
        wide: Boolean = false,
    ): AidokuLayoutFit {
        if (fit.vertical || fit.lines.size < 2) return fit
        val whole = text.widestWord * (fit.size / REFERENCE_SIZE) / WIDTH_SLACK
        val room = box.height - 2.0 * stroke
        val least = if (wide) max(whole, fit.width / COMPACT_BREAK_WIDTH) else whole
        val tallest = if (wide) room else min(room, max(sourceHeight, fit.height))
        val wraps = mutableListOf(fit)
        while (wraps.size < 64) {
            val last = wraps.last()
            val w = last.width / WIDTH_SLACK - 0.05
            if (w < least) break
            val next = horizontalFit(ctx, text, fit.size, w)
            if (next.height > tallest + 0.01) break
            wraps.add(next)
        }
        if (wide) {
            return wraps.minWithOrNull(compareBy({ badBreaks(it.lines) }, { it.lines.size })) ?: fit
        }
        val narrowest = wraps.last()
        val lim = narrowest.width * COMPACT_BREAK_WIDTH + 0.01
        return wraps.asReversed().filter { it.width <= lim }.minByOrNull { badBreaks(it.lines) } ?: narrowest
    }

    internal fun badBreaks(lines: List<String>): Int {
        if (lines.size <= 1) return 0
        val single = lines.count { line ->
            val cls = textClusters(line)
            cls.size == 1 && cls[0].all { it.isLetter() }
        }
        var coupled = 0
        for (i in 0 until lines.size - 1) {
            val last = lines[i].split(' ').lastOrNull { it.isNotEmpty() } ?: continue
            val first = lines[i + 1].split(' ').firstOrNull { it.isNotEmpty() } ?: continue
            if (AidokuMeasuredText.couples(last, first)) coupled++
        }
        return single + coupled
    }

    private fun alignedFrames(fit: AidokuLayoutFit, box: AidokuRect, stroke: Double, page: AidokuRect): List<AidokuRect> {
        val c = frameFor(fit, box, stroke, page)
        val w = c.width
        val h = c.height
        return listOf(
            c,
            AidokuRect.fromXYWH(c.minX, box.minY, w, h),
            AidokuRect.fromXYWH(c.minX, box.maxY - h, w, h),
            AidokuRect.fromXYWH(box.minX, c.minY, w, h),
            AidokuRect.fromXYWH(box.maxX - w, c.minY, w, h),
        ).map { clamp(it, page) }
    }

    internal fun clamp(rect: AidokuRect, page: AidokuRect): AidokuRect {
        val w = min(rect.width, page.width)
        val h = min(rect.height, page.height)
        val x = min(max(rect.minX, page.minX), page.maxX - w)
        val y = min(max(rect.minY, page.minY), page.maxY - h)
        return AidokuRect.fromXYWH(x, y, w, h)
    }

    internal fun wordStack(
        ctx: AidokuLayoutContext,
        item: AidokuPlacedText,
        block: AidokuBlock,
        text: AidokuMeasuredText,
        size: Double,
        page: AidokuRect,
        others: List<AidokuRect>,
    ): AidokuPlacedText? {
        val wordCount = text.paragraphs.sumOf { it.size }
        if (wordCount < 2) return null
        val fit = horizontalFit(ctx, text, size, text.widestWord * size / REFERENCE_SIZE / WIDTH_SLACK + 0.5)
        if (fit.lines.size != wordCount) return null
        return centredItem(ctx, item, block, fit, page, others)?.takeIf { shortStack(it, block) }
    }

    internal fun oneLine(
        ctx: AidokuLayoutContext,
        item: AidokuPlacedText,
        block: AidokuBlock,
        text: AidokuMeasuredText,
        size: Double,
        page: AidokuRect,
        others: List<AidokuRect>,
    ): AidokuPlacedText? {
        val fit = horizontalFit(ctx, text, size, Double.MAX_VALUE)
        return if (fit.lines.size == 1) centredItem(ctx, item, block, fit, page, others) else null
    }

    internal fun centredItem(
        ctx: AidokuLayoutContext,
        item: AidokuPlacedText,
        block: AidokuBlock,
        fit: AidokuLayoutFit,
        page: AidokuRect,
        others: List<AidokuRect>,
    ): AidokuPlacedText? {
        val stroke = ctx.strokeWidth(block, fit.size)
        val frame = centredRect(fit.width + 2.0 * stroke, fit.height + 2.0 * stroke, item.frame, page)
        return if (page.containsRect(frame) && !intersectsAny(frame, others)) {
            item.copy(frame = frame, fontPixels = fit.size, lines = fit.lines)
        } else {
            null
        }
    }

    internal fun centredRect(w: Double, h: Double, on: AidokuRect, page: AidokuRect): AidokuRect =
        AidokuRect.fromXYWH(
            min(max(on.midX - w * 0.5, page.minX), page.maxX - w),
            min(max(on.midY - h * 0.5, page.minY), page.maxY - h),
            w,
            h,
        )
}
