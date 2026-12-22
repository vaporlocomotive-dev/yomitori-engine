package li.joye.yakuyomi.engine

import kotlin.math.abs
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min

/** Alignment, row packing, spacing, growth, and reading-order passes for S9 ([AidokuLayout]). */
internal object AidokuLayoutAlign {
    enum class StackEdge { LEFT, CENTRE, RIGHT }

    fun ownBox(block: AidokuBlock, page: AidokuRect): AidokuRect =
        (block.balloon?.insetBy(-1.0, -1.0) ?: block.panel ?: page).intersectOrEmpty(page)

    fun inner(page: AidokuRect, source: AidokuRect, em: Double): AidokuRect {
        val m = AidokuLayout.EDGE_GAP * em
        val left = page.minX + min(m, max(0.0, source.minX - page.minX))
        val right = page.maxX - min(m, max(0.0, page.maxX - source.maxX))
        val top = page.minY + min(m, max(0.0, source.minY - page.minY))
        val bottom = page.maxY - min(m, max(0.0, page.maxY - source.maxY))
        return AidokuRect.fromXYWH(left, top, max(0.0, right - left), max(0.0, bottom - top))
    }

    fun stackEdge(one: AidokuRect, two: AidokuRect, em: Double): StackEdge? {
        if (max(one.minY, two.minY) - min(one.maxY, two.maxY) >= 3.0 * em) return null
        val left = abs(one.minX - two.minX)
        val centre = abs(one.midX - two.midX)
        val right = abs(one.maxX - two.maxX)
        val near = 0.75 * em
        val far = 1.5 * em
        if (left <= near && centre >= far) return StackEdge.LEFT
        if (right <= near && centre >= far) return StackEdge.RIGHT
        if (centre <= near && left >= far) return StackEdge.CENTRE
        return null
    }

    fun splitsWord(lines: List<String>, text: AidokuMeasuredText): Boolean {
        val words = text.paragraphs.sumOf { p ->
            p.sumOf { w -> w.text.split(' ').count { it.isNotEmpty() } }
        }
        val lineWords = lines.sumOf { l -> l.split(' ').count { it.isNotEmpty() } }
        return lineWords > words
    }

    fun alignedPairs(
        ctx: AidokuLayoutContext,
        frames: List<AidokuPlacedText>,
        blocks: List<AidokuBlock>,
        plan: AidokuCohort.Plan,
        page: AidokuRect,
    ): Int {
        val copy = frames.toMutableList()
        alignStarts(ctx, copy, blocks, plan.sources, page, plan.cohorts)
        alignStacks(ctx, copy, blocks, plan.sources, page)
        var count = 0
        for (a in copy.indices) {
            for (b in a + 1 until copy.size) {
                if (blocks[a].vertical != blocks[b].vertical || blocks[a].panel != blocks[b].panel) continue
                val em = min(plan.sources[a], plan.sources[b])
                if (abs(blocks[a].bounds.minY - blocks[b].bounds.minY) <= 0.75 * em &&
                    abs(copy[a].frame.minY - copy[b].frame.minY) < 0.1 * em
                ) {
                    count++
                }
                val edge = stackEdge(blocks[a].bounds, blocks[b].bounds, em)
                if (edge != null) {
                    val one = copy[a].frame
                    val two = copy[b].frame
                    val gap = when (edge) {
                        StackEdge.LEFT -> abs(one.minX - two.minX)
                        StackEdge.RIGHT -> abs(one.maxX - two.maxX)
                        StackEdge.CENTRE -> abs(one.midX - two.midX)
                    }
                    if (gap < 0.1 * em) count++
                }
            }
        }
        return count
    }

    fun grow(
        ctx: AidokuLayoutContext,
        placed: MutableList<AidokuPlacedText>,
        blocks: List<AidokuBlock>,
        texts: List<AidokuMeasuredText>,
        plan: AidokuCohort.Plan,
        page: AidokuRect,
        obstacles: (Int) -> List<AidokuRect>,
        relief: Boolean = false,
        between: Boolean = false,
    ) {
        val inFamily = plan.cohorts.flatten().toHashSet()
        val groups = plan.cohorts + blocks.indices.filter { it !in inFamily }.map { listOf(it) }
        fun clear(list: List<AidokuPlacedText>): Boolean {
            for (a in list.indices) {
                if (AidokuLayout.intersectsAny(list[a].bounds, ctx.fixedObstacles)) return false
                for (b in a + 1 until list.size) {
                    if (list[a].bounds.intersects(list[b].bounds)) return false
                }
            }
            return true
        }
        if (!clear(placed)) return

        for (group in groups) {
            val baseAligned = alignedPairs(ctx, placed, blocks, plan, page)
            val size = group.minOfOrNull { placed[it].fontPixels } ?: 0.0
            val cap = group.minOfOrNull { plan.caps[it] } ?: 0.0
            val candidates = AidokuCohort.STEPS.map { floor(cap * it * 4.0) / 4.0 }.filter { it > size + 0.01 }
            fun attempt(candidate: Double, whole: Boolean = false): MutableList<AidokuPlacedText>? {
                val trial = placed.toMutableList()
                for (index in group) {
                    var res = AidokuLayout.placeBlock(
                        ctx, blocks[index], texts[index], page,
                        obstacles = obstacles(index),
                        placedFrames = ctx.fixedObstacles,
                        source = plan.sources[index],
                        cap = plan.caps[index],
                        limit = candidate,
                    )
                    if (res.fontPixels < candidate - 0.01 && blocks[index].detectedBalloon != null && blocks[index].rows != null) {
                        val again = AidokuLayout.placeBlock(
                            ctx, blocks[index], texts[index], page,
                            obstacles = obstacles(index),
                            placedFrames = ctx.fixedObstacles,
                            source = plan.sources[index],
                            cap = plan.caps[index],
                            limit = candidate,
                            flatSpans = true,
                        )
                        if (again.fontPixels > res.fontPixels + 0.01) res = again
                    }
                    if (relief && group.size > 1 && res.fontPixels < candidate - 0.01 &&
                        candidate <= 1.1 * plan.sources[index] && splitsWord(placed[index].lines, texts[index])
                    ) {
                        val split = AidokuLayout.placeBlock(
                            ctx, blocks[index], texts[index], page,
                            obstacles = obstacles(index),
                            placedFrames = ctx.fixedObstacles,
                            source = plan.sources[index],
                            cap = plan.caps[index],
                            limit = candidate,
                            splitWords = true,
                        )
                        if (split.fontPixels > res.fontPixels + 0.01) {
                            res = split
                            ctx.reliefDiverged = true
                        }
                    }
                    if (res.fontPixels < candidate - 0.01 || res.angle != null ||
                        (whole && AidokuLayout.loneLetter(res) && !AidokuLayout.loneLetter(placed[index]))
                    ) {
                        return null
                    }
                    trial[index] = res
                }
                separate(ctx, trial, group, blocks, plan.sources, page, sideways = true)
                separate(ctx, trial, group, blocks, plan.sources, page, sideways = false)
                for (pass in 0 until 2) {
                    if (group.size <= 1 || candidate < size * 1.05 || clear(trial)) break
                    for (index in group) {
                        val others = ctx.withFixed(trial.indices.filter { it != index }.map { trial[it].bounds })
                        if (!AidokuLayout.intersectsAny(trial[index].bounds, others)) continue
                        val res = AidokuLayout.placeBlock(
                            ctx, blocks[index], texts[index], page,
                            obstacles = obstacles(index),
                            placedFrames = others,
                            source = plan.sources[index],
                            cap = plan.caps[index],
                            limit = candidate,
                        )
                        if (res.fontPixels >= candidate - 0.01 && res.angle == null && !AidokuLayout.intersectsAny(res.bounds, others)) {
                            trial[index] = res
                        }
                    }
                }
                return if (clear(trial) && alignedPairs(ctx, trial, blocks, plan, page) >= baseAligned) trial else null
            }

            if (!between) {
                for (candidate in candidates) {
                    val trial = attempt(candidate)
                    if (trial != null) {
                        for (i in placed.indices) placed[i] = trial[i]
                        break
                    }
                }
                continue
            }
            if (group.size <= 1 || candidates.size != AidokuCohort.STEPS.size) continue
            var high = candidates.last()
            var low = size
            while (high - low > 0.25) {
                val middle = floor((low + high) * 0.5 * 4.0) / 4.0
                if (middle <= low + 0.01) break
                val trial = attempt(middle, whole = true)
                if (trial != null) {
                    val check = trial.toMutableList()
                    val rw = alignStarts(ctx, check, blocks, plan.sources, page, plan.cohorts, texts).rewrapped
                    val before = check.toList()
                    AidokuLayoutBalloons.widen(ctx, check, blocks, texts, page, plan.sources, late = false, rewrapped = rw)
                    AidokuLayoutBalloons.loosen(ctx, check, blocks, texts, before, plan.cohorts, page)
                    AidokuLayoutBalloons.confine(ctx, check, blocks, texts, page)
                    if (group.all { check[it].fontPixels >= middle - 0.01 }) {
                        for (i in placed.indices) placed[i] = trial[i]
                        low = middle
                    } else {
                        high = middle
                    }
                } else {
                    high = middle
                }
            }
        }
    }

    fun spaceApart(
        ctx: AidokuLayoutContext,
        placed: MutableList<AidokuPlacedText>,
        blocks: List<AidokuBlock>,
        page: AidokuRect,
    ) {
        val upright = placed.indices.filter { placed[it].angle == null }
        val stack = IntArray(placed.size) { it }
        fun root(x: Int): Int {
            var r = x
            while (stack[r] != r) r = stack[r]
            return r
        }
        for (a in upright) {
            for (b in upright) {
                if (b <= a) continue
                val one = placed[a].frame
                val two = placed[b].frame
                if ((one.maxY <= two.minY + 0.5 || two.maxY <= one.minY + 0.5) &&
                    min(one.maxX, two.maxX) > max(one.minX, two.minX) &&
                    (abs(one.minX - two.minX) < 2.0 || abs(one.maxX - two.maxX) < 2.0 || abs(one.midX - two.midX) < 2.0)
                ) {
                    stack[root(a)] = root(b)
                }
            }
        }
        val members = upright.groupBy { root(it) }
        fun overlapY(a: AidokuRect, b: AidokuRect) = min(a.maxY, b.maxY) - max(a.minY, b.minY) > 0.5
        fun free(group: List<Int>, side: Double, partner: List<Int>): Double {
            var most = Double.POSITIVE_INFINITY
            for (index in group) {
                val frame = placed[index].frame
                val box = ownBox(blocks[index], page)
                most = min(most, max(0.0, if (side < 0.0) frame.minX - box.minX else box.maxX - frame.maxX))
                val obs = ArrayList<AidokuRect>()
                for (o in placed.indices) if (o !in group && o !in partner) obs.add(placed[o].bounds)
                obs.addAll(ctx.fixedObstacles)
                for (o in blocks.indices) {
                    val b = blocks[o].detectedBalloon
                    if (o != index && b != null && b != blocks[index].detectedBalloon) obs.add(b)
                }
                if (blocks[index].detectedBalloon == null) {
                    for (o in blocks.indices) if (o != index) blocks[o].balloon?.let(obs::add)
                }
                for (o in obs) {
                    if (!overlapY(frame, o)) continue
                    if (side < 0.0 && o.maxX <= frame.minX + 0.5) most = min(most, frame.minX - o.maxX)
                    if (side > 0.0 && o.minX >= frame.maxX - 0.5) most = min(most, o.minX - frame.maxX)
                }
            }
            return max(0.0, most)
        }
        for (pass in 0 until 4) {
            var moved = false
            for (a in upright) {
                for (b in upright) {
                    if (root(b) == root(a)) continue
                    val one = placed[a].frame
                    val two = placed[b].frame
                    if (one.midX > two.midX || !overlapY(one, two) || one.insetBy(0.5, 0.0).intersects(two)) continue
                    val gap = AidokuLayout.SIDE_GAP * min(placed[a].fontPixels, placed[b].fontPixels)
                    val need = gap - (two.minX - one.maxX)
                    if (need <= 0.5) continue
                    val first = members[root(a)] ?: listOf(a)
                    val second = members[root(b)] ?: listOf(b)
                    val leftRoom = free(first, -1.0, second)
                    val rightRoom = free(second, 1.0, first)
                    var left = min(need * 0.5, leftRoom)
                    val right = min(need - left, rightRoom)
                    left = min(need - right, leftRoom)
                    if (left + right <= 0.5) continue
                    for (i in first) placed[i] = placed[i].copy(frame = placed[i].frame.offsetBy(-left, 0.0))
                    for (i in second) placed[i] = placed[i].copy(frame = placed[i].frame.offsetBy(right, 0.0))
                    moved = true
                }
            }
            if (!moved) break
        }
    }

    fun centreRows(
        ctx: AidokuLayoutContext,
        placed: MutableList<AidokuPlacedText>,
        blocks: List<AidokuBlock>,
        page: AidokuRect,
    ) {
        val free = placed.indices.filter {
            placed[it].angle == null && blocks[it].detectedBalloon == null && !placed[it].vertical
        }
        val seen = HashSet<Int>()
        for (index in free) {
            if (index in seen) continue
            val row = free.filter { abs(placed[it].frame.minY - placed[index].frame.minY) < 0.5 }
            seen.addAll(row)
            if (row.size < 3) continue
            val em = row.minOfOrNull { placed[it].fontPixels } ?: 0.0
            val frames = row.map { placed[it].frame }
            val sources = row.map { blocks[it].bounds }
            val frameMid = (frames.minOf { it.minX } + frames.maxOf { it.maxX }) * 0.5
            val sourceMid = (sources.minOf { it.minX } + sources.maxOf { it.maxX }) * 0.5
            val dx = sourceMid - frameMid
            if (abs(dx) < 0.5 * em || frames.none { it.minX < page.minX + 0.5 * em || it.maxX > page.maxX - 0.5 * em }) continue
            val moved = frames.map { it.offsetBy(dx, 0.0) }
            val margin = page.insetBy(0.5 * em, 0.0)
            val others = ctx.withFixed(placed.indices.filter { it !in row }.map { placed[it].bounds })
            if (!moved.all { margin.containsRect(it) && !AidokuLayout.intersectsAny(it, others) }) continue
            val foreign = blocks.mapNotNull { it.detectedBalloon }
            fun into(r: AidokuRect): Double = foreign.sumOf { r.overlapArea(it) }
            if (!frames.indices.all { into(moved[it]) <= into(frames[it]) + 0.5 }) continue
            for (k in row.indices) placed[row[k]] = placed[row[k]].copy(frame = moved[k])
        }
    }

    fun keepOffEdge(
        ctx: AidokuLayoutContext,
        placed: MutableList<AidokuPlacedText>,
        blocks: List<AidokuBlock>,
        page: AidokuRect,
    ) {
        for (index in placed.indices) {
            if (placed[index].angle != null || blocks[index].detectedBalloon != null) continue
            val frame = placed[index].frame
            val em = placed[index].fontPixels
            val room = inner(page, blocks[index].bounds, em)
            fun shift(lo: Double, hi: Double, from: Double, to: Double): Double {
                if (to - from > hi - lo) return 0.0
                return when {
                    from < lo -> lo - from
                    to > hi -> hi - to
                    else -> 0.0
                }
            }
            val dx = shift(room.minX, room.maxX, frame.minX, frame.maxX)
            val dy = shift(room.minY, room.maxY, frame.minY, frame.maxY)
            if (dx == 0.0 && dy == 0.0) continue
            val others = ctx.withFixed(placed.indices.filter { it != index }.map { placed[it].bounds.insetBy(-em * 0.5, -em * 0.25) })
            val foreign = blocks.indices.filter { it != index }
                .mapNotNull { blocks[it].detectedBalloon }
                .filter { it != blocks[index].detectedBalloon }
            fun cost(r: AidokuRect): Triple<Double, Double, Double> = Triple(
                others.sumOf { r.overlapArea(it) },
                foreign.sumOf { r.overlapArea(it) },
                blocks[index].detectedBalloon?.let { r.area - r.overlapArea(it) } ?: 0.0,
            )
            val now = cost(frame)
            for (share in doubleArrayOf(1.0, 0.75, 0.5, 0.25)) {
                val moved = frame.offsetBy(dx * share, dy * share)
                val after = cost(moved)
                if (after.first <= now.first + 0.5 && after.second <= now.second + 0.5 && after.third <= now.third + 0.5) {
                    placed[index] = placed[index].copy(frame = moved)
                    break
                }
            }
        }
    }

    fun relevel(
        ctx: AidokuLayoutContext,
        placed: MutableList<AidokuPlacedText>,
        blocks: List<AidokuBlock>,
        texts: List<AidokuMeasuredText>,
        page: AidokuRect,
        lines: List<List<Int>>,
        tops: List<Double>,
    ) {
        for (li in lines.indices) {
            val line = lines[li]
            val top = tops[li]
            if (line.size < 2 || !line.all { placed[it].angle == null && !placed[it].vertical && blocks[it].balloon != null }) continue
            val distinctBalloons = line.map { blocks[it].balloon!!.let { b -> b.minX to b.minY } }.toSet()
            if (distinctBalloons.size != line.size) continue
            val now = line.map { placed[it].frame.minY }
            val em = line.minOfOrNull { placed[it].fontPixels } ?: 0.0
            val srcTops = line.map { blocks[it].bounds.minY }
            if (srcTops.max() - srcTops.min() > AidokuLayout.RELEVEL_SOURCE * em ||
                now.max() - now.min() < AidokuLayout.RELEVEL_SPREAD * em
            ) {
                continue
            }
            val row = line.sortedBy { placed[it].frame.minX }
            val sideBySide = (0 until row.size - 1).all {
                placed[row[it + 1]].frame.minX - placed[row[it]].frame.maxX < 1.5 * em
            }
            if (!sideBySide) continue
            val trial = placed.toMutableList()
            var done = true
            for (index in line) {
                val cur = placed[index]
                val size = cur.fontPixels
                val balloon = blocks[index].balloon!!.insetBy(-1.0, -1.0)
                val stroke = ctx.strokeWidth(blocks[index], size)
                val others = ctx.withFixed(trial.indices.filter { it != index }.map { trial[it].bounds })
                var width = balloon.width - 2.0 * stroke
                var found: AidokuPlacedText? = null
                while (width >= 2.0 * size) {
                    val fit = AidokuLayout.horizontalFit(ctx, texts[index], size, width)
                    width -= 0.5 * size
                    if (fit.lines.any { l -> textClusters(l.filter { !it.isWhitespace() }).size < 2 }) continue
                    val w = fit.width + 2.0 * stroke
                    val h = fit.height + 2.0 * stroke
                    val x = min(max(cur.frame.midX - w * 0.5, balloon.minX), balloon.maxX - w)
                    val frame = AidokuRect.fromXYWH(x, top, w, h)
                    if (balloon.containsRect(frame) && page.containsRect(frame.insetByOrNull(0.5, 0.5)) &&
                        !AidokuLayout.intersectsAny(frame, others)
                    ) {
                        found = AidokuPlacedText(cur.blockID, frame, size, false, fit.lines, null, cur.leading)
                        break
                    }
                }
                if (found == null) { done = false; break }
                trial[index] = found
            }
            if (done) {
                for (i in placed.indices) placed[i] = trial[i]
            }
        }
    }

    fun rejoinTops(
        ctx: AidokuLayoutContext,
        placed: MutableList<AidokuPlacedText>,
        blocks: List<AidokuBlock>,
        sources: DoubleArray,
        page: AidokuRect,
        lines: List<List<Int>>,
    ) {
        val joined = lines.flatten().toHashSet()
        for (line in lines) {
            val members = line.filter { placed[it].angle == null && !placed[it].vertical }
            if (members.size < 2) continue
            val frameTops = members.map { placed[it].frame.minY }
            if (frameTops.max() - frameTops.min() >= 0.5) continue
            val top = frameTops[0]
            val srcTop = AidokuCohort.median(members.map { blocks[it].bounds.minY })
            for (index in placed.indices) {
                if (index in joined || placed[index].angle != null || placed[index].vertical ||
                    blocks[index].vertical != blocks[members[0]].vertical ||
                    blocks[index].panel != blocks[members[0]].panel
                ) {
                    continue
                }
                val src = blocks[index].bounds
                val em = sources[index]
                if (abs(src.minY - srcTop) > 0.75 * em ||
                    members.none { max(blocks[it].bounds.minX, src.minX) - min(blocks[it].bounds.maxX, src.maxX) < 5.0 * em } ||
                    abs(placed[index].frame.minY - top) < 0.5
                ) {
                    continue
                }
                val cur = placed[index]
                val frame = AidokuRect.fromXYWH(cur.frame.minX, top, cur.frame.width, cur.frame.height)
                val room = ownBox(blocks[index], page)
                val others = ctx.withFixed(placed.indices.filter { it != index }.map { placed[it].bounds })
                if (frame.minY >= room.minY && frame.maxY <= room.maxY &&
                    page.containsRect(frame.insetByOrNull(0.5, 0.5)) && !AidokuLayout.intersectsAny(frame, others)
                ) {
                    placed[index] = cur.copy(frame = frame)
                }
            }
        }
    }

    data class AlignResult(val split: List<List<Int>>, val tops: List<List<Int>>, val rewrapped: Set<Int>)

    fun alignStarts(
        ctx: AidokuLayoutContext,
        placed: MutableList<AidokuPlacedText>,
        blocks: List<AidokuBlock>,
        sources: DoubleArray,
        page: AidokuRect,
        cohorts: List<List<Int>> = emptyList(),
        texts: List<AidokuMeasuredText> = emptyList(),
    ): AlignResult {
        val leveled = ArrayList<List<Int>>()
        val shared = ArrayList<List<Int>>()
        val loose = HashSet<Int>()
        val rewrapped = HashSet<Int>()
        val parent = IntArray(blocks.size) { it }
        val family = HashMap<Int, Int>()
        for ((num, c) in cohorts.withIndex()) for (idx in c) family[idx] = num
        fun root(x: Int): Int {
            var r = x
            while (parent[r] != r) r = parent[r]
            return r
        }
        for (a in blocks.indices) {
            for (b in a + 1 until blocks.size) {
                if (blocks[a].vertical != blocks[b].vertical || blocks[a].panel != blocks[b].panel) continue
                val one = blocks[a].bounds
                val two = blocks[b].bounds
                val em = min(sources[a], sources[b])
                val sameFamily = family[a] != null && family[a] == family[b]
                val free = blocks[a].detectedBalloon == null && blocks[b].detectedBalloon == null && sameFamily &&
                    max(one.minX, two.minX) - min(one.maxX, two.maxX) < 5.0 * em &&
                    abs(placed[a].frame.minY - placed[b].frame.minY) >= 3.0 * placed[a].fontPixels
                if (abs(one.minY - two.minY) <= (if (free) 1.6 else 0.75) * em &&
                    (sameFamily || max(one.minX, two.minX) - min(one.maxX, two.maxX) < 5.0 * em)
                ) {
                    if (!free && (blocks[a].detectedBalloon == null) != (blocks[b].detectedBalloon == null)) {
                        val (innerIdx, otherIdx) = if (blocks[a].detectedBalloon != null) a to b else b to a
                        if (blocks.indices.any { o ->
                                o != otherIdx && o != innerIdx && root(o) == root(otherIdx) &&
                                    blocks[o].detectedBalloon != null &&
                                    abs(blocks[o].bounds.minY - blocks[innerIdx].bounds.minY) > 0.75 * min(sources[o], sources[innerIdx])
                            }
                        ) {
                            loose.add(innerIdx)
                        }
                    }
                    parent[root(b)] = root(a)
                }
            }
        }
        val clusters = blocks.indices.groupBy { root(it) }.values.sortedBy { it[0] }
        for (cluster in clusters) {
            val group = cluster.filter { placed[it].angle == null }
            if (group.size < 2) continue
            val lefts = group.map { blocks[it].bounds.minX }
            val tops = group.map { blocks[it].bounds.minY }
            val isTop = lefts.max() - lefts.min() >= tops.max() - tops.min()
            fun start(r: AidokuRect) = if (isTop) r.minY else r.minX
            fun len(r: AidokuRect) = if (isTop) r.height else r.width
            val sourceStart = group.all { blocks[it].role == AidokuRole.NARRATION && blocks[it].balloon == null }
            fun runs(members: List<Int>): List<List<Int>> {
                val order = members.sortedBy { if (isTop) blocks[it].bounds.minX else blocks[it].bounds.minY }
                val res = ArrayList<MutableList<Int>>()
                var end = Double.NEGATIVE_INFINITY
                for (idx in order) {
                    val src = blocks[idx].bounds
                    val near = (if (isTop) src.minX else src.minY) - end < 5.0 * sources[idx]
                    if (near && res.isNotEmpty()) res.last().add(idx) else res.add(mutableListOf(idx))
                    end = max(if (near) end else Double.NEGATIVE_INFINITY, if (isTop) src.maxX else src.maxY)
                }
                return res
            }
            val queue = ArrayDeque<Pair<List<Int>, Boolean>>()
            queue.addLast(group to false)
            lines@ while (queue.isNotEmpty()) {
                val (next, split) = queue.removeLast()
                val members = next.toMutableList()
                while (members.size >= 2) {
                    val anchor = AidokuCohort.median(
                        members.map { idx ->
                            val src = blocks[idx].bounds
                            start(src) + if (sourceStart) 0.0 else (len(src) - len(placed[idx].frame)) * 0.5
                        },
                    )
                    var low = start(page)
                    var high = start(page) + len(page)
                    val ranges = HashMap<Int, Pair<Double, Double>>()
                    for (idx in members) {
                        val box = ownBox(blocks[idx], page)
                        val lowest = start(box)
                        val highest = start(box) + len(box) - len(placed[idx].frame)
                        ranges[idx] = lowest to max(lowest, highest)
                        low = max(low, lowest)
                        high = min(high, highest)
                    }
                    if (low > high) {
                        val parts = runs(members)
                        if (parts.size > 1) {
                            for (p in parts) queue.addLast(p to true)
                            continue@lines
                        }
                        fun miss(idx: Int): Double {
                            val r = ranges[idx] ?: return 0.0
                            return maxOf(r.first - anchor, anchor - r.second, 0.0) + if (r.second < r.first) 1e6 else 0.0
                        }
                        val worst = members.maxByOrNull { miss(it) } ?: break
                        val worstBalloon = blocks[worst].balloon
                        if (isTop && texts.isNotEmpty() && !placed[worst].vertical && placed[worst].angle == null && worstBalloon != null) {
                            val restRanges = members.filter { it != worst }.mapNotNull { ranges[it] }
                            val restLow = restRanges.maxOfOrNull { it.first } ?: low
                            val restHigh = restRanges.minOfOrNull { it.second } ?: high
                            val cur = placed[worst]
                            val size = cur.fontPixels
                            val stroke = ctx.strokeWidth(blocks[worst], size)
                            val box = worstBalloon.insetBy(-1.0, -1.0).intersectOrEmpty(page)
                            val linePos = min(restHigh, max(restLow, anchor))
                            val others = ctx.withFixed(placed.indices.filter { it != worst }.map { placed[it].bounds })
                            var left = box.minX
                            var right = box.maxX
                            for (o in others) {
                                if (o.maxY > linePos && o.minY < box.maxY) {
                                    if (o.midX < cur.frame.midX) left = max(left, o.maxX + 1.0) else right = min(right, o.minX - 1.0)
                                }
                            }
                            var wrapped: Pair<AidokuRect, List<String>>? = null
                            val splitBefore = AidokuLayout.horizontalFit(ctx, texts[worst], size, cur.frame.width - 2.0 * stroke).split
                            if (restLow <= restHigh && linePos >= box.minY && right - left > cur.frame.width) {
                                var width = cur.frame.width
                                while (wrapped == null && width <= right - left) {
                                    val fit = AidokuLayout.horizontalFit(ctx, texts[worst], size, width - 2.0 * stroke)
                                    val w = fit.width + 2.0 * stroke
                                    val h = fit.height + 2.0 * stroke
                                    if ((!fit.split || splitBefore) && fit.lines.size < cur.lines.size && w <= right - left && linePos + h <= box.maxY + 0.25 * size) {
                                        val x = min(max(cur.frame.midX - w * 0.5, left), right - w)
                                        val frame = AidokuRect.fromXYWH(x, linePos, w, h)
                                        if (page.containsRect(frame.insetByOrNull(0.5, 0.5)) && !AidokuLayout.intersectsAny(frame, others)) {
                                            wrapped = frame to fit.lines
                                        }
                                    }
                                    width += 0.25 * size
                                }
                            }
                            if (wrapped != null) {
                                placed[worst] = cur.copy(frame = wrapped.first, lines = wrapped.second)
                                rewrapped.add(worst)
                                continue
                            }
                        }
                        members.remove(worst)
                        continue
                    }
                    fun far(idx: Int): Boolean {
                        val f = placed[idx].frame
                        return members.all { o ->
                            val n = placed[o].frame
                            o == idx || (if (isTop) max(f.minX, n.minX) - min(f.maxX, n.maxX) else max(f.minY, n.minY) - min(f.maxY, n.maxY)) >=
                                5.0 * min(placed[idx].fontPixels, placed[o].fontPixels)
                        }
                    }
                    val linePos = min(high, max(low, anchor))
                    val strays = members.filter { idx ->
                        if (blocks[idx].role != AidokuRole.NARRATION || !far(idx)) return@filter false
                        val src = blocks[idx].bounds
                        val slack = 0.25 * sources[idx]
                        linePos < start(src) - slack || linePos + len(placed[idx].frame) > start(src) + len(src) + slack
                    }
                    val stray = strays.maxByOrNull { abs(start(blocks[it].bounds) - linePos) }
                    if (stray != null) {
                        members.remove(stray)
                        continue
                    }
                    var trial = placed.toMutableList()
                    for (idx in members) {
                        val f = trial[idx].frame
                        trial[idx] = trial[idx].copy(frame = if (isTop) AidokuRect.fromXYWH(f.minX, linePos, f.width, f.height) else AidokuRect.fromXYWH(linePos, f.minY, f.width, f.height))
                    }
                    if (isTop) packRow(ctx, trial, members, blocks, sources, page)
                    separate(ctx, trial, members, blocks, sources, page, sideways = isTop)
                    var colliding = members.filter { idx ->
                        AidokuLayout.intersectsAny(trial[idx].bounds, ctx.withFixed(trial.indices.filter { it != idx }.map { trial[it].bounds }))
                    }
                    if (isTop && texts.isNotEmpty() && colliding.isNotEmpty()) {
                        val rw = trial.toMutableList()
                        for (idx in colliding + colliding) {
                            if (rw[idx].vertical) continue
                            val others = ctx.withFixed(rw.indices.filter { it != idx }.map { rw[it].bounds })
                            if (!AidokuLayout.intersectsAny(rw[idx].bounds, others)) continue
                            val cur = rw[idx]
                            val size = cur.fontPixels
                            val stroke = ctx.strokeWidth(blocks[idx], size)
                            val room = ownBox(blocks[idx], page)
                            val base = cur.frame.width - 2.0 * stroke
                            for (share in doubleArrayOf(0.9, 0.8, 0.7, 0.6, 0.5, 1.15, 1.3, 1.5)) {
                                val width = base * share
                                if (width < 2.0 * size) continue
                                val fit = AidokuLayout.horizontalFit(ctx, texts[idx], size, width)
                                if (fit.lines.size != 1 && fit.lines.any { l -> textClusters(l.filter { !it.isWhitespace() }).size < 2 }) continue
                                val w = fit.width + 2.0 * stroke
                                val h = fit.height + 2.0 * stroke
                                var found: AidokuRect? = null
                                for (step in 0..16) {
                                    val sign = if (step % 2 == 0) 1.0 else -1.0
                                    val dx = ((step + 1) / 2) * 0.25 * size * sign
                                    val x = min(max(cur.frame.midX - w * 0.5 + dx, room.minX), room.maxX - w)
                                    val cand = AidokuRect.fromXYWH(x, cur.frame.minY, w, h)
                                    if (room.containsRect(cand) && page.containsRect(cand.insetByOrNull(0.5, 0.5)) &&
                                        !AidokuLayout.intersectsAny(cand, others)
                                    ) {
                                        found = cand
                                        break
                                    }
                                }
                                if (found != null) {
                                    rw[idx] = cur.copy(frame = found, lines = fit.lines)
                                    break
                                }
                            }
                        }
                        val still = members.filter { idx ->
                            AidokuLayout.intersectsAny(rw[idx].bounds, ctx.withFixed(rw.indices.filter { it != idx }.map { rw[it].bounds }))
                        }
                        if (still.isEmpty()) {
                            trial = rw
                            colliding = emptyList()
                        }
                    }
                    val farColl = colliding.maxByOrNull { abs(start(placed[it].frame) - anchor) }
                    if (farColl != null) {
                        members.remove(farColl)
                    } else {
                        for (i in placed.indices) placed[i] = trial[i]
                        if (isTop) {
                            shared.add(members.toList())
                            if (split) leveled.add(members.toList())
                        }
                        break
                    }
                }
            }
        }
        fun held(list: List<List<Int>>) = list.map { l -> l.filter { it !in loose } }.filter { it.size >= 2 }
        return AlignResult(held(leveled), held(shared), rewrapped)
    }

    fun packRow(
        ctx: AidokuLayoutContext,
        placed: MutableList<AidokuPlacedText>,
        members: List<Int>,
        blocks: List<AidokuBlock>,
        sources: DoubleArray,
        page: AidokuRect,
    ) {
        if (members.isEmpty()) return
        val band = members.map { placed[it].frame }.reduce { a, b -> a.union(b) }
        val row = placed.indices.filter { idx ->
            placed[idx].angle == null && (idx in members ||
                (placed[idx].frame.minY < band.maxY && placed[idx].frame.maxY > band.minY && blocks[idx].panel == blocks[members[0]].panel))
        }.sortedBy { placed[it].frame.midX }
        if (row.size < 2 || (1 until row.size).none { placed[row[it - 1]].frame.maxX > placed[row[it]].frame.minX }) return
        val rest = ctx.withFixed(placed.indices.filter { it !in row }.map { placed[it].bounds })
        val em = row.minOfOrNull { sources[it] } ?: 0.0
        for (gap in doubleArrayOf(ctx.tuning.layoutFrameGap * em, 0.0)) {
            val widths = row.map { placed[it].frame.width }
            val low = DoubleArray(row.size) { ownBox(blocks[row[it]], page).minX }
            val high = DoubleArray(row.size) { ownBox(blocks[row[it]], page).maxX - widths[it] }
            for (i in 1 until row.size) low[i] = max(low[i], low[i - 1] + widths[i - 1] + gap)
            for (i in row.size - 2 downTo 0) high[i] = min(high[i], high[i + 1] - widths[i] - gap)
            if (row.indices.any { low[it] > high[it] + 0.01 }) continue
            val xs = DoubleArray(row.size)
            for (i in row.indices) {
                var x = min(max(placed[row[i]].frame.minX, low[i]), high[i])
                if (i > 0) x = max(x, xs[i - 1] + widths[i - 1] + gap)
                xs[i] = x
            }
            val trial = placed.toMutableList()
            for (i in row.indices) {
                val cur = trial[row[i]]
                trial[row[i]] = cur.copy(frame = AidokuRect.fromXYWH(xs[i], cur.frame.minY, cur.frame.width, cur.frame.height))
            }
            if (row.all { !AidokuLayout.intersectsAny(trial[it].bounds, rest) }) {
                for (i in placed.indices) placed[i] = trial[i]
                return
            }
        }
    }

    fun separate(
        ctx: AidokuLayoutContext,
        placed: MutableList<AidokuPlacedText>,
        members: List<Int>,
        blocks: List<AidokuBlock>,
        sources: DoubleArray,
        page: AidokuRect,
        sideways: Boolean,
    ) {
        fun intrusion(rect: AidokuRect, index: Int): Double {
            var total = 0.0
            for (other in blocks.indices) {
                val b = blocks[other].balloon
                if (other != index && b != null && b != blocks[index].balloon) {
                    total += rect.overlapArea(b)
                }
            }
            return total
        }
        fun part(a: Int, b: Int, gap: Double): Boolean {
            val (first, second) = if (precedes(a, b, blocks, sideways)) a to b else b to a
            val one = placed[first].frame
            val two = placed[second].frame
            val need = (if (sideways) one.maxX - two.minX else one.maxY - two.minY) + gap
            if (need <= 0.0) return true
            val back = max(0.0, if (sideways) one.minX - ownBox(blocks[first], page).minX else one.minY - ownBox(blocks[first], page).minY)
            val ahead = max(0.0, if (sideways) ownBox(blocks[second], page).maxX - two.maxX else ownBox(blocks[second], page).maxY - two.maxY)
            if (back + ahead < need - 0.01) return false
            var left = min(need * 0.5, back)
            var right = need - left
            if (right > ahead) {
                right = ahead
                left = min(need - right, back)
            }
            val movedOne = if (sideways) one.offsetBy(-left, 0.0) else one.offsetBy(0.0, -left)
            val movedTwo = if (sideways) two.offsetBy(right, 0.0) else two.offsetBy(0.0, right)
            val rest = ctx.withFixed(placed.indices.filter { it != first && it != second }.map { placed[it].bounds })
            if (AidokuLayout.intersectsAny(movedOne, rest) || AidokuLayout.intersectsAny(movedTwo, rest) ||
                intrusion(movedOne, first) > intrusion(one, first) + 0.5 ||
                intrusion(movedTwo, second) > intrusion(two, second) + 0.5
            ) {
                return false
            }
            placed[first] = placed[first].copy(frame = movedOne)
            placed[second] = placed[second].copy(frame = movedTwo)
            return true
        }
        for (pass in 0 until 4) {
            var moved = false
            for (a in members) {
                if (placed[a].angle != null) continue
                for (b in placed.indices) {
                    if (b == a || placed[b].angle != null || !placed[a].bounds.intersects(placed[b].bounds)) continue
                    val gap = ctx.tuning.layoutFrameGap * min(sources[a], sources[b])
                    if (part(a, b, gap) || part(a, b, 0.0)) moved = true
                }
            }
            if (!moved) break
        }
    }

    fun precedes(a: Int, b: Int, blocks: List<AidokuBlock>, sideways: Boolean): Boolean {
        val one = blocks[a].bounds
        val two = blocks[b].bounds
        val lo = if (sideways) max(one.minX, two.minX) else max(one.minY, two.minY)
        val hi = if (sideways) min(one.maxX, two.maxX) else min(one.maxY, two.maxY)
        val shorter = if (sideways) min(one.width, two.width) else min(one.height, two.height)
        if (hi - lo < 0.5 * shorter) return if (sideways) one.midX <= two.midX else one.midY <= two.midY
        val earlier = blocks[a].readingOrder < blocks[b].readingOrder ||
            (blocks[a].readingOrder == blocks[b].readingOrder && blocks[a].id < blocks[b].id)
        return if (sideways && blocks[a].vertical && blocks[b].vertical) !earlier else earlier
    }

    fun keepReadingOrder(
        ctx: AidokuLayoutContext,
        placed: MutableList<AidokuPlacedText>,
        blocks: List<AidokuBlock>,
        page: AidokuRect,
    ) {
        fun move(index: Int, to: AidokuRect) {
            val now = placed[index].bounds
            placed[index] = placed[index].copy(frame = placed[index].frame.offsetBy(to.minX - now.minX, to.minY - now.minY))
        }
        for (a in placed.indices) {
            for (b in a + 1 until placed.size) {
                val one = placed[a].bounds
                val two = placed[b].bounds
                val rowOverlap = min(one.maxY, two.maxY) - max(one.minY, two.minY)
                val colOverlap = min(one.maxX, two.maxX) - max(one.minX, two.minX)
                val sideways = when {
                    rowOverlap > 0.3 * min(one.height, two.height) && colOverlap <= 0.0 -> true
                    colOverlap > 0.3 * min(one.width, two.width) && rowOverlap <= 0.0 -> false
                    else -> continue
                }
                val aFirst = if (sideways) one.minX < two.minX else one.minY < two.minY
                if (aFirst == precedes(a, b, blocks, sideways)) continue
                val (lead, trail) = if (aFirst) b to a else a to b
                val early = if (aFirst) one else two
                val late = if (aFirst) two else one
                val gap = if (sideways) late.minX - early.maxX else late.minY - early.maxY
                var leadArea = if (sideways) {
                    AidokuRect.fromXYWH(early.minX, placed[lead].bounds.minY, placed[lead].bounds.width, placed[lead].bounds.height)
                } else {
                    AidokuRect.fromXYWH(placed[lead].bounds.minX, early.minY, placed[lead].bounds.width, placed[lead].bounds.height)
                }
                var trailArea = if (sideways) {
                    AidokuRect.fromXYWH(early.minX + leadArea.width + gap, placed[trail].bounds.minY, placed[trail].bounds.width, placed[trail].bounds.height)
                } else {
                    AidokuRect.fromXYWH(placed[trail].bounds.minX, early.minY + leadArea.height + gap, placed[trail].bounds.width, placed[trail].bounds.height)
                }
                val rest = ctx.withFixed(placed.indices.filter { it != a && it != b }.map { placed[it].bounds })
                fun fitsPair(first: AidokuRect, second: AidokuRect): Boolean =
                    ownBox(blocks[lead], page).containsRect(first.insetByOrNull(0.5, 0.5)) &&
                        ownBox(blocks[trail], page).containsRect(second.insetByOrNull(0.5, 0.5)) &&
                        !AidokuLayout.intersectsAny(first, rest) && !AidokuLayout.intersectsAny(second, rest) &&
                        !first.intersects(second)
                if (!fitsPair(leadArea, trailArea) && sideways) {
                    val space = ctx.tuning.layoutFrameGap * min(placed[lead].fontPixels, placed[trail].fontPixels)
                    val left = min(one.minX, two.minX)
                    val top = min(one.minY, two.minY)
                    leadArea = AidokuRect.fromXYWH(max(left, ownBox(blocks[lead], page).minX), top, placed[lead].bounds.width, placed[lead].bounds.height)
                    trailArea = AidokuRect.fromXYWH(max(left, ownBox(blocks[trail], page).minX), leadArea.maxY + space, placed[trail].bounds.width, placed[trail].bounds.height)
                }
                if (fitsPair(leadArea, trailArea)) {
                    move(lead, leadArea)
                    move(trail, trailArea)
                }
            }
        }
    }

    fun alignStacks(
        ctx: AidokuLayoutContext,
        placed: MutableList<AidokuPlacedText>,
        blocks: List<AidokuBlock>,
        sources: DoubleArray,
        page: AidokuRect,
    ) {
        for (edge in StackEdge.entries) {
            val parent = IntArray(blocks.size) { it }
            fun root(x: Int): Int {
                var r = x
                while (parent[r] != r) r = parent[r]
                return r
            }
            for (a in blocks.indices) {
                if (blocks[a].vertical || placed[a].vertical || placed[a].angle != null) continue
                for (b in a + 1 until blocks.size) {
                    if (blocks[b].vertical || placed[b].vertical || placed[b].angle != null || blocks[a].panel != blocks[b].panel) continue
                    if (stackEdge(blocks[a].bounds, blocks[b].bounds, min(sources[a], sources[b])) == edge) {
                        parent[root(b)] = root(a)
                    }
                }
            }
            fun value(r: AidokuRect) = when (edge) {
                StackEdge.LEFT -> r.minX
                StackEdge.RIGHT -> r.maxX
                StackEdge.CENTRE -> r.midX
            }
            val clusters = blocks.indices.groupBy { root(it) }.values.sortedBy { it[0] }
            for (cluster in clusters) {
                if (cluster.size < 2) continue
                val members = cluster.toMutableList()
                while (members.size >= 2) {
                    val anchor = AidokuCohort.median(members.map { value(blocks[it].bounds) })
                    val trial = placed.toMutableList()
                    var fits = true
                    for (idx in members) {
                        val box = ownBox(blocks[idx], page)
                        val w = placed[idx].frame.width
                        val x = when (edge) {
                            StackEdge.LEFT -> anchor
                            StackEdge.RIGHT -> anchor - w
                            StackEdge.CENTRE -> anchor - w * 0.5
                        }
                        if (box.width < w) { fits = false; break }
                        val cur = trial[idx]
                        trial[idx] = cur.copy(frame = AidokuRect.fromXYWH(min(box.maxX - w, max(box.minX, x)), cur.frame.minY, w, cur.frame.height))
                    }
                    if (!fits) break
                    val colliding = members.filter { idx ->
                        AidokuLayout.intersectsAny(trial[idx].bounds, ctx.withFixed(trial.indices.filter { it != idx }.map { trial[it].bounds }))
                    }
                    val far = colliding.maxByOrNull { abs(value(placed[it].frame) - anchor) }
                    if (far != null) {
                        members.remove(far)
                    } else {
                        for (i in placed.indices) placed[i] = trial[i]
                        break
                    }
                }
            }
        }
    }
}
