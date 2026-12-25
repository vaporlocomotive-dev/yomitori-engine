package li.joye.yakuyomi.engine

import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.exp
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min

/**
 * Port of Aidoku V2 Stage S4b (`PipelineInterior.swift`):
 * - Rule-based free lettering space (`AidokuInterior.ruleApply`) with panel clamping,
 *   4-side growth, 3-4 chamfer `lobeRect`, and symmetric `AidokuRowSpans`.
 * - Learned side model & balloon gate (`AidokuLearnedInterior.apply`) loading `PipelineInterior.json`,
 *   reading both `BALLOON` and `WEAK_BALLOON`, Manhattan L1 ink closing, 63-feature gate,
 *   65-feature side offset regressor, and toned-balloon `ground` extension.
 */
internal class AidokuInteriorModel(
    val threshold: Double,
    val joint: AidokuLgbForest,
    val gate: AidokuLgbForest,
) {
    companion object {
        val sharedModel: AidokuInteriorModel? by lazy {
            val json = AidokuResources.readJsonObject("PipelineInterior") ?: return@lazy null
            val jointTrees = AidokuResources.parseLgbTrees(json.getJSONObject("joint").getJSONArray("trees"))
            val gateTrees = AidokuResources.parseLgbTrees(json.getJSONObject("gate").getJSONArray("trees"))
            if (jointTrees.isEmpty() || gateTrees.isEmpty()) return@lazy null
            AidokuInteriorModel(
                threshold = json.getDouble("threshold"),
                joint = AidokuLgbForest(jointTrees),
                gate = AidokuLgbForest(gateTrees),
            )
        }
    }
}

internal object AidokuInterior {
    const val INK_DISTANCE = 64
    const val HORIZONTAL_REACH = 8.0
    const val VERTICAL_REACH = 3.0
    const val BASE_MARGIN_H = 3.0
    const val BASE_MARGIN_V = 1.5
    const val GROWTH_STEP_H = 1.0
    const val GROWTH_STEP_V = 0.5
    const val GROWTH_STEPS = 6
    const val COLLISION_SHARE = 0.02
    const val EDGE_SHARE = 0.03
    const val EDGE_GUARD = 3
    const val LOBE_SHARE = 0.6
    const val FRAME_HOLD = 0.95
    const val INTERIOR_FRAME_SCORE = 0.70f
    const val ELLIPSE_INSCRIBED = 0.7071

    internal data class Box(val x0: Int, val y0: Int, val x1: Int, val y1: Int)
    internal data class RasterRows(val first: Int, val centre: Int, val halves: IntArray)

    fun apply(
        blocks: List<AidokuBlock>,
        raster: AidokuGrayRaster?,
        pageWidth: Double,
        pageHeight: Double,
        layout: List<AidokuLayoutRegion> = emptyList(),
        model: AidokuInteriorModel? = AidokuInteriorModel.sharedModel,
    ): List<AidokuBlock> {
        val ruled = ruleApply(blocks, raster, pageWidth, pageHeight, layout)
        if (model == null || raster == null || raster.width <= 2 || raster.height <= 2 ||
            raster.pixels.size != raster.width * raster.height ||
            pageWidth < 1.0 || pageHeight < 1.0
        ) {
            return ruled
        }
        return AidokuLearnedInterior.apply(blocks, ruled, raster, pageWidth, pageHeight, layout, model)
    }

    fun ruleApply(
        blocks: List<AidokuBlock>,
        raster: AidokuGrayRaster?,
        pageWidth: Double,
        pageHeight: Double,
        layout: List<AidokuLayoutRegion> = emptyList(),
    ): List<AidokuBlock> {
        if (raster == null || raster.width <= 2 || raster.height <= 2 ||
            raster.pixels.size != raster.width * raster.height ||
            pageWidth < 1.0 || pageHeight < 1.0
        ) {
            return blocks
        }
        val sx = raster.width.toDouble() / pageWidth
        val sy = raster.height.toDouble() / pageHeight
        val grid = AidokuLearnedInterior.Grid(raster, sx, sy)
        val textCells = Array(blocks.size) { i ->
            if (blocks[i].role != AidokuRole.BACKGROUND) grid.cells(blocks[i].bounds) else null
        }
        return blocks.mapIndexed { index, raw ->
            val panel = limitBounds(raw, layout)
            var block = raw.copy(panel = panel)
            if (block.role == AidokuRole.BACKGROUND) return@mapIndexed block
            val start = grid.cells(block.bounds) ?: return@mapIndexed block
            val others = ArrayList<Box>(blocks.size)
            for (j in blocks.indices) {
                if (j != index) textCells[j]?.let { others.add(it) }
            }
            val grown = grow(block, start, grid, panel, avoided(block, layout), others)
                ?: return@mapIndexed block
            val (interior, rows) = grown
            block = block.copy(
                balloon = grid.rect(interior).union(block.bounds),
                rows = rows?.let { r ->
                    AidokuRowSpans(
                        top = r.first / sy,
                        step = 1.0 / sy,
                        centre = (r.centre + 0.5) / sx,
                        halfWidths = DoubleArray(r.halves.size) { r.halves[it] / sx },
                    )
                },
            )
            block
        }
    }

    /** Median line thickness (upper-middle on even count, exact Swift match). */
    fun lineThickness(block: AidokuBlock): Double {
        val lines = block.erasableLines
        if (lines.isEmpty()) return 0.0
        val thicknesses = DoubleArray(lines.size) { i ->
            val b = lines[i].bounds
            if (block.vertical) b.width else b.height
        }
        thicknesses.sort()
        return thicknesses[thicknesses.size / 2]
    }

    fun limitBounds(block: AidokuBlock, layout: List<AidokuLayoutRegion>): AidokuRect? {
        val area = block.bounds.width * block.bounds.height
        if (area <= 0.0) return null
        var best: AidokuRect? = null
        var bestArea = Double.POSITIVE_INFINITY
        for (region in layout) {
            if (region.kind != AidokuLayoutKind.FRAME || region.score < INTERIOR_FRAME_SCORE) continue
            val overlap = region.bounds.intersection(block.bounds) ?: continue
            if (overlap.width * overlap.height >= area * FRAME_HOLD) {
                val rArea = region.bounds.width * region.bounds.height
                if (rArea < bestArea) {
                    bestArea = rArea
                    best = region.bounds
                }
            }
        }
        return best
    }

    fun avoided(block: AidokuBlock, layout: List<AidokuLayoutRegion>): List<AidokuRect> {
        val cx = block.bounds.midX
        val cy = block.bounds.midY
        return layout.asSequence()
            .filter {
                it.kind == AidokuLayoutKind.BALLOON &&
                    it.score >= AidokuLayoutDetector.BALLOON_FLOOR &&
                    !it.bounds.contains(cx, cy)
            }
            .map { it.bounds }
            .toList()
    }

    private fun boxArea(r: Box): Int = max(0, r.x1 - r.x0) * max(0, r.y1 - r.y0)
    private fun boxOverlap(r: Box, o: Box): Int =
        max(0, min(r.x1, o.x1) - max(r.x0, o.x0)) * max(0, min(r.y1, o.y1) - max(r.y0, o.y0))

    private fun grow(
        block: AidokuBlock,
        start: Box,
        grid: AidokuLearnedInterior.Grid,
        bounds: AidokuRect?,
        avoid: List<AidokuRect>,
        others: List<Box>,
    ): Pair<Box, RasterRows?>? {
        val raster = grid.raster
        val width = raster.width
        val height = raster.height
        val em = lineThickness(block)
        if (em <= 0.0) return null
        val unit = grid.cells(AidokuRect(0.0, 0.0, em, em)) ?: return null
        val emX = max(1, unit.x1 - unit.x0)
        val emY = max(1, unit.y1 - unit.y0)
        var lx0 = max(0, start.x0 - (HORIZONTAL_REACH * emX).toInt())
        var ly0 = max(0, start.y0 - (VERTICAL_REACH * emY).toInt())
        var lx1 = min(width, start.x1 + (HORIZONTAL_REACH * emX).toInt())
        var ly1 = min(height, start.y1 + (VERTICAL_REACH * emY).toInt())
        for (bound in listOfNotNull(block.balloon, bounds)) {
            val box = grid.cells(bound) ?: continue
            lx0 = max(lx0, box.x0)
            ly0 = max(ly0, box.y0)
            lx1 = min(lx1, box.x1)
            ly1 = min(ly1, box.y1)
        }
        val limit = Box(lx0, ly0, lx1, ly1)

        var bx0 = max(lx0, start.x0 - (BASE_MARGIN_H * emX).toInt())
        var by0 = max(ly0, start.y0 - (BASE_MARGIN_V * emY).toInt())
        var bx1 = min(lx1, start.x1 + (BASE_MARGIN_H * emX).toInt())
        var by1 = min(ly1, start.y1 + (BASE_MARGIN_V * emY).toInt())
        for (o in others) {
            if (o.x0 < bx1 && o.x1 > bx0 && o.y0 < by1 && o.y1 > by0) {
                when {
                    o.x0 >= start.x1 -> bx1 = min(bx1, o.x0)
                    o.x1 <= start.x0 -> bx0 = max(bx0, o.x1)
                    o.y0 >= start.y1 -> by1 = min(by1, o.y0)
                    o.y1 <= start.y0 -> by0 = max(by0, o.y1)
                }
            }
        }
        val (paper, toned) = AidokuLearnedInterior.paper(grid, start)
        val blocked = avoid.mapNotNull { grid.cells(it) }
        val pad = max(2, AidokuResources.roundAwayFromZero(emX * 0.2))
        val own = AidokuLearnedInterior.ownBoxes(block, grid, pad)
        val region = Box(min(lx0, start.x0), min(ly0, start.y0), max(lx1, start.x1), max(ly1, start.y1))
        val regionWidth = region.x1 - region.x0
        val mask = if (toned) BooleanArray(0) else dirtyMask(region, raster, paper, own, blocked)
        fun dirty(x: Int, y: Int): Boolean = mask[(y - region.y0) * regionWidth + x - region.x0]

        var best = Box(bx0, by0, bx1, by1)
        val startArea = boxArea(start)
        for (side in 0 until 4) {
            val step = if (side < 2) {
                max(1, (GROWTH_STEP_H * emX).toInt())
            } else {
                max(1, (GROWTH_STEP_V * emY).toInt())
            }
            for (iter in 0 until GROWTH_STEPS) {
                val next = when (side) {
                    0 -> best.copy(x0 = max(lx0, best.x0 - step))
                    1 -> best.copy(x1 = min(lx1, best.x1 + step))
                    2 -> best.copy(y0 = max(ly0, best.y0 - step))
                    else -> best.copy(y1 = min(ly1, best.y1 + step))
                }
                val strip = boxArea(next) - boxArea(best)
                if (strip <= 0) break
                var hit = 0
                for (o in others) hit += boxOverlap(next, o) - boxOverlap(best, o)
                if (hit.toDouble() > strip.toDouble() * COLLISION_SHARE) break
                if (blocked.any { boxOverlap(next, it) > boxOverlap(best, it) }) break
                if (!toned && boxArea(best) >= EDGE_GUARD * startArea) {
                    var inkCount = 0
                    val band = when (side) {
                        0 -> Box(next.x0, next.y0, best.x0, next.y1)
                        1 -> Box(best.x1, next.y0, next.x1, next.y1)
                        2 -> Box(next.x0, next.y0, next.x1, best.y0)
                        else -> Box(next.x0, best.y1, next.x1, next.y1)
                    }
                    for (y in band.y0 until band.y1) {
                        for (x in band.x0 until band.x1) {
                            if (dirty(x, y)) inkCount++
                        }
                    }
                    if (inkCount.toDouble() > strip.toDouble() * EDGE_SHARE) break
                }
                best = next
            }
        }
        if (best == start) return null
        if (toned) return best to null

        val limitW = limit.x1 - limit.x0
        val limitH = limit.y1 - limit.y0
        val ink = if (limitW > 4 && limitH > 4) {
            BooleanArray(limitW * limitH).also { arr ->
                for (y in 0 until limitH) {
                    val src = (limit.y0 + y - region.y0) * regionWidth + limit.x0 - region.x0
                    System.arraycopy(mask, src, arr, y * limitW, limitW)
                }
            }
        } else {
            BooleanArray(0)
        }
        val lobe = lobeRect(limit, start, ink)
        val box = if (lobe != null && boxArea(lobe).toDouble() >= LOBE_SHARE * boxArea(best).toDouble()) lobe else best
        val centre = (start.x0 + start.x1) / 2
        val rowSpans = spans(
            centre = centre,
            middle = (start.y0 + start.y1) / 2,
            colStart = limit.x0,
            colEnd = limit.x1,
            rowStart = limit.y0,
            rowEnd = limit.y1,
            width = best.x1 - best.x0,
            open = { x, y -> !dirty(x, y) },
        ) ?: return box to null
        return box to rowSpans
    }

    internal fun spans(
        centre: Int,
        middle: Int,
        colStart: Int,
        colEnd: Int,
        rowStart: Int,
        rowEnd: Int,
        width: Int,
        open: (Int, Int) -> Boolean,
    ): RasterRows? {
        fun half(y: Int): Int {
            if (!open(centre, y)) return 0
            var left = centre
            var right = centre
            while (left - 1 >= colStart && open(left - 1, y)) left--
            while (right + 1 < colEnd && open(right + 1, y)) right++
            return max(0, min(centre - left, right - centre) - 1)
        }
        val midHalf = half(middle)
        if (midHalf <= 0) return null
        val up = ArrayList<Int>()
        var top = middle
        while (top - 1 >= rowStart) {
            val h = half(top - 1)
            if (h <= 0) break
            up.add(h)
            top--
        }
        val down = ArrayList<Int>()
        var bottom = middle
        while (bottom + 1 < rowEnd) {
            val h = half(bottom + 1)
            if (h <= 0) break
            down.add(h)
            bottom++
        }
        val total = up.size + 1 + down.size
        val halves = IntArray(total)
        var idx = 0
        var maxHalf = midHalf
        for (k in up.size - 1 downTo 0) {
            halves[idx++] = up[k]
            if (up[k] > maxHalf) maxHalf = up[k]
        }
        halves[idx++] = midHalf
        for (h in down) {
            halves[idx++] = h
            if (h > maxHalf) maxHalf = h
        }
        return if (maxHalf > width / 2 + 1) RasterRows(top, centre, halves) else null
    }

    private fun dirtyMask(
        region: Box,
        raster: AidokuGrayRaster,
        paper: Int,
        own: List<Box>,
        blocked: List<Box>,
    ): BooleanArray {
        val w = region.x1 - region.x0
        val h = region.y1 - region.y0
        if (w <= 0 || h <= 0) return BooleanArray(0)
        val mask = BooleanArray(w * h)
        val width = raster.width
        val low = (paper - INK_DISTANCE).coerceIn(0, 255)
        val high = (paper + INK_DISTANCE).coerceIn(0, 255)
        for (y in 0 until h) {
            val src = (y + region.y0) * width + region.x0
            val dst = y * w
            for (x in 0 until w) {
                val g = raster.grayAt(src + x)
                mask[dst + x] = g < low || g > high
            }
        }
        fun fill(box: Box, value: Boolean) {
            val x0 = max(box.x0, region.x0)
            val x1 = min(box.x1, region.x1)
            val y0 = max(box.y0, region.y0)
            val y1 = min(box.y1, region.y1)
            if (x0 >= x1 || y0 >= y1) return
            for (y in y0 until y1) {
                val row = (y - region.y0) * w - region.x0
                for (x in x0 until x1) mask[row + x] = value
            }
        }
        for (box in own) fill(box, false)
        for (box in blocked) fill(box, true)
        return mask
    }

    internal fun lobeRect(box: Box, source: Box, ink: BooleanArray): Box? {
        val w = box.x1 - box.x0
        val h = box.y1 - box.y0
        if (w <= 4 || h <= 4 || ink.size != w * h ||
            max(box.x0, source.x0) >= min(box.x1, source.x1) ||
            max(box.y0, source.y0) >= min(box.y1, source.y1)
        ) {
            return null
        }
        val sx0 = max(box.x0, source.x0) - box.x0
        val sx1 = min(box.x1, source.x1) - box.x0
        val sy0 = max(box.y0, source.y0) - box.y0
        val sy1 = min(box.y1, source.y1) - box.y0

        val mask = BooleanArray(w * h)
        val queue = IntArray(w * h)
        var count = 0
        for (y in sy0 until sy1) {
            for (x in sx0 until sx1) {
                val cell = y * w + x
                if (!ink[cell]) {
                    if (x == 0 || x == w - 1 || y == 0 || y == h - 1) return null
                    mask[cell] = true
                    queue[count++] = cell
                }
            }
        }
        var head = 0
        while (head < count) {
            val cell = queue[head++]
            val x = cell % w
            val y = cell / w
            if (x > 0 && !mask[cell - 1] && !ink[cell - 1]) {
                if (x - 1 == 0 || y == 0 || y == h - 1) return null
                mask[cell - 1] = true
                queue[count++] = cell - 1
            }
            if (x + 1 < w && !mask[cell + 1] && !ink[cell + 1]) {
                if (x + 1 == w - 1 || y == 0 || y == h - 1) return null
                mask[cell + 1] = true
                queue[count++] = cell + 1
            }
            if (y > 0 && !mask[cell - w] && !ink[cell - w]) {
                if (y - 1 == 0 || x == 0 || x == w - 1) return null
                mask[cell - w] = true
                queue[count++] = cell - w
            }
            if (y + 1 < h && !mask[cell + w] && !ink[cell + w]) {
                if (y + 1 == h - 1 || x == 0 || x == w - 1) return null
                mask[cell + w] = true
                queue[count++] = cell + w
            }
        }
        if (count == 0) return null

        var minX = w
        var maxX = -1
        var minY = h
        var maxY = -1
        for (idx in 0 until count) {
            val cell = queue[idx]
            val x = cell % w
            val y = cell / w
            if (x < minX) minX = x
            if (x > maxX) maxX = x
            if (y < minY) minY = y
            if (y > maxY) maxY = y
        }
        val ox = minX - 1
        val oy = minY - 1
        val cw = maxX + 2 - ox
        val ch = maxY + 2 - oy
        val cells = cw * ch
        val paper = BooleanArray(cells)
        for (y in 0 until ch) {
            val src = (y + oy) * w + ox
            val dst = y * cw
            for (x in 0 until cw) paper[dst + x] = mask[src + x]
        }

        // Chamfer (3-4) distance transform to nearest non-paper cell.
        val dist = IntArray(cells) { if (paper[it]) Int.MAX_VALUE / 2 else 0 }
        for (pass in 0 until 2) {
            val d = if (pass == 0) -1 else 1
            for (k in 0 until ch) {
                val y = if (pass == 0) k else ch - 1 - k
                for (j in 0 until cw) {
                    val x = if (pass == 0) j else cw - 1 - j
                    val cell = y * cw + x
                    if (dist[cell] <= 0) continue
                    var bestD = if (x == 0 || y == 0 || x == cw - 1 || y == ch - 1) 3 else dist[cell]
                    val ny = y + d
                    if (ny in 0 until ch) {
                        val row = ny * cw + x
                        bestD = min(bestD, dist[row] + 3)
                        if (x > 0) bestD = min(bestD, dist[row - 1] + 4)
                        if (x + 1 < cw) bestD = min(bestD, dist[row + 1] + 4)
                    }
                    val nx = x + d
                    if (nx in 0 until cw) bestD = min(bestD, dist[cell + d] + 3)
                    dist[cell] = bestD
                }
            }
        }
        var peak = 0
        for (v in dist) if (v > peak) peak = v
        if (peak < 6) return null

        val core = BooleanArray(cells)
        var coreCount = 0
        val coreThresh = peak.toDouble() * 0.32
        for (cell in 0 until cells) {
            if (dist[cell].toDouble() >= coreThresh) {
                core[cell] = true
                coreCount++
            }
        }
        val label = IntArray(cells) { -1 }
        var seeds = 0
        val minCore = max(4, coreCount * 3 / 100)
        for (start in 0 until cells) {
            if (!core[start] || label[start] >= 0) continue
            var size = 1
            var index = 0
            queue[0] = start
            label[start] = seeds
            while (index < size) {
                val cell = queue[index++]
                val x = cell % cw
                val y = cell / cw
                for (dy in -1..1) {
                    val ny = y + dy
                    if (ny !in 0 until ch) continue
                    for (dx in -1..1) {
                        val nx = x + dx
                        if (nx !in 0 until cw) continue
                        val next = ny * cw + nx
                        if (core[next] && label[next] < 0) {
                            label[next] = seeds
                            queue[size++] = next
                        }
                    }
                }
            }
            if (size >= minCore) {
                seeds++
            } else {
                for (k in 0 until size) label[queue[k]] = -2
            }
        }
        if (seeds == 0) return null

        var frontier = 0
        for (cell in 0 until cells) {
            if (label[cell] >= 0) {
                queue[frontier++] = cell
            } else {
                label[cell] = -1
            }
        }
        head = 0
        while (head < frontier) {
            val cell = queue[head++]
            val x = cell % cw
            val y = cell / cw
            val own = label[cell]
            if (x > 0 && paper[cell - 1] && label[cell - 1] < 0) {
                label[cell - 1] = own
                queue[frontier++] = cell - 1
            }
            if (x + 1 < cw && paper[cell + 1] && label[cell + 1] < 0) {
                label[cell + 1] = own
                queue[frontier++] = cell + 1
            }
            if (y > 0 && paper[cell - cw] && label[cell - cw] < 0) {
                label[cell - cw] = own
                queue[frontier++] = cell - cw
            }
            if (y + 1 < ch && paper[cell + cw] && label[cell + cw] < 0) {
                label[cell + cw] = own
                queue[frontier++] = cell + cw
            }
        }

        val cover = IntArray(seeds)
        val cy0 = max(sy0 - oy, 0)
        val cy1 = min(sy1 - oy, ch)
        val cx0 = max(sx0 - ox, 0)
        val cx1 = min(sx1 - ox, cw)
        if (cy0 < cy1 && cx0 < cx1) {
            for (y in cy0 until cy1) {
                for (x in cx0 until cx1) {
                    val lab = label[y * cw + x]
                    if (lab >= 0) cover[lab]++
                }
            }
        }
        var lobe = 0
        for (i in 1 until seeds) {
            if (cover[i] > cover[lobe]) lobe = i
        }
        val sourceArea = (source.x1 - source.x0) * (source.y1 - source.y0)
        if (cover[lobe].toDouble() < 0.7 * sourceArea.toDouble()) return null

        val left = IntArray(h) { w }
        val right = IntArray(h)
        var weight = 0.0
        var cx = 0.0
        var cy = 0.0
        for (row in 0 until ch) {
            for (col in 0 until cw) {
                val cell = row * cw + col
                if (label[cell] != lobe) continue
                val x = col + ox
                val y = row + oy
                val dv = dist[cell].toDouble()
                val value = dv * dv
                if (x < left[y]) left[y] = x
                if (x + 1 > right[y]) right[y] = x + 1
                weight += value
                cx += x.toDouble() * value
                cy += y.toDouble() * value
            }
        }
        cx /= weight
        cy /= weight

        val rowSet = HashSet<Int>(64)
        for (k in 0..48) rowSet.add(k * h / 48)
        rowSet.add(AidokuResources.roundAwayFromZero(cy))
        val rows = rowSet.sorted()
        var bestScore = 0.0
        var bestRect: Box? = null
        val wh = (w * h).toDouble()
        for (i in rows.indices) {
            val a = rows[i]
            if (a.toDouble() > cy) break
            var lo = Int.MIN_VALUE
            var hi = Int.MAX_VALUE
            var end = a
            for (j in (i + 1) until rows.size) {
                val b = rows[j]
                while (end < b) {
                    if (left[end] > lo) lo = left[end]
                    if (right[end] < hi) hi = right[end]
                    end++
                }
                if (b.toDouble() < cy || hi <= lo) continue
                val dx = (lo + hi) * 0.5 - cx
                val dy = (a + b) * 0.5 - cy
                val offset = dx * dx + dy * dy
                val score = ((hi - lo) * (b - a)).toDouble() / (1.0 + offset / wh)
                if (score > bestScore) {
                    bestScore = score
                    bestRect = Box(lo + box.x0, a + box.y0, hi + box.x0, b + box.y0)
                }
            }
        }
        return bestRect?.takeIf { min(it.x1 - it.x0, it.y1 - it.y0) >= 3 }
    }
}

internal object AidokuLearnedInterior {
    private const val WINDOW_REACH = 14
    private const val CLOSING = 2
    private const val OPEN_REACH = 3
    private const val PROFILE_REACH = 20.0
    private const val MISSING = -100.0
    private val PROFILE_SHARES = doubleArrayOf(0.05, 0.2, 0.5, 0.9)
    private val PROFILE_FIRST = doubleArrayOf(1.0, 2.0, 4.0)

    internal enum class Path(val code: Int) {
        NONE(0),
        TONED(1),
        OPEN(2),
        OPEN_RF(3),
        ENCLOSED(4),
        TONED_RF(5),
        CLOSED(6),
    }

    internal class Grid(val raster: AidokuGrayRaster, val sx: Double, val sy: Double) {
        val width: Int get() = raster.width
        val height: Int get() = raster.height

        fun cells(rect: AidokuRect?): AidokuInterior.Box? {
            if (rect == null || rect.isEmpty || !rect.isFinite) return null
            if (abs(rect.minX) >= 1e9 || abs(rect.minY) >= 1e9 ||
                abs(rect.maxX) >= 1e9 || abs(rect.maxY) >= 1e9
            ) {
                return null
            }
            val x0 = max(0, floor(rect.minX * sx).toInt())
            val x1 = min(width, ceil(rect.maxX * sx).toInt())
            val y0 = max(0, floor(rect.minY * sy).toInt())
            val y1 = min(height, ceil(rect.maxY * sy).toInt())
            return if (x0 < x1 && y0 < y1) AidokuInterior.Box(x0, y0, x1, y1) else null
        }

        fun rounded(rect: AidokuRect?): AidokuInterior.Box? {
            if (rect == null || !rect.isFinite) return null
            return AidokuInterior.Box(
                AidokuResources.roundAwayFromZero(rect.minX * sx),
                AidokuResources.roundAwayFromZero(rect.minY * sy),
                AidokuResources.roundAwayFromZero(rect.maxX * sx),
                AidokuResources.roundAwayFromZero(rect.maxY * sy),
            )
        }

        fun rect(box: AidokuInterior.Box): AidokuRect =
            AidokuRect(box.x0 / sx, box.y0 / sy, box.x1 / sx, box.y1 / sy)

        fun gray(x: Int, y: Int): Int = raster.grayAt(y * width + x)
    }

    internal class Mask(
        val x0: Int,
        val y0: Int,
        val width: Int,
        val height: Int,
        val on: BooleanArray,
    )

    internal class Pass(
        val box: AidokuInterior.Box,
        val path: Path,
        val closedBox: AidokuInterior.Box,
        val closedPath: Path,
        val mask: Mask,
    )

    internal class Ink(grid: Grid, window: AidokuInterior.Box, paper: Int, own: List<AidokuInterior.Box>) {
        val x0: Int = window.x0
        val y0: Int = window.y0
        val width: Int = window.x1 - window.x0
        val height: Int = window.y1 - window.y0
        val state: ByteArray = ByteArray(width * height)

        init {
            val low = (paper - AidokuInterior.INK_DISTANCE).coerceIn(0, 255)
            val high = (paper + AidokuInterior.INK_DISTANCE).coerceIn(0, 255)
            val gw = grid.width
            for (y in 0 until height) {
                val src = (y + y0) * gw + x0
                val dst = y * width
                for (x in 0 until width) {
                    val g = grid.raster.grayAt(src + x)
                    if (g < low || g > high) state[dst + x] = 1
                }
            }
            for (b in own) {
                val bx0 = max(b.x0, x0)
                val bx1 = min(b.x1, window.x1)
                val by0 = max(b.y0, y0)
                val by1 = min(b.y1, window.y1)
                if (bx0 >= bx1 || by0 >= by1) continue
                for (y in by0 until by1) {
                    val row = (y - y0) * width - x0
                    for (x in bx0 until bx1) state[row + x] = 0
                }
            }
        }

        fun near(radius: Int): ByteArray = dilated(state, width, height, radius)

        companion object {
            /** Manhattan (L1, 4-connected) dilation by [radius] steps. */
            fun dilated(cells: ByteArray, width: Int, height: Int, radius: Int): ByteArray {
                val across = ArrayList<ByteArray>(radius + 1)
                across.add(cells.copyOf())
                for (step in 0 until radius) {
                    val prev = across[step]
                    val next = prev.copyOf()
                    if (width > 1) {
                        for (y in 0 until height) {
                            val row = y * width
                            for (x in 0 until width - 1) {
                                if (prev[row + x].toInt() != 0) next[row + x + 1] = 1
                                if (prev[row + x + 1].toInt() != 0) next[row + x] = 1
                            }
                        }
                    }
                    across.add(next)
                }
                val near = ByteArray(width * height)
                for (dy in -radius..radius) {
                    val rows = across[radius - abs(dy)]
                    val yStart = max(0, -dy)
                    val yEnd = min(height, height - dy)
                    for (y in yStart until yEnd) {
                        val dst = y * width
                        val src = (y + dy) * width
                        for (x in 0 until width) {
                            if (rows[src + x].toInt() != 0) near[dst + x] = 1
                        }
                    }
                }
                return near
            }
        }
    }

    internal class Item(
        val source: AidokuInterior.Box,
        val em: Double,
        val general: DoubleArray,
        val profiles: Array<DoubleArray>,
        val offsets: Array<DoubleArray>,
        val detector: DoubleArray,
        val component: Mask?,
    ) {
        fun sideFeatures(side: Int): DoubleArray {
            val order = IntArray(4)
            order[0] = side
            var p = 1
            for (k in 0 until 4) if (k != side) order[p++] = k
            val out = DoubleArray(1 + general.size + 4 * 9 + 5 * 4)
            var idx = 0
            out[idx++] = side.toDouble()
            for (v in general) out[idx++] = v
            for (t in order) {
                for (v in profiles[t]) out[idx++] = v
            }
            for (o in offsets) {
                for (t in order) out[idx++] = o[t]
            }
            return out
        }

        val gateFeatures: DoubleArray
            get() {
                val out = DoubleArray(general.size + 4 * 9 + 4 * 4 + detector.size)
                var idx = 0
                for (v in general) out[idx++] = v
                for (p in profiles) for (v in p) out[idx++] = v
                // Intentionally omits offsets[1] (comp_c2) to match Aidoku PipelineLearnedInterior.
                for (k in intArrayOf(0, 2, 3, 4)) {
                    for (v in offsets[k]) out[idx++] = v
                }
                for (v in detector) out[idx++] = v
                return out
            }
    }

    fun apply(
        blocks: List<AidokuBlock>,
        ruled: List<AidokuBlock>,
        raster: AidokuGrayRaster,
        pageWidth: Double,
        pageHeight: Double,
        layout: List<AidokuLayoutRegion>,
        model: AidokuInteriorModel,
    ): List<AidokuBlock> {
        val balloons = layout.filter {
            it.kind == AidokuLayoutKind.BALLOON || it.kind == AidokuLayoutKind.WEAK_BALLOON
        }
        val grid = Grid(raster, raster.width.toDouble() / pageWidth, raster.height.toDouble() / pageHeight)
        val text = Array(blocks.size) { i ->
            if (blocks[i].role != AidokuRole.BACKGROUND) grid.cells(blocks[i].bounds) else null
        }
        return ruled.indices.map { index ->
            val cleared = ruled[index].copy(detectedBalloon = null)
            val item = buildItem(index, blocks, ruled, text, grid, balloons) ?: return@map cleared
            val gateProb = 1.0 / (1.0 + exp(-model.gate.sum(item.gateFeatures)))
            if (gateProb < model.threshold) return@map cleared
            val offsets = DoubleArray(4) { side -> max(0.0, model.joint.sum(item.sideFeatures(side))) }
            val s = item.source
            val e = item.em
            val box = AidokuInterior.Box(
                max(0, AidokuResources.roundAwayFromZero(s.x0 - offsets[0] * e)),
                max(0, AidokuResources.roundAwayFromZero(s.y0 - offsets[2] * e)),
                min(grid.width, AidokuResources.roundAwayFromZero(s.x1 + offsets[1] * e)),
                min(grid.height, AidokuResources.roundAwayFromZero(s.y1 + offsets[3] * e)),
            )
            val balloonRect = grid.rect(box)
            cleared.copy(
                balloon = balloonRect,
                detectedBalloon = balloonRect,
                rows = item.component?.let { rows(it, box, grid) },
                ground = ground(grid, item.source, box)?.let { grid.rect(it) },
            )
        }
    }

    internal fun buildItem(
        index: Int,
        blocks: List<AidokuBlock>,
        ruled: List<AidokuBlock>,
        text: Array<AidokuInterior.Box?>,
        grid: Grid,
        balloons: List<AidokuLayoutRegion>,
    ): Item? {
        val block = blocks[index]
        val s = text[index] ?: return null
        if (block.erasableLines.isEmpty()) return null
        val line = AidokuInterior.lineThickness(block)
        val em = max(1.0, line * grid.sx)
        val cells = max(1, ceil(line * grid.sx).toInt())
        val (paper, toned) = paper(grid, s)
        val panel = ruled[index].panel
        val rule = grid.rounded(ruled[index].balloon)
        val rf = grid.cells(block.balloon)
        val inscribed = block.balloon?.let { balloon ->
            val k = (1.0 - AidokuInterior.ELLIPSE_INSCRIBED) * 0.5
            grid.rounded(balloon.insetBy(balloon.width * k, balloon.height * k).union(block.bounds))
        }
        val pass = component(index, blocks, text, grid, cells, paper, toned, panel)
        val comp = pass?.box ?: rule
        val second = pass?.closedBox ?: rule
        val general = doubleArrayOf(
            (s.x1 - s.x0) / em,
            (s.y1 - s.y0) / em,
            if (block.vertical) 1.0 else 0.0,
            block.erasableLines.size.toDouble(),
            if (toned) 1.0 else 0.0,
            if (rf != null) 1.0 else 0.0,
            (pass?.path ?: Path.NONE).code.toDouble(),
            (pass?.closedPath ?: Path.NONE).code.toDouble(),
        )
        val profiles = profiles(index, blocks, text, grid, em, paper, grid.cells(panel))
        fun outward(box: AidokuInterior.Box?): DoubleArray = if (box == null) {
            DoubleArray(4) { MISSING }
        } else {
            doubleArrayOf(
                (s.x0 - box.x0) / em,
                (box.x1 - s.x1) / em,
                (s.y0 - box.y0) / em,
                (box.y1 - s.y1) / em,
            )
        }
        val offsets = arrayOf(outward(comp), outward(second), outward(rule), outward(inscribed), outward(rf))
        val det = detector(block.bounds, balloons)
        return Item(s, em, general, profiles, offsets, det, pass?.mask)
    }

    internal fun ground(grid: Grid, source: AidokuInterior.Box, box: AidokuInterior.Box): AidokuInterior.Box? {
        val quarter = (source.y1 - source.y0) / 4
        if (quarter < 2) return null
        fun reach(side: Int): Int? {
            val ends = ArrayList<Int>()
            for (y in (source.y0 + quarter) until (source.y1 - quarter)) {
                var x = if (side > 0) source.x1 else source.x0 - 1
                var skipped = 0
                while (skipped < 2 && x in 0 until grid.width && grid.gray(x, y) !in 96..170) {
                    x += side
                    skipped++
                }
                if (x !in 0 until grid.width) continue
                val tone = grid.gray(x, y)
                if (tone !in 96..170) continue
                while (x in 0 until grid.width && abs(grid.gray(x, y) - tone) <= 48) {
                    x += side
                }
                ends.add(if (side > 0) x else x + 1)
            }
            if (ends.size.toDouble() < 0.75 * (source.y1 - source.y0 - 2 * quarter).toDouble()) return null
            ends.sort()
            return ends[ends.size / 2]
        }
        val left = min(box.x0, reach(-1) ?: box.x0)
        val right = max(box.x1, reach(1) ?: box.x1)
        return if (left < box.x0 || right > box.x1) AidokuInterior.Box(left, box.y0, right, box.y1) else null
    }

    internal fun detector(bounds: AidokuRect, balloons: List<AidokuLayoutRegion>): DoubleArray {
        val area = max(0.0, bounds.width) * max(0.0, bounds.height)
        val best = DoubleArray(3)
        for (region in balloons) {
            val b = region.bounds
            val w = min(bounds.maxX, b.maxX) - max(bounds.minX, b.minX)
            val h = min(bounds.maxY, b.maxY) - max(bounds.minY, b.minY)
            val share = (max(0.0, w) * max(0.0, h)) / max(1e-9, area)
            val score = region.score.toDouble()
            if (share >= 0.5 && score > best[0]) {
                best[0] = score
                best[1] = share
                best[2] = (b.width * b.height) / max(1.0, area)
            }
        }
        return best
    }

    internal fun paper(grid: Grid, s: AidokuInterior.Box): Pair<Int, Boolean> {
        val bands = IntArray(16)
        val sums = IntArray(16)
        for (y in s.y0 until s.y1) {
            for (x in s.x0 until s.x1) {
                val v = grid.gray(x, y)
                val bin = v ushr 4
                bands[bin]++
                sums[bin] += v
            }
        }
        var band = 0
        for (i in 1 until 16) {
            if (bands[i] > bands[band]) band = i
        }
        val paper = if (bands[band] > 0) sums[band] / bands[band] else 255
        return paper to (bands[band] == 0 || (paper > 96 && paper < 160))
    }

    internal fun ownBoxes(block: AidokuBlock, grid: Grid, pad: Int): List<AidokuInterior.Box> =
        block.erasableLines.mapNotNull { grid.cells(it.bounds) }.map {
            AidokuInterior.Box(it.x0 - pad, it.y0 - pad, it.x1 + pad, it.y1 + pad)
        }

    internal fun flood(
        ink: Ink,
        seed: AidokuInterior.Box,
        radius: Int,
        stopAtBorder: Boolean,
    ): Pair<BooleanArray, AidokuInterior.Box>? {
        val width = ink.width
        val height = ink.height
        val on = BooleanArray(width * height)
        val stack = IntArray(2 * width * height)
        var top = 0
        var count = 0
        var reached = false
        var bx0 = width
        var by0 = height
        var bx1 = 0
        var by1 = 0
        val blocked = if (radius > 0) ink.near(radius) else ink.state
        fun open(i: Int): Boolean = !on[i] && blocked[i].toInt() == 0
        fun fill(x: Int, y: Int) {
            val row = y * width
            if (!open(row + x)) return
            var left = x
            var right = x
            while (left > 0 && open(row + left - 1)) left--
            while (right + 1 < width && open(row + right + 1)) right++
            for (i in (row + left)..(row + right)) on[i] = true
            count += right - left + 1
            if (left < bx0) bx0 = left
            if (right + 1 > bx1) bx1 = right + 1
            if (y < by0) by0 = y
            if (y + 1 > by1) by1 = y + 1
            if (left == 0 || y == 0 || right == width - 1 || y == height - 1) reached = true
            var ny = y - 1
            while (ny <= y + 1) {
                if (ny in 0 until height) {
                    var i = ny * width + left
                    val end = ny * width + right
                    while (i <= end) {
                        if (!open(i)) {
                            i++
                            continue
                        }
                        stack[top++] = i
                        while (i <= end && open(i)) i++
                    }
                }
                ny += 2
            }
        }
        for (y in seed.y0 until seed.y1) {
            for (x in seed.x0 until seed.x1) fill(x, y)
        }
        while (top > 0 && !(stopAtBorder && reached)) {
            val i = stack[--top]
            fill(i % width, i / width)
        }
        return if (count == 0 || (stopAtBorder && reached)) null else on to AidokuInterior.Box(bx0, by0, bx1, by1)
    }

    private fun touchesBorder(on: BooleanArray, width: Int, height: Int): Boolean {
        for (x in 0 until width) {
            if (on[x] || on[(height - 1) * width + x]) return true
        }
        for (y in 0 until height) {
            if (on[y * width] || on[y * width + width - 1]) return true
        }
        return false
    }

    private data class FloodVariant(val on: BooleanArray, val bounds: AidokuInterior.Box, val open: Boolean, val path: Path)

    internal fun component(
        index: Int,
        blocks: List<AidokuBlock>,
        text: Array<AidokuInterior.Box?>,
        grid: Grid,
        em: Int,
        paper: Int,
        toned: Boolean,
        panel: AidokuRect?,
    ): Pass? {
        val block = blocks[index]
        val s = text[index] ?: return null
        var wx0 = max(0, s.x0 - WINDOW_REACH * em)
        var wy0 = max(0, s.y0 - WINDOW_REACH * em)
        var wx1 = min(grid.width, s.x1 + WINDOW_REACH * em)
        var wy1 = min(grid.height, s.y1 + WINDOW_REACH * em)
        grid.cells(panel)?.let { p ->
            wx0 = max(wx0, p.x0)
            wy0 = max(wy0, p.y0)
            wx1 = min(wx1, p.x1)
            wy1 = min(wy1, p.y1)
        }
        if (wx0 >= wx1 || wy0 >= wy1) return null
        val window = AidokuInterior.Box(wx0, wy0, wx1, wy1)
        val w = wx1 - wx0
        val h = wy1 - wy0
        val pad = max(2, AidokuResources.roundAwayFromZero(em * 0.2))
        val ink = Ink(grid, window, paper, ownBoxes(block, grid, pad))
        val s0 = AidokuInterior.Box(
            max(0, s.x0 - wx0),
            max(0, s.y0 - wy0),
            min(wx1, s.x1) - wx0,
            min(wy1, s.y1) - wy0,
        )
        if (s0.x0 >= s0.x1 || s0.y0 >= s0.y1) return null
        val first = flood(ink, s0, radius = 0, stopAtBorder = false) ?: return null
        val (firstOn, firstBounds) = first
        val touches = firstBounds.x0 == 0 || firstBounds.y0 == 0 || firstBounds.x1 == w || firstBounds.y1 == h
        val variants = ArrayList<FloodVariant>(2)
        variants.add(
            FloodVariant(
                on = firstOn,
                bounds = firstBounds,
                open = touches,
                path = if (toned) Path.TONED else if (touches) Path.OPEN else Path.ENCLOSED,
            ),
        )
        if (touches) {
            flood(ink, s0, radius = CLOSING, stopAtBorder = true)?.let { (coreOn, b) ->
                val grown = AidokuInterior.Box(
                    max(0, b.x0 - CLOSING),
                    max(0, b.y0 - CLOSING),
                    min(w, b.x1 + CLOSING),
                    min(h, b.y1 + CLOSING),
                )
                val coreBytes = ByteArray(w * h) { if (coreOn[it]) 1 else 0 }
                val spread = Ink.dilated(coreBytes, w, h, CLOSING)
                val closed = BooleanArray(w * h) { k -> spread[k].toInt() != 0 && ink.state[k].toInt() == 0 }
                if (!touchesBorder(closed, w, h)) {
                    variants.add(
                        FloodVariant(
                            on = closed,
                            bounds = grown,
                            open = false,
                            path = if (toned) Path.TONED else Path.CLOSED,
                        ),
                    )
                }
            }
        }
        val results = ArrayList<Triple<AidokuInterior.Box, Path, Mask>>(variants.size)
        for (v in variants) {
            var path = v.path
            var keep: AidokuInterior.Box? = null
            if (v.open) {
                if (block.balloon != null) {
                    path = if (v.path == Path.TONED) Path.TONED_RF else Path.OPEN_RF
                    keep = grid.cells(block.balloon)?.let {
                        AidokuInterior.Box(it.x0 - wx0, it.y0 - wy0, it.x1 - wx0, it.y1 - wy0)
                    } ?: AidokuInterior.Box(0, 0, 0, 0)
                } else {
                    keep = AidokuInterior.Box(
                        s.x0 - OPEN_REACH * em - wx0,
                        s.y0 - OPEN_REACH * em - wy0,
                        s.x1 + OPEN_REACH * em - wx0,
                        s.y1 + OPEN_REACH * em - wy0,
                    )
                }
            }
            val mask = Mask(wx0, wy0, w, h, v.on)
            if (keep != null) {
                for (y in v.bounds.y0 until v.bounds.y1) {
                    val row = y * w
                    for (x in v.bounds.x0 until v.bounds.x1) {
                        if (mask.on[row + x] && !(x >= keep.x0 && x < keep.x1 && y >= keep.y0 && y < keep.y1)) {
                            mask.on[row + x] = false
                        }
                    }
                }
            }
            var bounds = s0
            extent(mask, v.bounds)?.let { b ->
                fillHoles(mask, b)
                bounds = AidokuInterior.Box(
                    min(b.x0, s0.x0),
                    min(b.y0, s0.y0),
                    max(b.x1, s0.x1),
                    max(b.y1, s0.y1),
                )
            }
            for (y in s0.y0 until s0.y1) {
                val row = y * w
                for (x in s0.x0 until s0.x1) mask.on[row + x] = true
            }
            share(mask, bounds, index, text, s0)
            val r = maxRect(mask, bounds)
            results.add(
                Triple(
                    AidokuInterior.Box(
                        min(r.x0 + wx0, s.x0),
                        min(r.y0 + wy0, s.y0),
                        max(r.x1 + wx0, s.x1),
                        max(r.y1 + wy0, s.y1),
                    ),
                    path,
                    mask,
                ),
            )
        }
        val second = if (results.size > 1) results[1] else results[0]
        return Pass(results[0].first, results[0].second, second.first, second.second, results[0].third)
    }

    internal fun extent(mask: Mask, within: AidokuInterior.Box): AidokuInterior.Box? {
        var x0 = mask.width
        var y0 = mask.height
        var x1 = -1
        var y1 = -1
        val w = mask.width
        for (y in within.y0 until within.y1) {
            val row = y * w
            for (x in within.x0 until within.x1) {
                if (mask.on[row + x]) {
                    if (x < x0) x0 = x
                    if (x > x1) x1 = x
                    if (y < y0) y0 = y
                    if (y > y1) y1 = y
                }
            }
        }
        return if (x1 >= 0) AidokuInterior.Box(x0, y0, x1 + 1, y1 + 1) else null
    }

    internal fun fillHoles(mask: Mask, bounds: AidokuInterior.Box) {
        val w = mask.width
        val bw = bounds.x1 - bounds.x0
        val bh = bounds.y1 - bounds.y0
        if (bw <= 0 || bh <= 0) return
        val outside = BooleanArray(bw * bh)
        val queue = IntArray(bw * bh)
        var tail = 0
        fun visit(x: Int, y: Int) {
            val i = y * bw + x
            if (outside[i] || mask.on[(y + bounds.y0) * w + x + bounds.x0]) return
            outside[i] = true
            queue[tail++] = i
        }
        for (x in 0 until bw) {
            visit(x, 0)
            visit(x, bh - 1)
        }
        for (y in 0 until bh) {
            visit(0, y)
            visit(bw - 1, y)
        }
        var head = 0
        while (head < tail) {
            val i = queue[head++]
            val x = i % bw
            val y = i / bw
            if (x > 0) visit(x - 1, y)
            if (x + 1 < bw) visit(x + 1, y)
            if (y > 0) visit(x, y - 1)
            if (y + 1 < bh) visit(x, y + 1)
        }
        for (y in 0 until bh) {
            val outRow = y * bw
            val dstRow = (y + bounds.y0) * w + bounds.x0
            for (x in 0 until bw) {
                if (!outside[outRow + x]) mask.on[dstRow + x] = true
            }
        }
    }

    internal fun share(
        mask: Mask,
        bounds: AidokuInterior.Box,
        index: Int,
        text: Array<AidokuInterior.Box?>,
        s0: AidokuInterior.Box,
    ) {
        val w = mask.width
        val h = mask.height
        val members = ArrayList<AidokuInterior.Box>()
        for (j in text.indices) {
            if (j == index) continue
            val c = text[j] ?: continue
            val x0 = max(c.x0 - mask.x0, 0)
            val y0 = max(c.y0 - mask.y0, 0)
            val x1 = min(c.x1 - mask.x0, w)
            val y1 = min(c.y1 - mask.y0, h)
            if (x0 >= x1 || y0 >= y1) continue
            var count = 0
            for (y in y0 until y1) {
                val row = y * w
                for (x in x0 until x1) if (mask.on[row + x]) count++
            }
            if (2 * count >= (c.x1 - c.x0) * (c.y1 - c.y0)) {
                members.add(AidokuInterior.Box(c.x0 - mask.x0, c.y0 - mask.y0, c.x1 - mask.x0, c.y1 - mask.y0))
            }
        }
        if (members.isEmpty()) return
        fun dist(b: AidokuInterior.Box, x: Int, y: Int): Int {
            val dx = max(max(b.x0 - x, 0), x - (b.x1 - 1))
            val dy = max(max(b.y0 - y, 0), y - (b.y1 - 1))
            return dx * dx + dy * dy
        }
        for (y in bounds.y0 until bounds.y1) {
            val row = y * w
            for (x in bounds.x0 until bounds.x1) {
                if (!mask.on[row + x]) continue
                val own = dist(s0, x, y)
                if (members.any { dist(it, x, y) < own }) mask.on[row + x] = false
            }
        }
        for (y in s0.y0 until s0.y1) {
            val row = y * w
            for (x in s0.x0 until s0.x1) mask.on[row + x] = true
        }
    }

    internal fun maxRect(mask: Mask, b: AidokuInterior.Box): AidokuInterior.Box {
        val w = b.x1 - b.x0
        if (w <= 0) return AidokuInterior.Box(0, 0, 0, 0)
        var best = 0
        var rect = AidokuInterior.Box(0, 0, 0, 0)
        val heights = IntArray(w + 1)
        val starts = IntArray(w + 1)
        val stacked = IntArray(w + 1)
        for (y in b.y0 until b.y1) {
            val row = y * mask.width + b.x0
            for (x in 0 until w) heights[x] = if (mask.on[row + x]) heights[x] + 1 else 0
            var top = 0
            for (x in 0..w) {
                val current = if (x < w) heights[x] else 0
                var start = x
                while (top > 0 && stacked[top - 1] >= current) {
                    top--
                    start = starts[top]
                    val area = stacked[top] * (x - start)
                    if (area > best) {
                        best = area
                        rect = AidokuInterior.Box(start + b.x0, y - stacked[top] + 1, x + b.x0, y + 1)
                    }
                }
                starts[top] = start
                stacked[top] = current
                top++
            }
        }
        return rect
    }

    internal fun profiles(
        index: Int,
        blocks: List<AidokuBlock>,
        text: Array<AidokuInterior.Box?>,
        grid: Grid,
        em: Double,
        paper: Int,
        panel: AidokuInterior.Box?,
    ): Array<DoubleArray> {
        val s = text[index] ?: return emptyArray()
        val d = (PROFILE_REACH * em).toInt()
        val window = AidokuInterior.Box(
            max(0, s.x0 - d),
            max(0, s.y0 - d),
            min(grid.width, s.x1 + d),
            min(grid.height, s.y1 + d),
        )
        val pad = max(2, AidokuResources.roundAwayFromZero(em * 0.2))
        val ink = Ink(grid, window, paper, ownBoxes(blocks[index], grid, pad))
        val others = ArrayList<AidokuInterior.Box>(text.size)
        for (j in text.indices) if (j != index) text[j]?.let { others.add(it) }
        fun dirty(x: Int, y: Int): Boolean = ink.state[(y - window.y0) * ink.width + x - window.x0].toInt() != 0
        val clip = panel ?: AidokuInterior.Box(0, 0, grid.width, grid.height)

        return Array(4) { side ->
            val length: Int
            val span: Int
            val edge: Int
            when (side) {
                0 -> {
                    length = s.x0 - window.x0
                    span = s.y1 - s.y0
                    edge = s.x0 - clip.x0
                }
                1 -> {
                    length = window.x1 - s.x1
                    span = s.y1 - s.y0
                    edge = clip.x1 - s.x1
                }
                2 -> {
                    length = s.y0 - window.y0
                    span = s.x1 - s.x0
                    edge = s.y0 - clip.y0
                }
                else -> {
                    length = window.y1 - s.y1
                    span = s.x1 - s.x0
                    edge = clip.y1 - s.y1
                }
            }
            val across = if (side < 2) {
                others.filter { it.y0 < s.y1 && it.y1 > s.y0 }
            } else {
                others.filter { it.x0 < s.x1 && it.x1 > s.x0 }
            }
            val counts = IntArray(length)
            var contact = length.toDouble()
            for (k in 0 until length) {
                var inkCount = 0
                val at = when (side) {
                    0 -> s.x0 - 1 - k
                    1 -> s.x1 + k
                    2 -> s.y0 - 1 - k
                    else -> s.y1 + k
                }
                val touched = across.any { if (side < 2) at in it.x0 until it.x1 else at in it.y0 until it.y1 }
                for (j in 0 until span) {
                    val x: Int
                    val y: Int
                    when (side) {
                        0 -> {
                            x = s.x0 - 1 - k
                            y = s.y0 + j
                        }
                        1 -> {
                            x = s.x1 + k
                            y = s.y0 + j
                        }
                        2 -> {
                            x = s.x0 + j
                            y = s.y0 - 1 - k
                        }
                        else -> {
                            x = s.x0 + j
                            y = s.y1 + k
                        }
                    }
                    if (dirty(x, y)) inkCount++
                }
                counts[k] = inkCount
                if (touched && contact == length.toDouble()) contact = k.toDouble()
            }
            val feat = DoubleArray(9)
            for (sIdx in 0 until 4) {
                val share = PROFILE_SHARES[sIdx]
                var found = length
                for (k in 0 until length) {
                    if (counts[k].toDouble() / span.toDouble() > share) {
                        found = k
                        break
                    }
                }
                feat[sIdx] = found.toDouble() / em
            }
            feat[4] = contact / em
            feat[5] = edge.toDouble() / em
            for (fIdx in 0 until 3) {
                val n = min(max(1, (PROFILE_FIRST[fIdx] * em).toInt()), length)
                if (n > 0) {
                    var sum = 0
                    for (k in 0 until n) sum += counts[k]
                    feat[6 + fIdx] = sum.toDouble() / (n * span).toDouble()
                } else {
                    feat[6 + fIdx] = 1.0
                }
            }
            feat
        }
    }

    internal fun rows(mask: Mask, box: AidokuInterior.Box, grid: Grid): AidokuRowSpans? {
        val w = mask.width
        val h = mask.height
        val cx = (box.x0 + box.x1) / 2 - mask.x0
        val cy = (box.y0 + box.y1) / 2 - mask.y0
        if (cx !in 0 until w || cy !in 0 until h) return null
        val r = AidokuInterior.spans(
            centre = cx,
            middle = cy,
            colStart = 0,
            colEnd = w,
            rowStart = 0,
            rowEnd = h,
            width = box.x1 - box.x0,
            open = { x, y -> mask.on[y * w + x] },
        ) ?: return null
        return AidokuRowSpans(
            top = (r.first + mask.y0) / grid.sy,
            step = 1.0 / grid.sy,
            centre = ((cx + mask.x0) + 0.5) / grid.sx,
            halfWidths = DoubleArray(r.halves.size) { r.halves[it] / grid.sx },
        )
    }
}
