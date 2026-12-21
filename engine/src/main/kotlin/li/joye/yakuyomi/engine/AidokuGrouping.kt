package li.joye.yakuyomi.engine

import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import li.joye.yakuyomi.engine.AidokuResources.toDoubleArray
import li.joye.yakuyomi.engine.AidokuResources.toStringList
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.exp
import kotlin.math.floor
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Port of Aidoku V2 Stage S4:
 * - `PipelineParagraphGrouping.swift` (`PipelineGrouping.json` 7-feature logistic cascade + bridges + rubyRails)
 * - `ReaderTranslationPanelOrder.swift` (recursive panel gutter splitter + vertical RTL band ordering)
 * - `PipelineGrouping.swift` (`group`, `ordered`, `readingOrder`, `mergeColumns` + `sharePaper`)
 */
internal object AidokuGrouping {
    private const val BALLOON_FLOOR = 0.40f
    private const val LAYOUT_FRAME_FLOOR = 0.50f

    private const val COLUMN_TOP = 0.1
    private const val COLUMN_HEIGHT = 1.5
    private const val COLUMN_WIDTH = 1.25
    private const val COLUMN_GAP = 2.5
    private const val COLUMN_TIGHT_GAP = 1.05
    private const val COLUMN_WIDE_PITCH = 1.38
    private const val COLUMN_CLOSE = 6
    private const val COLUMN_STACK = 0.8
    private const val COLUMN_STACK_GAP = 0.5

    fun group(
        lines: List<AidokuLine>,
        layout: List<AidokuLayoutRegion>,
        pageWidth: Double,
        pageHeight: Double,
        raster: AidokuGrayRaster? = null,
        direction: AidokuReadingDirection = AidokuReadingDirection.RIGHT_TO_LEFT,
    ): List<AidokuBlock> {
        val usable = lines.filter { line ->
            line.polygon.size >= 3 && line.polygon.all { it.x.isFinite() && it.y.isFinite() }
        }
        if (usable.isEmpty()) return emptyList()

        val inputs = usable.map { line ->
            AidokuParagraphGrouping.Input(
                polygon = line.polygon,
                bounds = line.bounds,
                vertical = line.vertical,
                confidence = line.confidence.toDouble(),
                source = line.text,
            )
        }
        val groups = AidokuParagraphGrouping.group(inputs, layout)
            ?: usable.indices.map { index ->
                AidokuParagraphGrouping.Group(
                    members = listOf(index),
                    readingOrder = listOf(index),
                    polygon = usable[index].polygon,
                    vertical = usable[index].vertical,
                )
            }

        val balloons = layout.filter {
            it.kind == AidokuLayoutKind.BALLOON && it.bounds.isFinite && !it.bounds.isEmpty
        }
        val blocks = groups.map { grp ->
            val members = grp.readingOrder.map { usable[it] }
            val bounds = unionPolygonBounds(members.map { it.polygon })
            val measured = if (members.any { it.measure != null }) {
                unionPolygonBounds(members.map { it.measure ?: it.polygon })
            } else {
                null
            }
            val balloon = enclosingBalloon(bounds, balloons)
            val rubyLines = if (grp.readings.isEmpty()) {
                emptyList()
            } else {
                grp.readings.map { usable[it] }
            }
            AidokuBlock(
                id = 0,
                lines = members,
                bounds = bounds,
                polygon = grp.polygon,
                vertical = grp.vertical,
                readingOrder = 0,
                sourceText = joinedText(members.map { it.text }),
                balloon = balloon,
                measureBounds = measured,
                detectedBalloon = balloon,
                readingLines = rubyLines,
                readings = grp.readingHints,
            )
        }
        return ordered(blocks, layout, pageWidth, pageHeight, raster, direction)
    }

    fun ordered(
        blocks: List<AidokuBlock>,
        layout: List<AidokuLayoutRegion>,
        pageWidth: Double,
        pageHeight: Double,
        raster: AidokuGrayRaster?,
        direction: AidokuReadingDirection,
    ): List<AidokuBlock> {
        val perm = readingOrder(blocks, layout, pageWidth, pageHeight, raster, direction)
        return perm.mapIndexed { rank, index ->
            blocks[index].copy(id = rank, readingOrder = rank)
        }
    }

    fun readingOrder(
        blocks: List<AidokuBlock>,
        layout: List<AidokuLayoutRegion>,
        pageWidth: Double,
        pageHeight: Double,
        raster: AidokuGrayRaster?,
        direction: AidokuReadingDirection = AidokuReadingDirection.RIGHT_TO_LEFT,
    ): List<Int> {
        if (blocks.size <= 1) return blocks.indices.toList()
        val byTop = blocks.indices.sortedWith { a, b ->
            val cmp = blocks[a].bounds.minY.compareTo(blocks[b].bounds.minY)
            if (cmp != 0) cmp else a.compareTo(b)
        }
        val bands = ArrayList<MutableList<Int>>()
        var bottom = Double.NEGATIVE_INFINITY
        for (index in byTop) {
            val box = blocks[index].bounds
            if (bands.isEmpty() || box.minY > bottom) {
                bands.add(mutableListOf(index))
                bottom = box.maxY
            } else {
                bands.last().add(index)
                bottom = max(bottom, box.maxY)
            }
        }
        val rightToLeft = direction == AidokuReadingDirection.RIGHT_TO_LEFT
        val base = bands.flatMap { band ->
            band.sortedWith { first, second ->
                val a = blocks[first].bounds
                val b = blocks[second].bounds
                if (rightToLeft) {
                    if (a.maxX == b.maxX) first.compareTo(second) else b.maxX.compareTo(a.maxX)
                } else {
                    if (a.minX == b.minX) first.compareTo(second) else a.minX.compareTo(b.minX)
                }
            }
        }
        if (direction == AidokuReadingDirection.TOP_TO_BOTTOM) return base
        if (pageWidth <= 0.0 || pageHeight <= 0.0) return base

        val frames = layout
            .filter { it.kind == AidokuLayoutKind.FRAME && it.score >= LAYOUT_FRAME_FLOOR }
            .map { it.bounds }
        val source = raster ?: AidokuGrayRaster.fromFrames(frames, pageWidth, pageHeight) ?: return base
        val gray = if (rightToLeft) source else source.mirrored()
        val page = AidokuRect(0.0, 0.0, pageWidth, pageHeight)
        val unitPage = AidokuRect(0.0, 0.0, 1.0, 1.0)
        val panelInputs = base.map { index ->
            val box = blocks[index].bounds.intersection(page)
            val rect = if (box == null || box.isEmpty) {
                AidokuRect.fromXYWH(0.0, 0.0, 1.0 / pageWidth, 1.0 / pageHeight)
            } else {
                box
            }
            val normRaw = AidokuRect.fromXYWH(
                rect.minX / pageWidth,
                rect.minY / pageHeight,
                max(rect.width, 1.0) / pageWidth,
                max(rect.height, 1.0) / pageHeight,
            )
            val norm = normRaw.intersection(unitPage) ?: AidokuRect.fromXYWH(0.0, 0.0, 1.0 / pageWidth, 1.0 / pageHeight)
            val finalRect = if (rightToLeft) {
                norm
            } else {
                AidokuRect.fromXYWH(1.0 - norm.maxX, norm.minY, norm.width, norm.height)
            }
            AidokuPanelOrder.Input(rect = finalRect, isVertical = blocks[index].vertical)
        }

        val ranks = AidokuPanelOrder.rightToLeftRanks(
            pixels = gray.pixels,
            width = gray.width,
            height = gray.height,
            inputs = panelInputs,
        )
        if (ranks.sorted() != base.indices.toList()) return base
        val out = IntArray(base.size)
        for (slot in ranks.indices) {
            out[ranks[slot]] = base[slot]
        }
        return out.toList()
    }

    fun mergeColumns(
        blocks: List<AidokuBlock>,
        raster: AidokuGrayRaster?,
        pageWidth: Double,
        pageHeight: Double,
        layout: List<AidokuLayoutRegion>,
        direction: AidokuReadingDirection = AidokuReadingDirection.RIGHT_TO_LEFT,
    ): List<AidokuBlock> {
        if (raster == null || raster.width <= 2 || raster.height <= 2 ||
            raster.pixels.size != raster.width * raster.height ||
            pageWidth < 1.0 || pageHeight < 1.0 || blocks.size <= 1
        ) {
            return blocks
        }
        val sx = raster.width.toDouble() / pageWidth
        val sy = raster.height.toDouble() / pageHeight
        val candidates = blocks.indices.filter { idx ->
            blocks[idx].vertical && blocks[idx].role != AidokuRole.BACKGROUND && blocks[idx].lines.isNotEmpty()
        }
        if (candidates.size <= 1) return blocks

        val em = HashMap<Int, Double>(candidates.size * 2)
        for (idx in candidates) {
            em[idx] = AidokuResources.median(blocks[idx].erasableLines.map { it.bounds.width })
        }

        val parent = IntArray(blocks.size) { it }
        fun root(i: Int): Int {
            var cur = i
            while (parent[cur] != cur) {
                parent[cur] = parent[parent[cur]]
                cur = parent[cur]
            }
            return cur
        }

        var merged = false
        for (n in candidates.indices) {
            val i = candidates[n]
            for (m in n + 1 until candidates.size) {
                val j = candidates[m]
                val a = blocks[i].bounds
                val b = blocks[j].bounds
                val ea = em[i] ?: 0.0
                val eb = em[j] ?: 0.0
                val e = min(ea, eb)
                if (e <= 0.0 || a.height <= 0.0 || b.height <= 0.0) continue

                val gap = max(a.minX, b.minX) - min(a.maxX, b.maxX)
                val across = min(a.maxX, b.maxX) - max(a.minX, b.minX)
                if (across >= COLUMN_STACK * min(a.width, b.width) &&
                    max(a.minY, b.minY) - min(a.maxY, b.maxY) <= COLUMN_STACK_GAP * e
                ) {
                    val wa = blocks[i].erasableLines.maxOfOrNull { it.bounds.width } ?: 0.0
                    val wb = blocks[j].erasableLines.maxOfOrNull { it.bounds.width } ?: 0.0
                    if (max(wa, wb) / max(1.0, min(wa, wb)) <= COLUMN_WIDTH) {
                        parent[root(j)] = root(i)
                        merged = true
                        continue
                    }
                }

                if (abs(a.minY - b.minY) > COLUMN_TOP * e ||
                    max(a.height, b.height) / min(a.height, b.height) > COLUMN_HEIGHT ||
                    gap <= 0.0 || gap > COLUMN_GAP * e ||
                    max(ea, eb) / e > COLUMN_WIDTH
                ) {
                    continue
                }

                val pitches = ArrayList<Double>()
                for (blk in arrayOf(blocks[i], blocks[j])) {
                    val xs = blk.erasableLines.map { it.bounds.minX }.sorted()
                    for (k in 1 until xs.size) pitches.add(xs[k] - xs[k - 1])
                }
                val pitch = if (pitches.isEmpty()) 0.0 else AidokuResources.median(pitches)
                if ((gap <= COLUMN_TIGHT_GAP * e || pitch >= COLUMN_WIDE_PITCH * e) &&
                    sharePaper(blocks[i], blocks[j], e, raster, sx, sy)
                ) {
                    parent[root(j)] = root(i)
                    merged = true
                }
            }
        }
        if (!merged) return blocks

        val groups = LinkedHashMap<Int, MutableList<Int>>()
        for (i in blocks.indices) {
            groups.getOrPut(root(i)) { ArrayList() }.add(i)
        }
        val balloons = layout.filter {
            it.kind == AidokuLayoutKind.BALLOON && it.bounds.isFinite && !it.bounds.isEmpty
        }
        val out = ArrayList<AidokuBlock>(groups.size)
        for (i in blocks.indices) {
            if (root(i) != i) continue
            val members = groups[i]!!.sortedBy { blocks[it].readingOrder }
            if (members.size == 1) {
                out.add(blocks[i])
                continue
            }
            val parts = members.map { blocks[it] }
            val unionBounds = parts.map { it.bounds }.reduce { acc, r -> acc.union(r) }
            val measureUnion = if (parts.any { it.measureBounds != null }) {
                parts.map { it.measureBounds ?: it.bounds }.reduce { acc, r -> acc.union(r) }
            } else {
                null
            }
            val encBalloon = enclosingBalloon(unionBounds, balloons)
            out.add(
                parts[0].copy(
                    lines = parts.flatMap { it.lines },
                    readingLines = parts.flatMap { it.readingLines },
                    readings = parts.flatMap { it.readings },
                    bounds = unionBounds,
                    polygon = unionBounds.corners(),
                    sourceText = joinedText(parts.map { it.sourceText }),
                    measureBounds = measureUnion,
                    balloon = encBalloon,
                    detectedBalloon = encBalloon,
                ),
            )
        }
        return ordered(out, layout, pageWidth, pageHeight, raster, direction)
    }

    /**
     * S4 ruby pass over detected vertical ruby rails: expands the crop across its host kanji run
     * and re-reads with CTC span alignment so short/clipped furigana gets full `"base=reading"` hints.
     */
    suspend fun rereadRuby(
        blocks: List<AidokuBlock>,
        lines: List<AidokuLine>,
        minConfidence: Double = 0.30,
        readCharacters: suspend (List<Pt>) -> AidokuPpocrRecognizer.CharacterRead?,
    ): List<AidokuBlock> {
        if (blocks.none { it.readings.isNotEmpty() }) return blocks
        val usable = lines.filter { line ->
            line.polygon.size >= 3 && line.polygon.all { it.x.isFinite() && it.y.isFinite() }
        }
        val inputs = usable.map { line ->
            AidokuParagraphGrouping.Input(
                polygon = line.polygon,
                bounds = line.bounds,
                vertical = line.vertical,
                confidence = line.confidence.toDouble(),
                source = line.text,
            )
        }
        val crops = AidokuParagraphGrouping.rubyCrops(inputs)
        if (crops.isEmpty()) return blocks

        val readingsByBlock = blocks.map { it.readings.toMutableList() }
        // Slots already reread so a block glossing the same kanji twice fills each in turn.
        val taken = HashSet<Long>()
        for (crop in crops) {
            currentCoroutineContext().ensureActive()
            val old = AidokuParagraphGrouping.rubyHint(inputs[crop.rail], inputs[crop.host]) ?: continue
            val b = blocks.indexOfFirst { blk ->
                blk.readingLines.any { it.polygon == usable[crop.rail].polygon }
            }
            if (b < 0) continue
            val blockReadings = readingsByBlock[b]
            val slot = blockReadings.indices.firstOrNull { idx ->
                blockReadings[idx] == old && (((b.toLong() shl 32) or idx.toLong()) !in taken)
            } ?: continue
            taken.add((b.toLong() shl 32) or slot.toLong())

            val c = crop.crop
            if (c.height < 1.5 * c.width) continue
            val polygon = listOf(
                Pt(c.minX.toFloat(), c.minY.toFloat()),
                Pt(c.maxX.toFloat(), c.minY.toFloat()),
                Pt(c.maxX.toFloat(), c.maxY.toFloat()),
                Pt(c.minX.toFloat(), c.maxY.toFloat()),
            )
            val result = readCharacters(polygon) ?: continue
            if (!result.rotatedCounterClockwise) continue
            val chars = result.characters.filter { !it.text.isBlank() }.toMutableList()
            while (chars.isNotEmpty() && !AidokuParagraphGrouping.allCodePointsMatch(chars.first().text, AidokuParagraphGrouping::isRubyKana)) {
                chars.removeAt(0)
            }
            while (chars.isNotEmpty() && !AidokuParagraphGrouping.allCodePointsMatch(chars.last().text, AidokuParagraphGrouping::isRubyKana)) {
                chars.removeAt(chars.lastIndex)
            }
            if (chars.isEmpty()) continue
            if (!chars.all { AidokuParagraphGrouping.allCodePointsMatch(it.text, AidokuParagraphGrouping::isRubyKana) }) continue
            if (result.read.confidence < minConfidence) continue

            val text = chars.joinToString("") { it.text }
            val railCount = AidokuParagraphGrouping.nonWhitespaceScalarCount(inputs[crop.rail].source)
            if (AidokuParagraphGrouping.nonWhitespaceScalarCount(text) < railCount) continue

            val shortSide = min(c.width, c.height)
            val pad = if (max(c.width, c.height) >= 1.5 * shortSide) shortSide / 20.0 else 0.0
            val along = c.height + 2.0 * pad
            val start = c.minY - pad + chars.first().spanStart * along - c.width / 2.0
            val end = c.minY - pad + chars.last().spanEnd * along + c.width / 2.0
            val low = min(max(c.minY, start), c.maxY)
            val high = max(low, min(c.maxY, end))
            val hint = AidokuParagraphGrouping.rubyHint(
                rail = inputs[crop.rail],
                host = inputs[crop.host],
                reading = text,
                spanStart = low,
                spanEnd = high,
            )
            if (hint != null) {
                blockReadings[slot] = hint
            }
        }
        return blocks.mapIndexed { idx, blk ->
            if (readingsByBlock[idx] == blk.readings) blk else blk.copy(readings = readingsByBlock[idx])
        }
    }

    private data class CellBox(val x0: Int, val y0: Int, val x1: Int, val y1: Int)

    private fun cellsOf(rect: AidokuRect, width: Int, height: Int, sx: Double, sy: Double): CellBox? {
        if (rect.isEmpty || !rect.isFinite) return null
        if (abs(rect.minX) >= 1e9 || abs(rect.minY) >= 1e9 || abs(rect.maxX) >= 1e9 || abs(rect.maxY) >= 1e9) {
            return null
        }
        val x0 = max(0, floor(rect.minX * sx).toInt())
        val x1 = min(width, ceil(rect.maxX * sx).toInt())
        val y0 = max(0, floor(rect.minY * sy).toInt())
        val y1 = min(height, ceil(rect.maxY * sy).toInt())
        return if (x0 < x1 && y0 < y1) CellBox(x0, y0, x1, y1) else null
    }

    private fun sharePaper(
        a: AidokuBlock,
        b: AidokuBlock,
        em: Double,
        raster: AidokuGrayRaster,
        sx: Double,
        sy: Double,
    ): Boolean {
        val sa = cellsOf(a.bounds, raster.width, raster.height, sx, sy) ?: return false
        val sb = cellsOf(b.bounds, raster.width, raster.height, sx, sy) ?: return false
        val e = max(1, ceil(em * sx).toInt())
        val x0 = max(0, min(sa.x0, sb.x0) - 14 * e)
        val y0 = max(0, min(sa.y0, sb.y0) - 14 * e)
        val x1 = min(raster.width, max(sa.x1, sb.x1) + 14 * e)
        val y1 = min(raster.height, max(sa.y1, sb.y1) + 14 * e)
        val w = x1 - x0
        val h = y1 - y0
        if (w <= 0 || h <= 0) return false

        // 16-bin paper mode level over sa (`PipelineLearnedInterior.paper`).
        val bands = IntArray(16)
        val sums = IntArray(16)
        for (yy in sa.y0 until sa.y1) {
            val rowOff = yy * raster.width
            for (xx in sa.x0 until sa.x1) {
                val v = raster.pixels[rowOff + xx].toInt() and 0xFF
                val bin = v ushr 4
                bands[bin]++
                sums[bin] += v
            }
        }
        var bestBin = 15
        var bestCount = -1
        for (bin in 0 until 16) {
            if (bands[bin] > bestCount) {
                bestCount = bands[bin]
                bestBin = bin
            }
        }
        val paper = if (bands[bestBin] > 0) sums[bestBin] / bands[bestBin] else 255

        val dirty = BooleanArray(w * h)
        for (yy in 0 until h) {
            val rRow = (yy + y0) * raster.width + x0
            val dRow = yy * w
            for (xx in 0 until w) {
                val g = raster.pixels[rRow + xx].toInt() and 0xFF
                dirty[dRow + xx] = abs(g - paper) > 64
            }
        }
        val pad = max(2, (em * sx * 0.2).roundToInt())
        for (line in a.erasableLines + b.erasableLines) {
            val c = cellsOf(line.bounds, raster.width, raster.height, sx, sy) ?: continue
            val ly0 = max(0, c.y0 - pad - y0)
            val ly1 = min(h, max(0, c.y1 + pad - y0))
            val lx0 = max(0, c.x0 - pad - x0)
            val lx1 = min(w, max(0, c.x1 + pad - x0))
            if (ly0 >= ly1 || lx0 >= lx1) continue
            for (yy in ly0 until ly1) {
                val dRow = yy * w
                for (xx in lx0 until lx1) dirty[dRow + xx] = false
            }
        }

        val seedX0 = sa.x0 - x0
        val seedY0 = sa.y0 - y0
        val seedX1 = sa.x1 - x0
        val seedY1 = sa.y1 - y0
        val stackX = IntArray(w * h)
        val stackY = IntArray(w * h)

        fun spread(on: BooleanArray, initialTop: Int, isOpen: (Int) -> Boolean) {
            var sp = initialTop
            while (sp > 0) {
                val kx = stackX[--sp]
                val ky = stackY[sp]
                val k = ky * w + kx
                if (kx > 0) {
                    val n = k - 1
                    if (!on[n] && isOpen(n)) {
                        on[n] = true
                        stackX[sp] = kx - 1
                        stackY[sp] = ky
                        sp++
                    }
                }
                if (kx + 1 < w) {
                    val n = k + 1
                    if (!on[n] && isOpen(n)) {
                        on[n] = true
                        stackX[sp] = kx + 1
                        stackY[sp] = ky
                        sp++
                    }
                }
                if (ky > 0) {
                    val n = k - w
                    if (!on[n] && isOpen(n)) {
                        on[n] = true
                        stackX[sp] = kx
                        stackY[sp] = ky - 1
                        sp++
                    }
                }
                if (ky + 1 < h) {
                    val n = k + w
                    if (!on[n] && isOpen(n)) {
                        on[n] = true
                        stackX[sp] = kx
                        stackY[sp] = ky + 1
                        sp++
                    }
                }
            }
        }

        fun flood(blocked: BooleanArray): BooleanArray? {
            val on = BooleanArray(w * h)
            var sp = 0
            for (yy in seedY0 until seedY1) {
                val rowOff = yy * w
                for (xx in seedX0 until seedX1) {
                    val idx = rowOff + xx
                    if (!blocked[idx] && !on[idx]) {
                        on[idx] = true
                        stackX[sp] = xx
                        stackY[sp] = yy
                        sp++
                    }
                }
            }
            if (sp == 0) return null
            spread(on, sp) { !blocked[it] }

            val outside = BooleanArray(w * h)
            var esp = 0
            for (xx in 0 until w) {
                if (!on[xx] && !outside[xx]) {
                    outside[xx] = true
                    stackX[esp] = xx
                    stackY[esp] = 0
                    esp++
                }
                if (h > 1) {
                    val bot = (h - 1) * w + xx
                    if (!on[bot] && !outside[bot]) {
                        outside[bot] = true
                        stackX[esp] = xx
                        stackY[esp] = h - 1
                        esp++
                    }
                }
            }
            for (yy in 1 until h - 1) {
                val left = yy * w
                if (!on[left] && !outside[left]) {
                    outside[left] = true
                    stackX[esp] = 0
                    stackY[esp] = yy
                    esp++
                }
                if (w > 1) {
                    val right = left + w - 1
                    if (!on[right] && !outside[right]) {
                        outside[right] = true
                        stackX[esp] = w - 1
                        stackY[esp] = yy
                        esp++
                    }
                }
            }
            spread(outside, esp) { !on[it] }
            for (k in 0 until w * h) {
                if (!outside[k]) on[k] = true
            }
            return on
        }

        val open = flood(dirty) ?: return false
        var inside = 0
        var total = 0
        for (yy in (sb.y0 - y0) until (sb.y1 - y0)) {
            val rowOff = yy * w
            for (xx in (sb.x0 - x0) until (sb.x1 - x0)) {
                total++
                if (open[rowOff + xx]) inside++
            }
        }
        if (total <= 0 || inside.toDouble() / total.toDouble() <= 0.5) return false

        var closed = dirty.copyOf()
        repeat(COLUMN_CLOSE) {
            val prev = closed
            val next = prev.copyOf()
            for (ky in 0 until h) {
                val row = ky * w
                for (kx in 0 until w) {
                    val k = row + kx
                    if (!prev[k]) {
                        if ((kx > 0 && prev[k - 1]) ||
                            (kx + 1 < w && prev[k + 1]) ||
                            (ky > 0 && prev[k - w]) ||
                            (ky + 1 < h && prev[k + w])
                        ) {
                            next[k] = true
                        }
                    }
                }
            }
            closed = next
        }
        val shut = flood(closed) ?: return false
        for (xx in 0 until w) {
            if (shut[xx] || shut[(h - 1) * w + xx]) return false
        }
        for (yy in 0 until h) {
            if (shut[yy * w] || shut[yy * w + w - 1]) return false
        }
        return true
    }

    fun enclosingBalloon(bounds: AidokuRect, balloons: List<AidokuLayoutRegion>): AidokuRect? {
        if (bounds.isEmpty || !bounds.isFinite) return null
        val area = bounds.area
        return balloons
            .filter { it.score >= BALLOON_FLOOR }
            .map { it.bounds }
            .filter { balloon ->
                val overlap = balloon.intersection(bounds)
                overlap != null && overlap.area >= area * 0.5
            }
            .minByOrNull { it.area }
    }

    fun joinedText(parts: List<String>): String {
        val sb = StringBuilder()
        for (part in parts) {
            if (part.isEmpty()) continue
            if (sb.isNotEmpty()) {
                val lastCp = Character.codePointBefore(sb, sb.length)
                val firstCp = part.codePointAt(0)
                if (!(isJoinCjk(lastCp) && isJoinCjk(firstCp))) {
                    sb.append(' ')
                }
            }
            sb.append(part)
        }
        return sb.toString()
    }

    private fun isJoinCjk(cp: Int): Boolean =
        cp in 0x2E80..0xA4CF ||
            cp in 0xAC00..0xD7AF ||
            cp in 0xF900..0xFAFF ||
            cp in 0xFF00..0xFFEF ||
            cp in 0x20000..0x323AF ||
            cp in 0x2000..0x206F

    private fun unionPolygonBounds(polygons: List<List<Pt>>): AidokuRect {
        var acc: AidokuRect? = null
        for (poly in polygons) {
            if (poly.isEmpty()) continue
            val b = AidokuRect.fromPoints(poly)
            acc = if (acc == null) b else acc.union(b)
        }
        return acc ?: AidokuRect(0.0, 0.0, 0.0, 0.0)
    }
}

internal object AidokuParagraphGrouping {
    data class Input(
        val polygon: List<Pt>,
        val bounds: AidokuRect,
        val vertical: Boolean,
        val confidence: Double,
        val source: String = "",
    )

    data class Group(
        val members: List<Int>,
        val readingOrder: List<Int>,
        val polygon: List<Pt>,
        val vertical: Boolean,
        val readings: List<Int> = emptyList(),
        val readingHints: List<String> = emptyList(),
    )

    internal class Model(
        val features: List<String>,
        val mean: DoubleArray,
        val scale: DoubleArray,
        val weights: DoubleArray,
        val bias: Double,
        val joinAbove: Double,
        val cutBelow: Double,
        val pitchRatio: Double?,
    )

    private val EXPECTED_FEATURES = listOf(
        "gap_med",
        "head",
        "rftext_same",
        "balloon_same",
        "A_end",
        "min_cjk",
        "max_wn",
    )

    internal val sharedModel: Model? by lazy {
        val json = AidokuResources.readJsonObject("PipelineGrouping") ?: return@lazy null
        val features = json.getJSONArray("features").toStringList()
        val mean = json.getJSONArray("mean").toDoubleArray()
        val scale = json.getJSONArray("scale").toDoubleArray()
        val weights = json.getJSONArray("weights").toDoubleArray()
        if (features != EXPECTED_FEATURES ||
            mean.size != EXPECTED_FEATURES.size ||
            scale.size != EXPECTED_FEATURES.size ||
            weights.size != EXPECTED_FEATURES.size
        ) {
            return@lazy null
        }
        val pitchRatio = if (json.has("pitchRatio") && !json.isNull("pitchRatio")) {
            json.getDouble("pitchRatio")
        } else {
            null
        }
        Model(
            features = features,
            mean = mean,
            scale = scale,
            weights = weights,
            bias = json.getDouble("bias"),
            joinAbove = json.getDouble("joinAbove"),
            cutBelow = json.getDouble("cutBelow"),
            pitchRatio = pitchRatio,
        )
    }

    private val SENTENCE_ENDS: Set<Int> = run {
        val s = "。．.！!？?…‥」』）)〉》】♡♥♪"
        val set = HashSet<Int>(32)
        var i = 0
        while (i < s.length) {
            val cp = s.codePointAt(i)
            set.add(cp)
            i += Character.charCount(cp)
        }
        set
    }

    private class Line(
        val u0: Double,
        val u1: Double,
        val v0: Double,
        val v1: Double,
        val vertical: Boolean,
        val width: Double,
        val relative: Double,
        val junk: Boolean,
        val regions: Set<Int>,
        val textBox: Int?,
        val balloon: Int?,
        val letters: Int,
        val ends: Boolean,
        val cjk: Double,
        val pitch: Double,
    )

    private enum class Kind { NEXT, STACKED, OVERLAP }
    private data class Candidate(val i: Int, val j: Int, val kind: Kind)
    private data class IndexPair(val i: Int, val j: Int)
    private data class FallbackLink(val j: Int, val tight: Boolean, val gap: Double)

    fun group(
        inputs: List<Input>,
        layout: List<AidokuLayoutRegion>,
        model: Model? = sharedModel,
    ): List<Group>? {
        if (!inputs.all { inp ->
                inp.polygon.size >= 3 &&
                    inp.polygon.all { it.x.isFinite() && it.y.isFinite() } &&
                    inp.bounds.isFinite
            }
        ) {
            return null
        }
        val finiteLayout = layout.filter { it.bounds.isFinite }
        val (lines, median) = prepare(inputs, finiteLayout)
        val root = cascade(lines, median, model)
        val rails = rubyRails(inputs)
        val components = ArrayList<MutableList<Int>>()
        val rootIndex = HashMap<Int, Int>()
        for (i in inputs.indices) {
            if (rails.containsKey(i)) continue
            val r = root[i]
            val slot = rootIndex.getOrPut(r) {
                components.add(ArrayList())
                components.size - 1
            }
            components[slot].add(i)
        }
        val sortedRailKeys = rails.keys.sorted()
        return components.map { members ->
            val memberSet = members.toHashSet()
            val assembled = assemble(members, inputs)
            val attachedReadings = sortedRailKeys.filter { key -> memberSet.contains(rails[key]) }
            val hints = attachedReadings.mapNotNull { key -> rubyHint(inputs[key], inputs[rails.getValue(key)]) }
            assembled.copy(readings = attachedReadings, readingHints = hints)
        }
    }

    private fun frac(b: AidokuRect, r: AidokuRect): Double {
        val ix = max(0.0, min(b.maxX, r.maxX) - max(b.minX, r.minX)) *
            max(0.0, min(b.maxY, r.maxY) - max(b.minY, r.minY))
        return ix / max(1e-6, (b.maxX - b.minX) * (b.maxY - b.minY))
    }

    private fun isParagraphCjk(cp: Int): Boolean =
        cp in 0x2E80..0xA4CF ||
            cp in 0xAC00..0xD7AF ||
            cp in 0xF900..0xFAFF ||
            cp in 0xFF00..0xFFEF

    private fun nonWhitespaceScalars(text: String): IntArray {
        val out = ArrayList<Int>(text.length)
        var idx = 0
        while (idx < text.length) {
            val cp = text.codePointAt(idx)
            idx += Character.charCount(cp)
            if (!Character.isWhitespace(cp)) out.add(cp)
        }
        return out.toIntArray()
    }

    private fun prepare(
        inputs: List<Input>,
        layout: List<AidokuLayoutRegion>,
    ): Pair<List<Line>, Double> {
        val thick = inputs.map { min(it.bounds.maxX - it.bounds.minX, it.bounds.maxY - it.bounds.minY) }.sorted()
        val median = if (thick.isEmpty()) 1.0 else max(1.0, thick[thick.size / 2])
        val scopes = layout.filter { it.kind == AidokuLayoutKind.TEXT || it.kind == AidokuLayoutKind.BALLOON }.map { it.bounds }
        val texts = layout.filter { it.kind == AidokuLayoutKind.TEXT }.map { it.bounds }
        val balloons = layout.filter { it.kind == AidokuLayoutKind.BALLOON }.map { it.bounds }
        val sfx = layout.filter { it.kind == AidokuLayoutKind.SFX }.map { it.bounds }

        fun owner(b: AidokuRect, regions: List<AidokuRect>): Int? {
            var bestIdx = -1
            var bestFrac = -1.0
            for (k in regions.indices) {
                val f = frac(b, regions[k])
                if (bestIdx < 0 || f > bestFrac) {
                    bestIdx = k
                    bestFrac = f
                }
            }
            return if (bestIdx >= 0 && bestFrac >= 0.5) bestIdx else null
        }

        val lines = inputs.map { input ->
            val b = input.bounds
            val u0: Double
            val u1: Double
            val v0: Double
            val v1: Double
            if (input.vertical) {
                u0 = -b.maxX
                u1 = -b.minX
                v0 = b.minY
                v1 = b.maxY
            } else {
                u0 = b.minY
                u1 = b.maxY
                v0 = b.minX
                v1 = b.maxX
            }
            val cps = nonWhitespaceScalars(input.source)
            val inScope = scopes.maxOfOrNull { frac(b, it) } ?: 0.0
            val inSfx = sfx.maxOfOrNull { frac(b, it) } ?: 0.0
            val relative = (u1 - u0) / median
            val junk = (inScope < 0.9 && relative > 1.6) ||
                (inScope < 0.5 && (input.confidence < 0.8 || inSfx > 0.5))
            val heldScopes = HashSet<Int>()
            for (sIdx in scopes.indices) {
                if (frac(b, scopes[sIdx]) >= 0.8) heldScopes.add(sIdx)
            }
            val cjkCount = cps.count(::isParagraphCjk)
            Line(
                u0 = u0,
                u1 = u1,
                v0 = v0,
                v1 = v1,
                vertical = input.vertical,
                width = max(1.0, u1 - u0),
                relative = relative,
                junk = junk,
                regions = heldScopes,
                textBox = owner(b, texts),
                balloon = owner(b, balloons),
                letters = cps.size,
                ends = cps.isNotEmpty() && SENTENCE_ENDS.contains(cps.last()),
                cjk = if (cps.isEmpty()) 0.0 else cjkCount.toDouble() / cps.size.toDouble(),
                pitch = if (cps.isEmpty()) 0.0 else max(1.0, v1 - v0) / cps.size.toDouble(),
            )
        }
        return lines to median
    }

    private fun candidates(lines: List<Line>): List<Candidate> {
        val out = ArrayList<Candidate>()
        for (i in lines.indices) {
            val a = lines[i]
            val wi = a.u1 - a.u0
            for (j in lines.indices) {
                if (j == i || lines[j].vertical != a.vertical) continue
                val b = lines[j]
                val wj = b.u1 - b.u0
                val w = 0.5 * (wi + wj)
                val ov = min(a.v1, b.v1) - max(a.v0, b.v0)
                val uov = min(a.u1, b.u1) - max(a.u0, b.u0)
                if (ov > 0.0 && uov > 0.0 && ov * uov > 0.3 * min(wi * (a.v1 - a.v0), wj * (b.v1 - b.v0))) {
                    if (i < j) out.add(Candidate(i, j, Kind.OVERLAP))
                    continue
                }
                if (ov > 0.0 && b.u0 >= a.u0 + 0.5 * wi && b.u0 - a.u1 < 3.0 * w) {
                    out.add(Candidate(i, j, Kind.NEXT))
                } else if (uov > 0.5 * min(wi, wj) && b.v0 >= a.v1 - 0.2 * w && b.v0 - a.v1 < 3.0 * w) {
                    out.add(Candidate(i, j, Kind.STACKED))
                }
            }
        }
        return out
    }

    private fun fallbackLinks(lines: List<Line>, cand: List<Candidate>): Set<IndexPair> {
        val byLine = HashMap<Int, MutableList<Int>>()
        val order = ArrayList<Int>()
        for (c in cand) {
            if (c.kind != Kind.NEXT) continue
            if (!byLine.containsKey(c.i)) {
                order.add(c.i)
                byLine[c.i] = ArrayList()
            }
            byLine[c.i]!!.add(c.j)
        }

        val link = HashMap<Int, FallbackLink>()
        val linkOrder = ArrayList<Int>()
        for (i in order) {
            if (lines[i].junk) continue
            val a = lines[i]
            val wi = a.u1 - a.u0
            val options = byLine[i]!!.filter { !lines[it].junk }.sortedWith { x, y ->
                val gx = lines[x].u0 - a.u1
                val gy = lines[y].u0 - a.u1
                if (gx != gy) gx.compareTo(gy) else x.compareTo(y)
            }
            for (j in options) {
                val b = lines[j]
                val wj = b.u1 - b.u0
                val gap = b.u0 - a.u1
                val ov = min(a.v1, b.v1) - max(a.v0, b.v0)
                val w = 0.5 * (wi + wj)
                val head = abs(b.v0 - a.v0)
                val short = min(a.v1 - a.v0, b.v1 - b.v0)
                val wr = max(wi, wj) / max(1e-6, min(wi, wj))
                if (a.regions.isNotEmpty() && b.regions.isNotEmpty() && a.regions.none { b.regions.contains(it) }) {
                    continue
                }
                if (wr > 3.2) continue
                if (!a.vertical && wr > 1.2 && min(a.letters, b.letters) > 0 && max(a.letters, b.letters) <= 5) {
                    continue
                }
                val kind = when {
                    gap < 0.5 * w && (ov >= 0.75 * short || (ov >= 0.5 * short && wr < 1.5)) -> 1
                    short - ov > max(0.1 * short, 0.7 * w) -> 0
                    a.vertical -> if (gap < 0.55 * w) 1 else if (gap < 0.9 * w && head < 0.8 * w) 2 else 0
                    else -> if (gap < 1.2 * w) 1 else 0
                }
                if (kind > 0) {
                    link[i] = FallbackLink(j = j, tight = kind == 1, gap = gap / w)
                    linkOrder.add(i)
                    break
                }
            }
        }

        val into = HashMap<Int, MutableList<Double>>()
        for (i in linkOrder) {
            val l = link[i]!!
            if (l.tight) into.getOrPut(l.j) { ArrayList() }.add(l.gap)
        }
        val accepted = HashSet<IndexPair>()
        for (i in linkOrder) {
            val l = link[i]!!
            if (!l.tight) {
                val around = ArrayList<Double>()
                into[i]?.let { around.addAll(it) }
                val next = link[l.j]
                if (next != null && next.tight) around.add(next.gap)
                val tightest = around.minOrNull()
                if (tightest != null && tightest < 0.33 * l.gap) continue
            }
            accepted.add(IndexPair(i, l.j))
        }
        return accepted
    }

    private fun cascade(lines: List<Line>, median: Double, model: Model?): IntArray {
        val cand = candidates(lines)
        val fallback = fallbackLinks(lines, cand)
        val outGap = DoubleArray(lines.size) { 9.0 }
        val inGap = DoubleArray(lines.size) { 9.0 }
        for (c in cand) {
            if (c.kind == Kind.NEXT) {
                val w = 0.5 * (lines[c.i].width + lines[c.j].width)
                val g = (lines[c.j].u0 - lines[c.i].u1) / w
                if (g < outGap[c.i]) outGap[c.i] = g
                if (g < inGap[c.j]) inGap[c.j] = g
            }
        }

        val joins = ArrayList<Pair<IndexPair, Double>>()
        for (c in cand) {
            val a = lines[c.i]
            val b = lines[c.j]
            val w = 0.5 * (a.width + b.width)
            val wr = max(a.width, b.width) / min(a.width, b.width)
            val gap: Double
            val ov: Double
            val head: Double
            if (c.kind == Kind.STACKED) {
                gap = (b.v0 - a.v1) / w
                ov = (min(a.u1, b.u1) - max(a.u0, b.u0)) / min(a.width, b.width)
                head = abs(b.u0 - a.u0) / w
            } else {
                gap = (b.u0 - a.u1) / w
                ov = (min(a.v1, b.v1) - max(a.v0, b.v0)) / max(1.0, min(a.v1 - a.v0, b.v1 - b.v0))
                head = abs(b.v0 - a.v0) / w
            }

            val sameBox = a.textBox != null && a.textBox == b.textBox &&
                a.balloon != null && a.balloon == b.balloon &&
                !a.junk && !b.junk
            if (wr > 2.0 && max(a.relative, b.relative) > 2.0 && !sameBox) continue

            val rankI = if (c.kind == Kind.NEXT) gap - outGap[c.i] else 0.0
            val rankJ = if (c.kind == Kind.NEXT) gap - inGap[c.j] else 0.0
            val regionsDiffer = a.regions.isNotEmpty() && b.regions.isNotEmpty() &&
                a.regions.none { b.regions.contains(it) }
            val pairKey = IndexPair(c.i, c.j)
            val isFallback = fallback.contains(pairKey)
            val junkCount = (if (a.junk) 1 else 0) + (if (b.junk) 1 else 0)
            val sameText = a.textBox != null && a.textBox == b.textBox
            val stackedPiece = c.kind == Kind.STACKED && a.vertical && sameText && junkCount == 0

            val ratio = model?.pitchRatio
            if (ratio != null && c.kind == Kind.NEXT && !a.vertical &&
                min(a.cjk, b.cjk) >= 0.5 && min(a.letters, b.letters) >= 2 &&
                max(a.pitch, b.pitch) > ratio * min(a.pitch, b.pitch)
            ) {
                continue
            }

            var core = stackedPiece || (isFallback && gap < 0.6 && (a.vertical || head < 0.15))
            core = core || (c.kind == Kind.OVERLAP && junkCount == 0 && wr < 2.0 && ov >= 0.8 && !regionsDiffer)
            core = core || (c.kind != Kind.STACKED && junkCount == 1 && ov >= 0.8 && gap < 0.5 && wr < 1.3)
            core = core || (sameBox && c.kind != Kind.STACKED && ov >= 0.9 && gap < 0.45)

            val eligible = c.kind != Kind.NEXT || min(rankI, rankJ) <= 0.3 || isFallback
            var p = 1.0
            var resolved = isFallback
            if (model != null) {
                val x = doubleArrayOf(
                    (if (c.kind == Kind.OVERLAP) max(0.0, gap) else gap) * w / median,
                    head,
                    if (sameText) 1.0 else 0.0,
                    if (a.balloon != null && a.balloon == b.balloon) 1.0 else 0.0,
                    if (a.ends) 1.0 else 0.0,
                    min(a.cjk, b.cjk),
                    max(a.relative, b.relative),
                )
                var z = model.bias
                for (k in x.indices) {
                    z += (x[k] - model.mean[k]) / model.scale[k] * model.weights[k]
                }
                p = 1.0 / (1.0 + exp(-z))
                resolved = p >= model.joinAbove || (p > model.cutBelow && isFallback)
            }
            if (core || (eligible && resolved)) {
                joins.add(pairKey to p)
            }
        }

        val parent = IntArray(lines.size) { it }
        fun find(idx: Int): Int {
            var cur = idx
            while (parent[cur] != cur) {
                parent[cur] = parent[parent[cur]]
                cur = parent[cur]
            }
            return cur
        }

        val strongest = HashMap<Int, Pair<Double, IndexPair>>()
        for ((pair, p) in joins) {
            val ja = lines[pair.i].junk
            val jb = lines[pair.j].junk
            if (ja && jb) continue
            if (ja || jb) {
                val k = if (ja) pair.i else pair.j
                val cur = strongest[k]
                if (cur == null || p > cur.first) strongest[k] = p to pair
            } else {
                val x = find(pair.i)
                val y = find(pair.j)
                if (x != y) parent[y] = x
            }
        }
        for (pair in strongest.values.map { it.second } + bridges(lines)) {
            val x = find(pair.i)
            val y = find(pair.j)
            if (x != y) parent[y] = x
        }
        return IntArray(lines.size) { find(it) }
    }

    private fun bridges(lines: List<Line>): List<IndexPair> {
        val out = ArrayList<IndexPair>()
        for (i in lines.indices) {
            val a = lines[i]
            if (!a.vertical || a.junk || a.textBox == null) continue
            for (j in lines.indices) {
                if (j == i) continue
                val b = lines[j]
                if (!b.vertical || b.junk || b.textBox != a.textBox) continue
                val w = 0.5 * (a.width + b.width)
                if (b.u0 - a.u1 <= 0.5 * w ||
                    min(a.v1, b.v1) - max(a.v0, b.v0) < 0.3 * min(a.v1 - a.v0, b.v1 - b.v0)
                ) {
                    continue
                }
                val rows = lines.indices.filter { m ->
                    val r = lines[m]
                    val across = -0.5 * (r.v0 + r.v1)
                    val along = 0.5 * (r.u0 + r.u1)
                    !r.vertical && r.textBox == a.textBox &&
                        a.u1 < across && across < b.u0 &&
                        max(a.v0, b.v0) - w < along && along < min(a.v1, b.v1) + w
                }
                if (rows.size >= 2) {
                    out.add(IndexPair(i, j))
                    for (rIdx in rows) out.add(IndexPair(i, rIdx))
                }
            }
        }
        for (m in lines.indices) {
            val r = lines[m]
            if (r.vertical || r.junk) continue
            val heads = lines.indices.filter { k ->
                val c = lines[k]
                if (!c.vertical || c.junk) return@filter false
                val ratio = c.width / r.width
                if (ratio <= 0.7 || ratio >= 1.4) return@filter false
                val x0 = -c.u1
                val x1 = -c.u0
                min(r.v1, x1) - max(r.v0, x0) > 0.3 * c.width && abs(c.v0 - r.u1) < c.width / 3.0
            }
            if (heads.size < 2) continue
            for (hIdx in heads) out.add(IndexPair(hIdx, m))
            for (k in lines.indices) {
                if (k == m || lines[k].vertical) continue
                val d = lines[k]
                val area = (min(r.u1, d.u1) - max(r.u0, d.u0)) * (min(r.v1, d.v1) - max(r.v0, d.v0))
                if (min(r.u1, d.u1) > max(r.u0, d.u0) &&
                    min(r.v1, d.v1) > max(r.v0, d.v0) &&
                    area > 0.6 * (r.u1 - r.u0) * (r.v1 - r.v0)
                ) {
                    out.add(IndexPair(m, k))
                }
            }
        }
        return out
    }

    private data class Vec2(val x: Double, val y: Double)

    private fun unit(v: Vec2): Vec2? {
        val len = hypot(v.x, v.y)
        return if (len > 0.0 && len.isFinite()) Vec2(v.x / len, v.y / len) else null
    }

    private fun axis(input: Input): Vec2 {
        val p = input.polygon
        val vertical = input.vertical
        var res: Vec2? = null
        if (p.size == 4) {
            res = if (vertical) {
                unit(
                    Vec2(
                        (p[3].x + p[2].x - p[0].x - p[1].x).toDouble(),
                        (p[3].y + p[2].y - p[0].y - p[1].y).toDouble(),
                    ),
                )
            } else {
                unit(
                    Vec2(
                        (p[1].x + p[2].x - p[0].x - p[3].x).toDouble(),
                        (p[1].y + p[2].y - p[0].y - p[3].y).toDouble(),
                    ),
                )
            }
        }
        var v = res ?: if (vertical) Vec2(0.0, 1.0) else Vec2(1.0, 0.0)
        if ((if (vertical) v.y else v.x) < 0.0) v = Vec2(-v.x, -v.y)
        return v
    }

    private class ProjectionIntervals(
        val along: DoubleArray,
        val cross: DoubleArray,
        val crossAxis: Vec2,
    )

    private fun intervals(points: List<Pt>, along: Vec2, vertical: Boolean): ProjectionIntervals {
        val crossAxis = if (vertical) Vec2(along.y, -along.x) else Vec2(-along.y, along.x)
        var start = Double.POSITIVE_INFINITY
        var end = Double.NEGATIVE_INFINITY
        var low = Double.POSITIVE_INFINITY
        var high = Double.NEGATIVE_INFINITY
        for (p in points) {
            val px = p.x.toDouble()
            val py = p.y.toDouble()
            val a = px * along.x + py * along.y
            val c = px * crossAxis.x + py * crossAxis.y
            if (a < start) start = a
            if (a > end) end = a
            if (c < low) low = c
            if (c > high) high = c
        }
        return ProjectionIntervals(doubleArrayOf(start, end), doubleArrayOf(low, high), crossAxis)
    }

    private fun assemble(members: List<Int>, inputs: List<Input>): Group {
        val columns = members.count { inputs[it].vertical }
        val vertical = if (2 * columns == members.size) {
            inputs[members[0]].vertical
        } else {
            2 * columns > members.size
        }
        val aligned = members.filter { inputs[it].vertical == vertical }
        var sumX = 0.0
        var sumY = 0.0
        for (idx in aligned) {
            val a = axis(inputs[idx])
            sumX += a.x
            sumY += a.y
        }
        val direction = unit(Vec2(sumX, sumY))?.takeIf { it.x.isFinite() && it.y.isFinite() }
            ?: if (vertical) Vec2(0.0, 1.0) else Vec2(1.0, 0.0)

        val proj = intervals(members.flatMap { inputs[it].polygon }, direction, vertical)
        val a = proj.along
        val c = proj.cross
        val cross = proj.crossAxis

        val legacyOrder = members.sortedWith { m0, m1 ->
            val x = AidokuRect.fromPoints(inputs[m0].polygon)
            val y = AidokuRect.fromPoints(inputs[m1].polygon)
            val xa = if (vertical) -x.midX else x.midY
            val ya = if (vertical) -y.midX else y.midY
            if (xa != ya) {
                xa.compareTo(ya)
            } else {
                val xb = if (vertical) x.minY else x.minX
                val yb = if (vertical) y.minY else y.minX
                if (xb == yb) m0.compareTo(m1) else xb.compareTo(yb)
            }
        }

        val corners = if (vertical) {
            arrayOf(a[0] to c[0], a[0] to c[1], a[1] to c[1], a[1] to c[0])
        } else {
            arrayOf(a[0] to c[0], a[1] to c[0], a[1] to c[1], a[0] to c[1])
        }
        val polygon = if (members.size == 1) {
            inputs[members[0]].polygon
        } else {
            corners.map { (ca, cc) ->
                Pt(
                    (ca * direction.x + cc * cross.x).toFloat(),
                    (ca * direction.y + cc * cross.y).toFloat(),
                )
            }
        }

        var readingOrder = legacyOrder
        if (vertical && members.size > 1) {
            val projections = members.map { intervals(inputs[it].polygon, direction, true) }
            val indexByMember = HashMap<Int, Int>(members.size * 2)
            members.forEachIndexed { offset, elem -> indexByMember[elem] = offset }
            val orderedLocal = orderColumnRuns(
                legacy = legacyOrder.map { indexByMember[it]!! },
                along = projections.map { it.along },
                cross = projections.map { it.cross },
            )
            readingOrder = orderedLocal.map { members[it] }
        }
        return Group(
            members = members,
            readingOrder = readingOrder,
            polygon = polygon,
            vertical = vertical,
        )
    }

    private fun commonColumn(i: Int, j: Int, cross: List<DoubleArray>): Boolean {
        val shared = min(cross[i][1], cross[j][1]) - max(cross[i][0], cross[j][0])
        val narrow = min(cross[i][1] - cross[i][0], cross[j][1] - cross[j][0])
        return shared >= 0.5 * narrow
    }

    private fun orderedDisjoint(indices: List<Int>, along: List<DoubleArray>): List<Int>? {
        val sorted = indices.sortedWith { a, b ->
            if (along[a][0] == along[b][0]) a.compareTo(b) else along[a][0].compareTo(along[b][0])
        }
        for (k in 0 until sorted.size - 1) {
            val i = sorted[k]
            val j = sorted[k + 1]
            val overlap = along[i][1] - along[j][0]
            val limit = 0.5 * min(along[i][1] - along[i][0], along[j][1] - along[j][0])
            if (overlap > limit) return null
        }
        return sorted
    }

    private fun orderColumnRuns(
        legacy: List<Int>,
        along: List<DoubleArray>,
        cross: List<DoubleArray>,
    ): List<Int> {
        val parents = IntArray(legacy.size) { it }
        fun root(i: Int): Int {
            var node = i
            while (parents[node] != node) {
                parents[node] = parents[parents[node]]
                node = parents[node]
            }
            return node
        }
        for (i in parents.indices) {
            for (j in i + 1 until parents.size) {
                if (commonColumn(i, j, cross)) {
                    parents[root(j)] = root(i)
                }
            }
        }
        val lane = IntArray(parents.size) { root(it) }
        val order = legacy.toMutableList()
        var start = 0
        while (start < legacy.size) {
            val id = lane[legacy[start]]
            var end = start + 1
            while (end < legacy.size && lane[legacy[end]] == id) end++
            if (end - start > 1) {
                val sorted = orderedDisjoint(legacy.subList(start, end), along)
                if (sorted != null) {
                    for (offset in sorted.indices) {
                        order[start + offset] = sorted[offset]
                    }
                }
            }
            start = end
        }
        return order
    }

    internal data class RubyCrop(val rail: Int, val host: Int, val crop: AidokuRect)
    private data class RubyAxes(val u0: Double, val u1: Double, val v0: Double, val v1: Double)

    private fun isKanji(cp: Int): Boolean = cp in 0x3400..0x9FFF || cp in 0xF900..0xFAFF

    private fun rubyAxes(r: AidokuRect, vertical: Boolean): RubyAxes =
        if (vertical) RubyAxes(r.minX, r.maxX, r.minY, r.maxY) else RubyAxes(-r.maxY, -r.minY, r.minX, r.maxX)

    private fun nonWhitespaceClusters(text: String): List<String> =
        textClusters(text).filter { !it.isBlank() }

    internal fun nonWhitespaceScalarCount(text: String): Int {
        var count = 0
        var idx = 0
        while (idx < text.length) {
            val cp = text.codePointAt(idx)
            if (!Character.isWhitespace(cp)) count++
            idx += Character.charCount(cp)
        }
        return count
    }

    internal fun rubyHint(
        rail: Input,
        host: Input,
        reading: String? = null,
        spanStart: Double? = null,
        spanEnd: Double? = null,
    ): String? {
        val c = rubyAxes(AidokuRect.fromPoints(rail.polygon), vertical = host.vertical)
        val h = rubyAxes(AidokuRect.fromPoints(host.polygon), vertical = host.vertical)
        val v0 = spanStart ?: c.v0
        val v1 = spanEnd ?: c.v1
        val characters = nonWhitespaceClusters(host.source)
        if (characters.isEmpty() || h.v1 <= h.v0) return null
        val pitch = (h.v1 - h.v0) / characters.size.toDouble()
        val overlapped = ArrayList<String>()
        for (k in characters.indices) {
            val top = h.v0 + k.toDouble() * pitch
            if (min(top + pitch, v1) - max(top, v0) >= min(pitch, v1 - v0) / 4.0) {
                overlapped.add(characters[k])
            }
        }
        var first = 0
        while (first < overlapped.size && !anyCodePointMatches(overlapped[first], ::isKanji)) first++
        var last = overlapped.size - 1
        while (last >= first && !anyCodePointMatches(overlapped[last], ::isKanji)) last--
        if (first > last) return null
        val base = overlapped.subList(first, last + 1).joinToString("")
        return "$base=${reading ?: rail.source}"
    }

    internal fun rubyCrops(inputs: List<Input>): List<RubyCrop> {
        val rails = rubyRails(inputs)
        if (rails.isEmpty()) return emptyList()
        val crops = ArrayList<RubyCrop>()
        for (i in rails.keys.sorted()) {
            val host = rails.getValue(i)
            if (!inputs[host].vertical) continue
            val c = AidokuRect.fromPoints(inputs[i].polygon)
            val h = AidokuRect.fromPoints(inputs[host].polygon)
            val characters = nonWhitespaceClusters(inputs[host].source)
            if (characters.isEmpty() || h.height <= 0.0) continue
            val pitch = h.height / characters.size.toDouble()
            fun cells(r: AidokuRect): List<Int> {
                val out = ArrayList<Int>()
                for (k in characters.indices) {
                    val top = h.minY + k.toDouble() * pitch
                    if (min(top + pitch, r.maxY) - max(top, r.minY) >= min(pitch, r.height) / 4.0) {
                        out.add(k)
                    }
                }
                return out
            }
            val isKanjiArr = BooleanArray(characters.size) { k -> anyCodePointMatches(characters[k], ::isKanji) }
            val taken = HashSet<Int>()
            for ((otherRail, otherHost) in rails) {
                if (otherRail != i && otherHost == host) {
                    taken.addAll(cells(AidokuRect.fromPoints(inputs[otherRail].polygon)))
                }
            }
            val own = cells(c).filter { isKanjiArr[it] && it !in taken }
            if (own.isEmpty()) continue
            var first = own.min()
            var last = own.max()
            while (first > 0 && isKanjiArr[first - 1] && (first - 1) !in taken) first--
            while (last + 1 < characters.size && isKanjiArr[last + 1] && (last + 1) !in taken) last++
            val top = min(c.minY, h.minY + (first.toDouble() - 0.25) * pitch)
            val bottom = max(c.maxY, h.minY + (last.toDouble() + 1.25) * pitch)
            crops.add(RubyCrop(rail = i, host = host, crop = AidokuRect(c.minX, top, c.maxX, bottom)))
        }
        return crops
    }

    internal fun rubyRails(inputs: List<Input>): Map<Int, Int> {
        val boxes = inputs.map { AidokuRect.fromPoints(it.polygon) }
        val rails = HashMap<Int, Int>()
        for (i in inputs.indices) {
            val rail = inputs[i]
            val vertical = rail.vertical
            val c = rubyAxes(boxes[i], vertical = vertical)
            val railWidth = c.u1 - c.u0
            if (c.v1 - c.v0 <= railWidth || rail.source.isEmpty()) continue
            if (!allCodePointsMatch(rail.source, AidokuParagraphGrouping::isRubyKana)) continue
            val railChars = nonWhitespaceScalarCount(rail.source)
            if (railChars == 0) continue

            val hosts = inputs.indices.filter { j ->
                val h = rubyAxes(boxes[j], vertical = vertical)
                val size = h.u1 - h.u0
                val gap = c.u0 - h.u1
                j != i && inputs[j].vertical == vertical && h.v1 - h.v0 > size && railWidth * 1.5 <= size &&
                    anyCodePointMatches(inputs[j].source, ::isKanji) &&
                    gap >= -size / 4.0 && gap <= size / 2.0 &&
                    c.v0 >= h.v0 - size / 4.0 && c.v1 <= h.v1 + size / 4.0
            }
            if (hosts.size != 1) continue
            val host = hosts[0]
            val hAxes = rubyAxes(boxes[host], vertical = vertical)
            val hostCharacters = nonWhitespaceClusters(inputs[host].source).size
            if ((c.v1 - c.v0) / railChars.toDouble() >
                0.8 * (hAxes.v1 - hAxes.v0) / max(1, hostCharacters).toDouble()
            ) {
                continue
            }
            val continues = inputs.indices.any { j ->
                val p = rubyAxes(boxes[j], vertical = vertical)
                val across = p.u1 - p.u0
                val glyph = min(railWidth, across)
                val gap = max(c.v0, p.v0) - min(c.v1, p.v1)
                j != i && j != host && inputs[j].vertical == vertical &&
                    max(railWidth, across) >= (hAxes.u1 - hAxes.u0) * 0.75 &&
                    max(railWidth, across) <= glyph * 1.8 &&
                    abs((c.u0 + c.u1) / 2.0 - (p.u0 + p.u1) / 2.0) <= glyph / 2.0 &&
                    gap >= -min(c.v1 - c.v0, p.v1 - p.v0) / 4.0 && gap <= glyph * 0.75
            }
            if (!continues) rails[i] = host
        }
        return rails
    }

    internal fun isRubyKana(cp: Int): Boolean =
        cp in 0x3041..0x3096 ||
            cp in 0x3099..0x30A0 ||
            cp in 0x30A1..0x30FF ||
            cp in 0xFF66..0xFF9D

    internal inline fun allCodePointsMatch(text: String, predicate: (Int) -> Boolean): Boolean {
        var idx = 0
        while (idx < text.length) {
            val cp = text.codePointAt(idx)
            if (!predicate(cp)) return false
            idx += Character.charCount(cp)
        }
        return text.isNotEmpty()
    }

    internal inline fun anyCodePointMatches(text: String, predicate: (Int) -> Boolean): Boolean {
        var idx = 0
        while (idx < text.length) {
            val cp = text.codePointAt(idx)
            if (predicate(cp)) return true
            idx += Character.charCount(cp)
        }
        return false
    }
}

internal object AidokuPanelOrder {
    data class Input(
        val rect: AidokuRect,
        val isVertical: Boolean,
    )

    private data class Area(val x0: Int, val y0: Int, val x1: Int, val y1: Int)

    fun rightToLeftRanks(
        pixels: ByteArray,
        width: Int,
        height: Int,
        inputs: List<Input>,
    ): List<Int> {
        val unchanged = inputs.indices.toList()
        if (width !in 1..768 || height !in 1..768 ||
            pixels.size != width * height ||
            inputs.size !in 2..512 ||
            !inputs.all { inp ->
                !inp.rect.isEmpty && inp.rect.isFinite &&
                    inp.rect.minX >= 0.0 && inp.rect.minY >= 0.0 &&
                    inp.rect.maxX <= 1.0 && inp.rect.maxY <= 1.0
            }
        ) {
            return unchanged
        }

        val boxes = inputs.map { inp ->
            AidokuRect.fromXYWH(
                inp.rect.minX * width.toDouble(),
                inp.rect.minY * height.toDouble(),
                inp.rect.width * width.toDouble(),
                inp.rect.height * height.toDouble(),
            )
        }
        val leaves = ArrayList<List<Int>>()

        fun split(area: Area, ids: List<Int>, depth: Int) {
            if (ids.size < 2 || depth >= 5) {
                leaves.add(ids)
                return
            }
            for (horizontal in booleanArrayOf(true, false)) {
                val count = if (horizontal) area.y1 - area.y0 else area.x1 - area.x0
                val span = if (horizontal) area.x1 - area.x0 else area.y1 - area.y0
                if (count <= 0 || span <= 0) continue

                val whiteCounts = IntArray(count)
                val blackCounts = IntArray(count)
                for (y in area.y0 until area.y1) {
                    val rowOff = y * width
                    if (horizontal) {
                        var wc = 0
                        var bc = 0
                        for (x in area.x0 until area.x1) {
                            val v = pixels[rowOff + x].toInt() and 0xFF
                            if (v >= 245) wc++
                            if (v <= 100) bc++
                        }
                        whiteCounts[y - area.y0] = wc
                        blackCounts[y - area.y0] = bc
                    } else {
                        for (x in area.x0 until area.x1) {
                            val v = pixels[rowOff + x].toInt() and 0xFF
                            val col = x - area.x0
                            if (v >= 245) whiteCounts[col]++
                            if (v <= 100) blackCounts[col]++
                        }
                    }
                }

                val bright = BooleanArray(count)
                val dark = DoubleArray(count)
                val whiteFraction = DoubleArray(count)
                val spanD = span.toDouble()
                for (pos in 0 until count) {
                    val wf = whiteCounts[pos].toDouble() / spanD
                    whiteFraction[pos] = wf
                    bright[pos] = wf >= 0.997
                    dark[pos] = blackCounts[pos].toDouble() / spanD
                }

                val bands = ArrayList<Pair<Int, Int>>()
                var start: Int? = null
                for (pos in 0..count) {
                    if (pos < count && bright[pos]) {
                        if (start == null) start = pos
                    } else if (start != null) {
                        if (pos - start >= 2) bands.add(start to pos)
                        start = null
                    }
                }
                bands.sortWith { a, b ->
                    val da = a.second - a.first
                    val db = b.second - b.first
                    if (da == db) a.first.compareTo(b.first) else db.compareTo(da)
                }

                var narrowStart: Int? = null
                for (pos in 0..count) {
                    if (pos < count && whiteFraction[pos] >= 0.99) {
                        if (narrowStart == null) narrowStart = pos
                    } else if (narrowStart != null) {
                        val widthPx = pos - narrowStart
                        if (widthPx in 1..3) {
                            var beforeMax = 0.0
                            for (i in max(0, narrowStart - 5) until narrowStart) {
                                if (dark[i] > beforeMax) beforeMax = dark[i]
                            }
                            var afterMax = 0.0
                            for (i in pos until min(count, pos + 5)) {
                                if (dark[i] > afterMax) afterMax = dark[i]
                            }
                            if (min(beforeMax, afterMax) >= 0.8) {
                                bands.add(narrowStart to pos)
                            }
                        }
                        narrowStart = null
                    }
                }

                for ((lo, hi) in bands) {
                    var beforeBoundary = 0.0
                    for (i in max(0, lo - 5) until lo) {
                        if (dark[i] > beforeBoundary) beforeBoundary = dark[i]
                    }
                    var afterBoundary = 0.0
                    for (i in hi until min(count, hi + 5)) {
                        if (dark[i] > afterBoundary) afterBoundary = dark[i]
                    }
                    if (max(beforeBoundary, afterBoundary) < 0.8) continue

                    val cut = (lo + hi) / 2 + if (horizontal) area.y0 else area.x0
                    val cutD = cut.toDouble()
                    val before = ids.filter { (if (horizontal) boxes[it].maxY else boxes[it].maxX) < cutD }
                    val after = ids.filter { (if (horizontal) boxes[it].minY else boxes[it].minX) > cutD }
                    if (before.isEmpty() || after.isEmpty() || before.size + after.size != ids.size) continue

                    if (horizontal) {
                        split(Area(area.x0, area.y0, area.x1, cut), before, depth + 1)
                        split(Area(area.x0, cut, area.x1, area.y1), after, depth + 1)
                    } else {
                        split(Area(cut, area.y0, area.x1, area.y1), after, depth + 1)
                        split(Area(area.x0, area.y0, cut, area.y1), before, depth + 1)
                    }
                    return
                }
            }
            leaves.add(ids)
        }

        split(Area(0, 0, width, height), unchanged, 0)
        if (leaves.size < 2) return unchanged

        val order = leaves.flatMap { ids ->
            if (ids.size < 2) return@flatMap ids
            val topToBottom = ids.sortedBy { boxes[it].minY }
            val vBands = ArrayList<MutableList<Int>>()
            var bottom = Double.NEGATIVE_INFINITY
            for (id in topToBottom) {
                if (vBands.isEmpty() || boxes[id].minY > bottom) {
                    vBands.add(mutableListOf(id))
                    bottom = boxes[id].maxY
                } else {
                    vBands.last().add(id)
                    bottom = max(bottom, boxes[id].maxY)
                }
            }
            val ordered = ids.toMutableList()
            for (band in vBands) {
                if (band.size < 2 || !band.all { inputs[it].isVertical }) continue
                val bandSet = band.toHashSet()
                val slots = ids.indices.filter { bandSet.contains(ids[it]) }
                val commonTop = band.maxOf { boxes[it].minY }
                val commonBottom = band.minOf { boxes[it].maxY }
                val maxHeight = band.maxOf { boxes[it].height }
                if (commonBottom - commonTop < maxHeight * 0.25) continue
                val leftToRight = band.sortedBy { boxes[it].minX }
                var disjoint = true
                for (k in 0 until leftToRight.size - 1) {
                    if (boxes[leftToRight[k]].maxX > boxes[leftToRight[k + 1]].minX) {
                        disjoint = false
                        break
                    }
                }
                if (!disjoint) continue
                val rtl = leftToRight.asReversed()
                for (k in slots.indices) {
                    ordered[slots[k]] = rtl[k]
                }
            }
            ordered
        }

        val ranks = IntArray(inputs.size)
        for (rank in order.indices) {
            ranks[order[rank]] = rank
        }
        return ranks.toList()
    }
}
