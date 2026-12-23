package li.joye.yakuyomi.engine

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.graphics.Typeface
import android.os.Build
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sqrt

/** Read-only ARGB pixel source for S10 contrast / busy-ground sampling. */
internal interface AidokuPixelSource {
    val width: Int
    val height: Int
    fun readArgb(x0: Int, y0: Int, w: Int, h: Int): IntArray
}

/** Reads white-composited RGB via [AnalysisRgb.readWhitePixels] without mutating transparent pixels. */
internal class BitmapAidokuPixelSource(private val bitmap: Bitmap) : AidokuPixelSource {
    override val width: Int get() = bitmap.width
    override val height: Int get() = bitmap.height

    override fun readArgb(x0: Int, y0: Int, w: Int, h: Int): IntArray {
        val out = IntArray(w * h)
        AnalysisRgb.readWhitePixels(bitmap, out, 0, w, x0, y0, w, h)
        return out
    }
}

internal class ArrayAidokuPixelSource(
    override val width: Int,
    override val height: Int,
    private val pixels: IntArray,
) : AidokuPixelSource {
    init {
        require(width > 0 && height > 0 && pixels.size == width * height) {
            "Invalid ArrayAidokuPixelSource ${width}x$height size=${pixels.size}"
        }
    }

    override fun readArgb(x0: Int, y0: Int, w: Int, h: Int): IntArray {
        val out = IntArray(w * h)
        for (dy in 0 until h) {
            System.arraycopy(pixels, (y0 + dy) * width + x0, out, dy * w, w)
        }
        return out
    }
}

/**
 * Port of Aidoku V2 Stage S10 (`PipelinePainter.swift`):
 * - Pre-draw background sampling (5x5 grid + busy detector on restored background)
 * - WCAG contrast-enforced fill/outline legibility (`houseOutline`, `blendedOutline`, `largeHalo`)
 * - 1.5x painted outline width (`strokeWidth = paintedOutline * 2` round-join stroke before fill)
 * - Vertical presentation forms (`34` mappings + `"..." -> "…"`)
 * - Preserves `background.density` and unmasked original alpha on the output bitmap
 * - Protected-pixel overlap check with 1 layout retry using `fixedObstacles`
 */
internal object AidokuPainter {
    const val MIXED_SHARE = 0.1
    const val LARGE_HALO = 75.0
    const val LARGE_HALO_EM = 0.08
    const val CAMOUFLAGED_HALO = 40.0
    const val CAMOUFLAGED = 1.4
    const val HOUSE_HALO_EM = 0.12
    const val BLENDED_OUTLINE = 2.4
    const val OUTLINE_SCALE = 1.5
    const val BUSY_BAND = 0.5
    const val BUSY_EDGE = 0.13
    const val BUSY_SPREAD = 65.0

    private val VERTICAL_FORM: Map<Char, Char> = mapOf(
        '…' to '︙', '‥' to '︰',
        '「' to '﹁', '」' to '﹂',
        '『' to '﹃', '』' to '﹄',
        '“' to '﹁', '”' to '﹂',
        '‘' to '﹃', '’' to '﹄',
        '(' to '︵', ')' to '︶',
        '（' to '︵', '）' to '︶',
        '[' to '﹇', ']' to '﹈',
        '【' to '︻', '】' to '︼',
        '〈' to '︿', '〉' to '﹀',
        '《' to '︽', '》' to '︾',
        '—' to '︱', '―' to '︱', '─' to '︱', 'ー' to '︱',
        ',' to '︐', '、' to '︑',
        '。' to '︒', '.' to '︒',
        ':' to '︓', ';' to '︔',
        '~' to '≀', '～' to '≀',
    )

    data class PaintSpec(
        val fill: AidokuRGB,
        val stroke: AidokuRGB?,
        val strokeWidth: Double,
        val reach: Double = 2.0 + strokeWidth,
    )

    data class LegibleStyle(
        val fill: AidokuRGB,
        val stroke: AidokuRGB?,
        val strokeWidth: Double,
    )

    private data class Job(
        val item: AidokuPlacedText,
        val block: AidokuBlock,
        val bold: Boolean,
        val clip: AidokuRect,
        val paint: PaintSpec,
    )

    /** Paint placed translations onto a copy of [background], retrying layout once if protected pixels change. */
    fun paintWithProtection(
        background: Bitmap,
        blocks: List<AidokuBlock>,
        placed: List<AidokuPlacedText>,
        protectedBounds: List<PixelBounds>,
        measurer: AidokuTextMeasurer,
        baseTypeface: Typeface? = null,
        tuning: AidokuLayoutTuning = AidokuLayoutTuning(),
        renderConfig: RenderConfig? = null,
        artRgbSource: AidokuRgbSource? = null,
    ): Pair<Bitmap, List<AidokuPlacedText>> {
        val first = paint(background, blocks, placed, measurer, baseTypeface, tuning, renderConfig)
        if (protectedBounds.isEmpty()) return first to placed
        return try {
            checkProtectedPixels(background, first, protectedBounds)
            first to placed
        } catch (_: ProtectedPixelOverlap) {
            first.recycle()
            val byId = blocks.associateBy { it.id }
            val borderEnabled = renderConfig?.fontBorder != false
            val maxHaloEm = maxOf(HOUSE_HALO_EM, LARGE_HALO_EM, 0.1)
            val maxReach = placed.mapNotNull { item ->
                val block = byId[item.blockID] ?: return@mapNotNull null
                val stroke = AidokuLayout.strokeWidth(block, item.fontPixels, renderConfig)
                val halo = maxOf(stroke, maxOf(2.0, item.fontPixels * maxHaloEm))
                val painted = if (borderEnabled) halo * OUTLINE_SCALE else 0.0
                2.0 + painted
            }.maxOrNull() ?: 2.0
            val fixed = protectedBounds.map {
                AidokuRect(
                    it.left.toDouble() - maxReach,
                    it.top.toDouble() - maxReach,
                    it.right.toDouble() + maxReach,
                    it.bottom.toDouble() + maxReach,
                )
            }
            val retriedPlaced = if (artRgbSource != null) {
                AidokuLayout.place(
                    blocks = blocks,
                    pageWidth = background.width.toDouble(),
                    pageHeight = background.height.toDouble(),
                    measurer = measurer,
                    rgbSource = artRgbSource,
                    tuning = tuning,
                    renderConfig = renderConfig,
                    fixedObstacles = fixed,
                )
            } else {
                AnalysisRgb.acquire(background).use { rgb ->
                    AidokuLayout.place(
                        blocks = blocks,
                        pageWidth = background.width.toDouble(),
                        pageHeight = background.height.toDouble(),
                        measurer = measurer,
                        rgbSource = AidokuBitmapRgbSource(rgb.bitmap),
                        tuning = tuning,
                        renderConfig = renderConfig,
                        fixedObstacles = fixed,
                    )
                }
            }
            val second = paint(background, blocks, retriedPlaced, measurer, baseTypeface, tuning, renderConfig)
            try {
                checkProtectedPixels(background, second, protectedBounds)
                second to retriedPlaced
            } catch (err: ProtectedPixelOverlap) {
                second.recycle()
                throw err
            }
        }
    }

    /** Paint placed translations over a mutable copy of [background], preserving density and unmasked alpha. */
    fun paint(
        background: Bitmap,
        blocks: List<AidokuBlock>,
        placed: List<AidokuPlacedText>,
        measurer: AidokuTextMeasurer,
        baseTypeface: Typeface? = null,
        tuning: AidokuLayoutTuning = AidokuLayoutTuning(),
        renderConfig: RenderConfig? = null,
    ): Bitmap {
        val out = background.copy(Bitmap.Config.ARGB_8888, true)
        out.density = background.density
        if (placed.isEmpty() || background.width <= 0 || background.height <= 0) return out
        try {
            val canvas = Canvas(out)
            canvas.density = Bitmap.DENSITY_NONE
            val page = AidokuRect.fromXYWH(0.0, 0.0, background.width.toDouble(), background.height.toDouble())
            val pixelSource = BitmapAidokuPixelSource(background)
            val byId = blocks.associateBy { it.id }
            val house = houseOutline(blocks)
            val metrics = measurer.metrics()
            val frames = placed.map { it.frame }
            val mono = renderConfig?.colorMode == "mono"
            val borderEnabled = renderConfig?.fontBorder != false

            // Sample every job before any text is drawn, matching Aidoku's restored-background sampling.
            val jobs = placed.mapNotNull { item ->
                if (!item.fontPixels.isFinite() || item.fontPixels <= 0.0) return@mapNotNull null
                val block = byId[item.blockID] ?: return@mapNotNull null
                val style = legibleStyleFor(item, block, pixelSource, house, frames, tuning, renderConfig)
                val painted = toPaintSpec(style, mono, borderEnabled, item.fontPixels)
                val clip = item.bounds.insetBy(-painted.reach, -painted.reach).intersectOrEmpty(page)
                Job(item, block, AidokuLayout.isBold(block), clip, painted)
            }

            val regularTf = baseTypeface ?: Typeface.DEFAULT
            val boldTf = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
                Typeface.create(regularTf, 800, false)
            } else {
                Typeface.create(regularTf, Typeface.BOLD)
            }
            val fillPaint = Paint().apply {
                style = Paint.Style.FILL
                isAntiAlias = true
                isSubpixelText = true
                isLinearText = true
            }
            val strokePaint = Paint().apply {
                style = Paint.Style.STROKE
                strokeJoin = Paint.Join.ROUND
                strokeCap = Paint.Cap.ROUND
                isAntiAlias = true
                isSubpixelText = true
                isLinearText = true
            }

            for (job in jobs) {
                drawJob(job, metrics, measurer, canvas, fillPaint, strokePaint, regularTf, boldTf, renderConfig)
            }
            // Canvas.setDensity mutates the backing Bitmap's density, so restore the caller density afterward.
            out.density = background.density
            return out
        } catch (err: Throwable) {
            out.recycle()
            throw err
        }
    }

    /** Compute paint records over [source] without mutating pixels (pure-JVM testable). */
    fun records(
        source: AidokuPixelSource,
        blocks: List<AidokuBlock>,
        placed: List<AidokuPlacedText>,
        tuning: AidokuLayoutTuning = AidokuLayoutTuning(),
        renderConfig: RenderConfig? = null,
    ): List<AidokuPaintRecord> {
        if (placed.isEmpty()) return emptyList()
        val byId = blocks.associateBy { it.id }
        val house = houseOutline(blocks)
        val frames = placed.map { it.frame }
        return placed.mapNotNull { item ->
            if (!item.fontPixels.isFinite() || item.fontPixels <= 0.0) return@mapNotNull null
            val block = byId[item.blockID] ?: return@mapNotNull null
            val samples = sampledColours(source, item.frame)
            val background = median(samples)
            val isBusy = block.detectedBalloon == null &&
                AidokuLayout.strokeWidth(block, item.fontPixels, renderConfig) == 0.0 &&
                busy(source, item.frame, item.fontPixels, frames)
            val style = legibleStyle(block, item.fontPixels, background, samples, house, isBusy, tuning, renderConfig)
            AidokuPaintRecord(
                blockID = item.blockID,
                fill = style.fill,
                stroke = style.stroke,
                strokeWidth = style.strokeWidth,
                background = background,
            )
        }
    }

    fun luminance(rgb: AidokuRGB): Double {
        val lut = AidokuStyleEstimator.linearTable
        return 0.2126 * lut[rgb.r] + 0.7152 * lut[rgb.g] + 0.0722 * lut[rgb.b]
    }

    fun contrast(a: AidokuRGB, b: AidokuRGB): Double {
        val la = luminance(a)
        val lb = luminance(b)
        return (max(la, lb) + 0.05) / (min(la, lb) + 0.05)
    }

    fun legibleStyle(
        block: AidokuBlock,
        fontPixels: Double,
        background: AidokuRGB?,
        samples: List<AidokuRGB> = emptyList(),
        house: AidokuRGB? = null,
        busy: Boolean = false,
        tuning: AidokuLayoutTuning = AidokuLayoutTuning(),
        renderConfig: RenderConfig? = null,
    ): LegibleStyle {
        val plain = plainStyle(block, fontPixels, background, samples, house, tuning, renderConfig)
        if (!busy || plain.strokeWidth > 0.0 || background == null) return plain
        val text = block.style?.textColor ?: return plain
        return LegibleStyle(
            fill = plain.fill,
            stroke = outlineEdge(text, background),
            strokeWidth = max(2.0, fontPixels * LARGE_HALO_EM),
        )
    }

    private fun legibleStyleFor(
        item: AidokuPlacedText,
        block: AidokuBlock,
        source: AidokuPixelSource,
        house: AidokuRGB?,
        frames: List<AidokuRect>,
        tuning: AidokuLayoutTuning,
        renderConfig: RenderConfig?,
    ): LegibleStyle {
        val samples = sampledColours(source, item.frame)
        val background = median(samples)
        val isBusy = block.detectedBalloon == null &&
            AidokuLayout.strokeWidth(block, item.fontPixels, renderConfig) == 0.0 &&
            busy(source, item.frame, item.fontPixels, frames)
        return legibleStyle(block, item.fontPixels, background, samples, house, isBusy, tuning, renderConfig)
    }

    private fun toPaintSpec(
        style: LegibleStyle,
        mono: Boolean,
        borderEnabled: Boolean,
        fontPixels: Double,
    ): PaintSpec {
        val fill = if (mono) AidokuRGB.BLACK else style.fill
        val rawStroke = if (mono) AidokuRGB.WHITE else style.stroke
        val baseWidth = if (mono && style.strokeWidth <= 0.0) {
            max(2.0, fontPixels * 0.1)
        } else {
            style.strokeWidth
        }
        val stroke = if (borderEnabled) rawStroke else null
        val paintedWidth = if (borderEnabled && stroke != null) baseWidth * OUTLINE_SCALE else 0.0
        return PaintSpec(fill = fill, stroke = stroke, strokeWidth = paintedWidth, reach = 2.0 + paintedWidth)
    }

    private fun outlineEdge(text: AidokuRGB, background: AidokuRGB): AidokuRGB {
        fun score(edge: AidokuRGB): Double =
            0.85 * contrast(text, edge) + 0.15 * contrast(background, edge)
        return if (score(AidokuRGB.BLACK) >= score(AidokuRGB.WHITE)) AidokuRGB.BLACK else AidokuRGB.WHITE
    }

    private fun plainStyle(
        block: AidokuBlock,
        fontPixels: Double,
        background: AidokuRGB?,
        samples: List<AidokuRGB>,
        house: AidokuRGB?,
        tuning: AidokuLayoutTuning,
        renderConfig: RenderConfig?,
    ): LegibleStyle {
        val style = block.style
        val fill = style?.textColor ?: AidokuRGB.BLACK
        val stroke = if (style == null) AidokuRGB.WHITE else style.strokeColor
        val width = AidokuLayout.strokeWidth(block, fontPixels, renderConfig)
        val text = style?.textColor
        val outline = style?.strokeColor

        if (text != null && outline != null && width > 0.0 && contrast(outline, text) < BLENDED_OUTLINE) {
            val edge = listOfNotNull(house, AidokuRGB.BLACK).firstOrNull { contrast(it, text) >= BLENDED_OUTLINE }
                ?: AidokuRGB.WHITE
            return LegibleStyle(fill, edge, width)
        }
        if (background == null || text == null) return LegibleStyle(fill, stroke, width)

        var bg = background
        val mixed = contrast(text, bg) >= tuning.paintContrast
        if (mixed) {
            val low = samples.filter { contrast(text, it) < tuning.paintContrast }
            val least = if (fontPixels >= LARGE_HALO) 1.0 else MIXED_SHARE * samples.size.toDouble()
            if (low.isEmpty() || low.size.toDouble() < least) return LegibleStyle(fill, stroke, width)
            bg = median(low) ?: return LegibleStyle(fill, stroke, width)
        }
        if (outline != null && width > 0.0 && contrast(outline, text) >= tuning.paintOutlineKeep) {
            return LegibleStyle(fill, stroke, width)
        }
        val edge = outlineEdge(text, bg)
        if (house != null && contrast(house, edge) >= 3.0 && contrast(text, house) >= tuning.paintContrast) {
            return LegibleStyle(fill, house, max(width, fontPixels * HOUSE_HALO_EM))
        }
        val large = if (mixed) {
            fontPixels >= LARGE_HALO
        } else {
            fontPixels >= CAMOUFLAGED_HALO && contrast(text, bg) < CAMOUFLAGED
        }
        return LegibleStyle(fill, edge, max(width, if (large) fontPixels * LARGE_HALO_EM else 2.0))
    }

    /** Most common outline colour bucket on the page; ties go to the lower bucket key. */
    fun houseOutline(blocks: List<AidokuBlock>): AidokuRGB? {
        val counts = HashMap<Int, Pair<AidokuRGB, Int>>()
        for (block in blocks) {
            val style = block.style ?: continue
            val outline = style.strokeColor ?: continue
            if (style.strokeWidth <= 0.0) continue
            val key = ((outline.r / 32) shl 6) or ((outline.g / 32) shl 3) or (outline.b / 32)
            val prev = counts[key]
            counts[key] = (prev?.first ?: outline) to ((prev?.second ?: 0) + 1)
        }
        return counts.entries.maxWithOrNull(
            compareBy<Map.Entry<Int, Pair<AidokuRGB, Int>>> { it.value.second }.thenBy { -it.key },
        )?.value?.first
    }

    /** Per-channel upper median (`sorted[size / 2]`); null when empty. */
    fun median(samples: List<AidokuRGB>): AidokuRGB? {
        if (samples.isEmpty()) return null
        val n = samples.size
        val rs = IntArray(n) { samples[it].r }.also { it.sort() }
        val gs = IntArray(n) { samples[it].g }.also { it.sort() }
        val bs = IntArray(n) { samples[it].b }.also { it.sort() }
        val mid = n / 2
        return AidokuRGB(rs[mid], gs[mid], bs[mid])
    }

    fun sampledColours(source: AidokuPixelSource, frame: AidokuRect): List<AidokuRGB> {
        if (frame.width < 1.0 || frame.height < 1.0 || !frame.minX.isFinite() || !frame.minY.isFinite()) {
            return emptyList()
        }
        val xs = IntArray(25)
        val ys = IntArray(25)
        val count = ArrayList<Int>(25)
        var minX = Int.MAX_VALUE
        var minY = Int.MAX_VALUE
        var maxX = Int.MIN_VALUE
        var maxY = Int.MIN_VALUE
        for (i in 0 until 5) {
            for (j in 0 until 5) {
                val x = (frame.minX + frame.width * (i + 0.5) / 5.0).toInt()
                val y = (frame.minY + frame.height * (j + 0.5) / 5.0).toInt()
                if (x !in 0 until source.width || y !in 0 until source.height) continue
                val idx = count.size
                count.add(idx)
                xs[idx] = x
                ys[idx] = y
                if (x < minX) minX = x
                if (x > maxX) maxX = x
                if (y < minY) minY = y
                if (y > maxY) maxY = y
            }
        }
        if (count.isEmpty()) return emptyList()
        val boxW = maxX - minX + 1
        val boxH = maxY - minY + 1
        val argb = source.readArgb(minX, minY, boxW, boxH)
        val samples = ArrayList<AidokuRGB>(count.size)
        for (idx in count) {
            val px = argb[(ys[idx] - minY) * boxW + (xs[idx] - minX)]
            samples.add(AidokuRGB((px ushr 16) and 0xFF, (px ushr 8) and 0xFF, px and 0xFF))
        }
        return samples
    }

    fun busy(
        source: AidokuPixelSource,
        frame: AidokuRect,
        fontPixels: Double,
        frames: List<AidokuRect>,
    ): Boolean {
        if (frame.width < 1.0 || frame.height < 1.0 || !frame.minX.isFinite() || !frame.minY.isFinite()) {
            return false
        }
        val band = max(4.0, BUSY_BAND * fontPixels)
        val x0 = max(0, (frame.minX - band).roundToInt())
        val y0 = max(0, (frame.minY - band).roundToInt())
        val x1 = min(source.width, (frame.maxX + band).roundToInt())
        val y1 = min(source.height, (frame.maxY + band).roundToInt())
        if (x1 <= x0 + 1 || y1 <= y0 + 1) return false

        val query = AidokuRect(x0.toDouble(), y0.toDouble(), x1.toDouble(), y1.toDouble())
        val holes = frames.filter { it.intersects(query) }.map {
            intArrayOf(it.minX.toInt(), it.minY.toInt(), it.maxX.toInt() + 1, it.maxY.toInt() + 1)
        }
        val rx0 = max(0, x0 - 1)
        val ry0 = max(0, y0 - 1)
        val rw = x1 - rx0
        val rh = y1 - ry0
        val argb = source.readArgb(rx0, ry0, rw, rh)
        fun luma(x: Int, y: Int): Double {
            val px = argb[(y - ry0) * rw + (x - rx0)]
            val r = (px ushr 16) and 0xFF
            val g = (px ushr 8) and 0xFF
            val b = px and 0xFF
            return (r * 299.0 + g * 587.0 + b * 114.0) / 1000.0
        }
        var count = 0
        var edges = 0
        var sum = 0.0
        var squares = 0.0
        for (y in y0 until y1) {
            for (x in x0 until x1) {
                var inHole = false
                for (h in holes) {
                    if (x >= h[0] && x < h[2] && y >= h[1] && y < h[3]) {
                        inHole = true
                        break
                    }
                }
                if (inHole) continue
                val v = luma(x, y)
                val stepLeft = if (x > 0) abs(v - luma(x - 1, y)) else 0.0
                val stepUp = if (y > 0) abs(v - luma(x, y - 1)) else 0.0
                val step = max(stepLeft, stepUp)
                count++
                sum += v
                squares += v * v
                if (step > 40.0) edges++
            }
        }
        if (count < 50) return false
        val mean = sum / count.toDouble()
        val spread = sqrt(max(0.0, squares / count.toDouble() - mean * mean))
        return edges.toDouble() / count.toDouble() >= BUSY_EDGE && spread >= BUSY_SPREAD
    }

    /** Vertical presentation forms for punctuation in a column; `"..."` becomes `"︙"`. */
    fun verticalForms(text: String): String {
        val replaced = text.replace("...", "…")
        val sb = StringBuilder(replaced.length)
        for (ch in replaced) {
            sb.append(VERTICAL_FORM[ch] ?: ch)
        }
        return sb.toString()
    }

    private fun drawJob(
        job: Job,
        metrics: AidokuFontMetrics,
        measurer: AidokuTextMeasurer,
        canvas: Canvas,
        fillPaint: Paint,
        strokePaint: Paint,
        regularTf: Typeface,
        boldTf: Typeface,
        renderConfig: RenderConfig?,
    ) {
        val item = job.item
        val size = item.fontPixels
        val tf = if (job.bold) boldTf else regularTf
        val layoutStroke = AidokuLayout.strokeWidth(job.block, size, renderConfig)
        val outline = job.paint.strokeWidth
        val leading = item.leading ?: (job.block.role == AidokuRole.NARRATION)

        fillPaint.typeface = tf
        fillPaint.textSize = size.toFloat()
        fillPaint.color = job.paint.fill.toArgb()

        val hasOutline = outline > 0.0 && job.paint.stroke != null
        if (hasOutline) {
            strokePaint.typeface = tf
            strokePaint.textSize = size.toFloat()
            strokePaint.color = job.paint.stroke.toArgb()
            strokePaint.strokeWidth = (outline * 2.0).toFloat()
        }

        val runs = computeRuns(item, layoutStroke, metrics, measurer, job.bold, leading)
        canvas.save()
        try {
            canvas.clipRect(
                RectF(
                    job.clip.minX.toFloat(),
                    job.clip.minY.toFloat(),
                    job.clip.maxX.toFloat(),
                    job.clip.maxY.toFloat(),
                ),
            )
            val angle = item.angle
            if (angle != null && angle != 0.0) {
                canvas.rotate(
                    Math.toDegrees(angle).toFloat(),
                    item.frame.midX.toFloat(),
                    item.frame.midY.toFloat(),
                )
            }
            if (hasOutline) {
                for ((text, x, baseline) in runs) {
                    canvas.drawText(text, x.toFloat(), baseline.toFloat(), strokePaint)
                }
            }
            for ((text, x, baseline) in runs) {
                canvas.drawText(text, x.toFloat(), baseline.toFloat(), fillPaint)
            }
        } finally {
            canvas.restore()
        }
    }

    private data class DrawRun(val text: String, val x: Double, val baseline: Double)

    private fun computeRuns(
        item: AidokuPlacedText,
        stroke: Double,
        metrics: AidokuFontMetrics,
        measurer: AidokuTextMeasurer,
        bold: Boolean,
        leading: Boolean,
    ): List<DrawRun> {
        val size = item.fontPixels
        val result = ArrayList<DrawRun>()
        if (!item.vertical) {
            val lineHeight = size * AidokuLayout.LINE_HEIGHT_EM
            for ((index, text) in item.lines.withIndex()) {
                val width = measurer.measureWidthAtSize(text, size, bold)
                val top = item.frame.minY + stroke + index * lineHeight
                val x = if (leading) item.frame.minX + stroke else item.frame.midX - width * 0.5
                result.add(DrawRun(text, x, top + size * AidokuLayout.INK_ASCENT_EM))
            }
            return result
        }
        val ascent = metrics.ascent * size
        val glyph = (metrics.ascent + metrics.descent) * size
        val columnWidth = size * AidokuLayout.LINE_HEIGHT_EM
        val cell = size * AidokuLayout.VERTICAL_ADVANCE_EM
        for ((column, text) in item.lines.withIndex()) {
            val centre = item.frame.maxX - stroke - size * 0.5 - column * columnWidth
            var y = item.frame.minY + stroke
            val clusters = textClusters(verticalForms(text))
            for (cluster in clusters) {
                if (cluster == " ") {
                    y += cell * 0.5
                    continue
                }
                val width = measurer.measureWidthAtSize(cluster, size, bold)
                result.add(DrawRun(cluster, centre - width * 0.5, y + (cell - glyph) * 0.5 + ascent))
                y += cell
            }
        }
        return result
    }
}
