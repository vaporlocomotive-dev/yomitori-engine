package li.joye.yakuyomi.engine

import kotlin.math.abs
import kotlin.math.max
import kotlin.math.sqrt

/** A source-derived color, accepted only when non-text evidence supports a flat background. */
internal data class FlatBackground(val color: Int, val channelStd: Float, val meanLum: Float)

/**
 * Streaming RGB evidence, independent of Android Bitmap/native inference. A small luminance variance
 * alone is insufficient: different colors can have the same luminance, and a small white corner says
 * nothing about the rest of a balloon. Every interior cell and all four unmasked collars must agree.
 * A rejected/undersampled region deliberately retains the existing AOT path.
 */
internal class FlatBackgroundEvidence(
    private val width: Int,
    private val height: Int,
    private val collar: Int = COLLAR_PIXELS,
) {
    private val all = Samples()
    private val cells = Array(GRID * GRID) { Samples() }
    private val sides = Array(4) { Samples() }
    private val histograms = IntArray(3 * 256)
    private val innerWidth = width - 2 * collar
    private val innerHeight = height - 2 * collar
    private val usable = collar > 0 && innerWidth >= GRID && innerHeight >= GRID
    private val cellXBounds: IntArray = if (usable) {
        IntArray(GRID + 1) { k -> collar + ((k.toLong() * innerWidth + GRID - 1) / GRID).toInt() }
    } else {
        IntArray(0)
    }
    private var transparentSample = false

    fun observe(x: Int, y: Int, argb: Int, text: Boolean) {
        if (!usable) return
        if (!text && (argb ushr 24) != 255) transparentSample = true
        val innerX = x >= collar && x < width - collar
        val innerY = y >= collar && y < height - collar
        val group = when {
            innerX && innerY -> cells[
                ((y - collar) * GRID / innerHeight) * GRID +
                    (x - collar) * GRID / innerWidth
            ]
            innerX && y < collar -> sides[0]
            innerX && y >= height - collar -> sides[1]
            innerY && x < collar -> sides[2]
            innerY && x >= width - collar -> sides[3]
            else -> null // Corners cannot stand in for an entire missing side.
        }
        group?.let { it.seen++ }
        if (text || (argb ushr 24) != 255) return
        val r = (argb ushr 16) and 255
        val g = (argb ushr 8) and 255
        val b = argb and 255
        all.add(r, g, b)
        group?.add(r, g, b)
        histograms[r]++
        histograms[256 + g]++
        histograms[512 + b]++
    }

    fun observeRow(y: Int, pixels: IntArray, text: IntArray, offset: Int) {
        if (!usable || y !in 0 until height) return
        val rightCollarStart = width - collar
        if (y < collar || y >= height - collar) {
            val side = if (y < collar) sides[0] else sides[1]
            // Corners still contribute to overall RGB statistics and histograms, never to sides/cells.
            observeSegment(0, collar, pixels, text, offset, null)
            observeSegment(collar, rightCollarStart, pixels, text, offset, side)
            observeSegment(rightCollarStart, width, pixels, text, offset, null)
        } else {
            observeSegment(0, collar, pixels, text, offset, sides[2])
            val cellRowOffset = ((y - collar) * GRID / innerHeight) * GRID
            for (k in 0 until GRID) {
                observeSegment(cellXBounds[k], cellXBounds[k + 1], pixels, text, offset, cells[cellRowOffset + k])
            }
            observeSegment(rightCollarStart, width, pixels, text, offset, sides[3])
        }
    }

    private fun observeSegment(
        startX: Int,
        endX: Int,
        pixels: IntArray,
        text: IntArray,
        offset: Int,
        group: Samples?,
    ) {
        if (group != null) {
            group.seen += endX - startX
        }
        val hist = histograms
        for (x in startX until endX) {
            val i = offset + x
            if ((text[i] and 0xFF) > 127) continue
            val argb = pixels[i]
            if ((argb ushr 24) != 255) {
                transparentSample = true
                continue
            }
            val r = (argb ushr 16) and 255
            val g = (argb ushr 8) and 255
            val b = argb and 255
            all.add(r, g, b)
            group?.add(r, g, b)
            hist[r]++
            hist[256 + g]++
            hist[512 + b]++
        }
    }

    fun classify(): FlatBackground? {
        if (!usable || transparentSample || all.count < MIN_SAMPLES) return null
        // Dense glyphs can cover most of an interior cell. Permit that only with substantial
        // absolute evidence in every cell; a few white holes cannot classify a near-solid mask.
        for (cell in cells) {
            if (!cell.hasSupport(MIN_INTERIOR_SAMPLES, MIN_INTERIOR_SUPPORT)) return null
        }
        // The external collar is evidence about the surrounding background, not glyph interiors.
        for (side in sides) {
            if (!side.hasSupport(MIN_COLLAR_SAMPLES, MIN_COLLAR_SUPPORT)) return null
        }
        val std = maxOf(all.std(0), all.std(1), all.std(2))
        if (std > MAX_CHANNEL_STD) return null
        for (channel in 0..2) {
            // Detect shallow gradients that pass an overall variance threshold.
            var minMean = Double.POSITIVE_INFINITY
            var maxMean = Double.NEGATIVE_INFINITY
            for (cell in cells) {
                val m = cell.mean(channel)
                if (m < minMean) minMean = m
                if (m > maxMean) maxMean = m
            }
            for (side in sides) {
                val m = side.mean(channel)
                if (m < minMean) minMean = m
                if (m > maxMean) maxMean = m
            }
            if (maxMean - minMean > MAX_GROUP_MEAN_RANGE) return null
        }
        val target = (all.count + 1) / 2
        var medR = 0
        var medG = 0
        var medB = 0
        for (channel in 0..2) {
            val base = channel * 256
            var acc = 0
            var med = 0
            for (value in 0 until 256) {
                acc += histograms[base + value]
                if (acc >= target) {
                    med = value
                    break
                }
            }
            val lo = maxOf(0, med - MAX_MEDIAN_DEVIATION)
            val hi = minOf(255, med + MAX_MEDIAN_DEVIATION)
            var near = 0
            for (value in lo..hi) {
                near += histograms[base + value]
            }
            if (near.toDouble() / all.count < MIN_NEAR_MEDIAN) return null
            when (channel) {
                0 -> medR = med
                1 -> medG = med
                else -> medB = med
            }
        }
        return FlatBackground(
            (255 shl 24) or (medR shl 16) or (medG shl 8) or medB,
            std.toFloat(),
            (0.299 * all.mean(0) + 0.587 * all.mean(1) + 0.114 * all.mean(2)).toFloat(),
        )
    }

    private class Samples {
        var seen = 0
        var count = 0
        private var sumR = 0L
        private var sumG = 0L
        private var sumB = 0L
        private var sumSqR = 0L
        private var sumSqG = 0L
        private var sumSqB = 0L

        fun add(r: Int, g: Int, b: Int) {
            count++
            sumR += r
            sumG += g
            sumB += b
            sumSqR += (r * r).toLong()
            sumSqG += (g * g).toLong()
            sumSqB += (b * b).toLong()
        }

        fun mean(channel: Int): Double = when (channel) {
            0 -> sumR.toDouble() / count
            1 -> sumG.toDouble() / count
            else -> sumB.toDouble() / count
        }

        fun std(channel: Int): Double {
            val m = mean(channel)
            val sumSq = when (channel) {
                0 -> sumSqR.toDouble()
                1 -> sumSqG.toDouble()
                else -> sumSqB.toDouble()
            }
            return sqrt((sumSq / count - m * m).coerceAtLeast(0.0))
        }

        fun hasSupport(minimum: Int, fraction: Double): Boolean =
            count >= minimum && count.toDouble() / max(1, seen) >= fraction
    }

    companion object {
        const val COLLAR_PIXELS = 3
        private const val GRID = 4
        private const val MIN_SAMPLES = 128
        private const val MIN_INTERIOR_SAMPLES = 64
        private const val MIN_INTERIOR_SUPPORT = 0.15
        private const val MIN_COLLAR_SAMPLES = 8
        private const val MIN_COLLAR_SUPPORT = 0.35
        private const val MAX_CHANNEL_STD = 2.0
        private const val MAX_GROUP_MEAN_RANGE = 2.0
        private const val MAX_MEDIAN_DEVIATION = 6
        private const val MIN_NEAR_MEDIAN = 0.995
    }
}

internal data class FlatBackgroundCandidate(val bounds: PixelBounds, val background: FlatBackground?)

/** Uncertain regions, and overlapping flat regions of different colors, take precedence over fill. */
internal fun flatBackgroundBlockers(index: Int, candidates: List<FlatBackgroundCandidate>): List<PixelBounds> {
    val candidate = candidates[index]
    val color = candidate.background?.color ?: return emptyList()
    return candidates.mapIndexedNotNull { otherIndex, other ->
        if (otherIndex == index || other.background?.color == color) return@mapIndexedNotNull null
        val a = candidate.bounds
        val b = other.bounds
        val intersection = PixelBounds(maxOf(a.left, b.left), maxOf(a.top, b.top), minOf(a.right, b.right), minOf(a.bottom, b.bottom))
        intersection.takeIf { it.left < it.right && it.top < it.bottom }
    }
}

internal fun PixelBounds.containsPixel(x: Int, y: Int): Boolean = x >= left && x < right && y >= top && y < bottom

internal data class ContourMoatFlatBackground(
    val background: FlatBackground,
    val preserveDarkBorderAtOuterHalo: Boolean,
)

internal const val CONTOUR_MOAT_INNER_RADIUS = 3
internal const val CONTOUR_MOAT_OUTER_RADIUS = 7
internal const val CONTOUR_MOAT_BORDER_PRESERVE_LUM = 140.0

private const val CONTOUR_MOAT_MIN_UNMASKED_CORE = 32
private const val CONTOUR_MOAT_MIN_CORE_SUPPORT = 0.10
private const val CONTOUR_MOAT_MIN_SAMPLES = 128
private const val CONTOUR_MOAT_MIN_QUAD_SAMPLES = 16
private const val CONTOUR_MOAT_MAX_CHANNEL_STD = 2.0
private const val CONTOUR_MOAT_MAX_QUAD_MEAN_RANGE = 2.0
private const val CONTOUR_MOAT_MAX_MEDIAN_DEVIATION = 6
private const val CONTOUR_MOAT_TIER1_MIN_NEAR_MEDIAN = 0.995
private const val CONTOUR_MOAT_TIER2_MIN_WHITE_CHANNEL = 248
private const val CONTOUR_MOAT_TIER2_MAX_WHITE_CHROMA = 4
private const val CONTOUR_MOAT_TIER2_MIN_NEAR_MEDIAN = 0.88
private const val CONTOUR_MOAT_TIER2_MIN_QUAD_NEAR = 0.65
private const val CONTOUR_MOAT_TIER2_MAX_OUTLIER_CHROMA = 16
private const val CONTOUR_MOAT_TIER2_DARK_BORDER_MAX_CHANNEL = 112
private const val CONTOUR_MOAT_TIER2_DARK_BORDER_MAX_CHROMA = 32

internal class ContourMoatGeometry(
    val strokeCount: Int,
    val sumX: Long,
    val sumY: Long,
)

/** Pre-check stroke margins and core support so callers can skip loading page pixels when impossible. */
internal fun hasContourMoatGeometrySupport(
    allTextMask: IntArray,
    regionStrokeMask: IntArray,
    roiWidth: Int,
    roiHeight: Int,
    roiPageLeft: Int,
    roiPageTop: Int,
    pageWidth: Int,
    pageHeight: Int,
    coreLeft: Int,
    coreTop: Int,
    coreRight: Int,
    coreBottom: Int,
): Boolean = contourMoatGeometrySupport(
    allTextMask = allTextMask,
    regionStrokeMask = regionStrokeMask,
    roiWidth = roiWidth,
    roiHeight = roiHeight,
    roiPageLeft = roiPageLeft,
    roiPageTop = roiPageTop,
    pageWidth = pageWidth,
    pageHeight = pageHeight,
    coreLeft = coreLeft,
    coreTop = coreTop,
    coreRight = coreRight,
    coreBottom = coreBottom,
) != null

internal fun contourMoatGeometrySupport(
    allTextMask: IntArray,
    regionStrokeMask: IntArray,
    roiWidth: Int,
    roiHeight: Int,
    roiPageLeft: Int,
    roiPageTop: Int,
    pageWidth: Int,
    pageHeight: Int,
    coreLeft: Int,
    coreTop: Int,
    coreRight: Int,
    coreBottom: Int,
): ContourMoatGeometry? {
    if (roiWidth <= 0 || roiHeight <= 0 || pageWidth <= 0 || pageHeight <= 0) return null
    val roiAreaLong = roiWidth.toLong() * roiHeight.toLong()
    if (roiAreaLong > Int.MAX_VALUE) return null
    val roiArea = roiAreaLong.toInt()
    if (allTextMask.size < roiArea || regionStrokeMask.size < roiArea) return null
    if (roiPageLeft < 0 || roiPageTop < 0 ||
        roiPageLeft.toLong() + roiWidth > pageWidth ||
        roiPageTop.toLong() + roiHeight > pageHeight
    ) {
        return null
    }
    var strokeCount = 0
    var sMinX = roiWidth
    var sMaxX = -1
    var sMinY = roiHeight
    var sMaxY = -1
    var sumX = 0L
    var sumY = 0L
    for (y in 0 until roiHeight) {
        val row = y * roiWidth
        for (x in 0 until roiWidth) {
            if ((regionStrokeMask[row + x] and 0xFF) > 127) {
                strokeCount++
                if (x < sMinX) sMinX = x
                if (x > sMaxX) sMaxX = x
                if (y < sMinY) sMinY = y
                if (y > sMaxY) sMaxY = y
                sumX += x
                sumY += y
            }
        }
    }
    if (strokeCount == 0) return null
    if (roiPageLeft + sMinX < CONTOUR_MOAT_OUTER_RADIUS ||
        roiPageTop + sMinY < CONTOUR_MOAT_OUTER_RADIUS ||
        roiPageLeft + sMaxX > pageWidth - 1 - CONTOUR_MOAT_OUTER_RADIUS ||
        roiPageTop + sMaxY > pageHeight - 1 - CONTOUR_MOAT_OUTER_RADIUS
    ) {
        return null
    }
    if (sMinX < CONTOUR_MOAT_OUTER_RADIUS ||
        sMinY < CONTOUR_MOAT_OUTER_RADIUS ||
        sMaxX > roiWidth - 1 - CONTOUR_MOAT_OUTER_RADIUS ||
        sMaxY > roiHeight - 1 - CONTOUR_MOAT_OUTER_RADIUS
    ) {
        return null
    }
    val cLeft = coreLeft.coerceIn(0, roiWidth)
    val cRight = coreRight.coerceIn(0, roiWidth)
    val cTop = coreTop.coerceIn(0, roiHeight)
    val cBottom = coreBottom.coerceIn(0, roiHeight)
    if (cLeft >= cRight || cTop >= cBottom) return null
    val coreArea = (cRight - cLeft).toLong() * (cBottom - cTop).toLong()
    var unmaskedCore = 0
    for (y in cTop until cBottom) {
        val row = y * roiWidth
        for (x in cLeft until cRight) {
            if ((allTextMask[row + x] and 0xFF) <= 127) unmaskedCore++
        }
    }
    return if (unmaskedCore >= CONTOUR_MOAT_MIN_UNMASKED_CORE &&
        unmaskedCore.toDouble() / coreArea >= CONTOUR_MOAT_MIN_CORE_SUPPORT
    ) {
        ContourMoatGeometry(strokeCount, sumX, sumY)
    } else {
        null
    }
}

/**
 * Pure-JVM contour-moat flat-balloon verifier for regions whose rectangular collar pokes outside
 * curved/narrow speech-bubble borders or where un-dilated anti-alias fringes inflate variance.
 * Evaluates only pixels in the ring `dilate(regionStrokeMask, 7) \ dilate(allTextMask, 3)` and
 * fails closed (returns null -> AOT) whenever opacity, interior support, spatial balance, or
 * chroma constraints are violated.
 */
internal fun classifyContourMoatFlatBackground(
    pageArgb: IntArray,
    allTextMask: IntArray,
    regionStrokeMask: IntArray,
    roiWidth: Int,
    roiHeight: Int,
    roiPageLeft: Int,
    roiPageTop: Int,
    pageWidth: Int,
    pageHeight: Int,
    coreLeft: Int,
    coreTop: Int,
    coreRight: Int,
    coreBottom: Int,
    precheckedGeometry: ContourMoatGeometry? = null,
): ContourMoatFlatBackground? {
    if (roiWidth <= 0 || roiHeight <= 0 || pageWidth <= 0 || pageHeight <= 0) return null
    val roiAreaLong = roiWidth.toLong() * roiHeight.toLong()
    if (roiAreaLong > Int.MAX_VALUE) return null
    val roiArea = roiAreaLong.toInt()
    if (pageArgb.size < roiArea || allTextMask.size < roiArea || regionStrokeMask.size < roiArea) return null
    val geometry = precheckedGeometry ?: contourMoatGeometrySupport(
        allTextMask = allTextMask,
        regionStrokeMask = regionStrokeMask,
        roiWidth = roiWidth,
        roiHeight = roiHeight,
        roiPageLeft = roiPageLeft,
        roiPageTop = roiPageTop,
        pageWidth = pageWidth,
        pageHeight = pageHeight,
        coreLeft = coreLeft,
        coreTop = coreTop,
        coreRight = coreRight,
        coreBottom = coreBottom,
    ) ?: return null

    val strokeCount = geometry.strokeCount
    val sumX = geometry.sumX
    val sumY = geometry.sumY

    val inner = allTextMask.copyOf(roiArea)
    dilateBinaryMask(inner, roiWidth, roiHeight, CONTOUR_MOAT_INNER_RADIUS)
    val outer = regionStrokeMask.copyOf(roiArea)
    dilateBinaryMask(outer, roiWidth, roiHeight, CONTOUR_MOAT_OUTER_RADIUS)

    val cx = sumX.toDouble() / strokeCount
    val cy = sumY.toDouble() / strokeCount
    var allCount = 0
    var sumR = 0L
    var sumG = 0L
    var sumB = 0L
    var sumSqR = 0L
    var sumSqG = 0L
    var sumSqB = 0L
    val histograms = IntArray(3 * 256)
    val qCount = IntArray(4)
    val qSumR = LongArray(4)
    val qSumG = LongArray(4)
    val qSumB = LongArray(4)
    val ringIndices = IntArray(roiArea)
    val ringQuads = ByteArray(roiArea)

    for (y in 0 until roiHeight) {
        val row = y * roiWidth
        val qY = if (y >= cy) 2 else 0
        for (x in 0 until roiWidth) {
            val i = row + x
            if ((outer[i] and 0xFF) <= 127) continue
            val argb = pageArgb[i]
            if ((argb ushr 24) != 255) return null
            if ((inner[i] and 0xFF) > 127) continue
            val r = (argb ushr 16) and 255
            val g = (argb ushr 8) and 255
            val b = argb and 255
            val q = qY + if (x >= cx) 1 else 0
            ringIndices[allCount] = i
            ringQuads[allCount] = q.toByte()
            allCount++
            sumR += r
            sumG += g
            sumB += b
            sumSqR += (r * r).toLong()
            sumSqG += (g * g).toLong()
            sumSqB += (b * b).toLong()
            histograms[r]++
            histograms[256 + g]++
            histograms[512 + b]++
            qCount[q]++
            qSumR[q] += r
            qSumG[q] += g
            qSumB[q] += b
        }
    }

    if (allCount < CONTOUR_MOAT_MIN_SAMPLES) return null
    for (q in 0 until 4) {
        if (qCount[q] < CONTOUR_MOAT_MIN_QUAD_SAMPLES) return null
    }

    val target = (allCount + 1) / 2
    val medR = histogramMedian(histograms, 0, target)
    val medG = histogramMedian(histograms, 256, target)
    val medB = histogramMedian(histograms, 512, target)

    val meanR = sumR.toDouble() / allCount
    val meanG = sumG.toDouble() / allCount
    val meanB = sumB.toDouble() / allCount
    val maxStd = maxOf(
        channelStd(sumSqR, meanR, allCount),
        channelStd(sumSqG, meanG, allCount),
        channelStd(sumSqB, meanB, allCount),
    )
    val maxQuadMeanRange = maxOf(
        quadMeanRange(qSumR, qCount),
        quadMeanRange(qSumG, qCount),
        quadMeanRange(qSumB, qCount),
    )

    var nearCount = 0
    val qNear = IntArray(4)
    var hasChromaticOutlier = false
    var hasDarkBorderOutlier = false
    var inlierSumR = 0L
    var inlierSumG = 0L
    var inlierSumB = 0L
    var inlierSumSqR = 0L
    var inlierSumSqG = 0L
    var inlierSumSqB = 0L

    for (k in 0 until allCount) {
        val argb = pageArgb[ringIndices[k]]
        val r = (argb ushr 16) and 255
        val g = (argb ushr 8) and 255
        val b = argb and 255
        val isNear = abs(r - medR) <= CONTOUR_MOAT_MAX_MEDIAN_DEVIATION &&
            abs(g - medG) <= CONTOUR_MOAT_MAX_MEDIAN_DEVIATION &&
            abs(b - medB) <= CONTOUR_MOAT_MAX_MEDIAN_DEVIATION
        if (isNear) {
            nearCount++
            qNear[ringQuads[k].toInt()]++
            inlierSumR += r
            inlierSumG += g
            inlierSumB += b
            inlierSumSqR += (r * r).toLong()
            inlierSumSqG += (g * g).toLong()
            inlierSumSqB += (b * b).toLong()
        } else {
            val maxC = maxOf(r, g, b)
            val chroma = maxC - minOf(r, g, b)
            val isDarkBorderTint = maxC < CONTOUR_MOAT_TIER2_DARK_BORDER_MAX_CHANNEL &&
                chroma <= CONTOUR_MOAT_TIER2_DARK_BORDER_MAX_CHROMA
            if (chroma > CONTOUR_MOAT_TIER2_MAX_OUTLIER_CHROMA && !isDarkBorderTint) {
                hasChromaticOutlier = true
            }
            if (0.299 * r + 0.587 * g + 0.114 * b < CONTOUR_MOAT_BORDER_PRESERVE_LUM) {
                hasDarkBorderOutlier = true
            }
        }
    }

    val nearFraction = nearCount.toDouble() / allCount
    val medArgb = (255 shl 24) or (medR shl 16) or (medG shl 8) or medB

    // Tier 1: Strict flat moat of any color.
    if (maxStd <= CONTOUR_MOAT_MAX_CHANNEL_STD &&
        nearFraction >= CONTOUR_MOAT_TIER1_MIN_NEAR_MEDIAN &&
        maxQuadMeanRange <= CONTOUR_MOAT_MAX_QUAD_MEAN_RANGE
    ) {
        val meanLum = 0.299 * meanR + 0.587 * meanG + 0.114 * meanB
        return ContourMoatFlatBackground(
            FlatBackground(medArgb, maxStd.toFloat(), meanLum.toFloat()),
            preserveDarkBorderAtOuterHalo = false,
        )
    }

    // Tier 2: Wall-adjacent clean white speech bubble with monochrome border/AA outliers only.
    val minMed = minOf(medR, medG, medB)
    val maxMed = maxOf(medR, medG, medB)
    val minQuadNear = minOf(
        qNear[0].toDouble() / qCount[0],
        qNear[1].toDouble() / qCount[1],
        qNear[2].toDouble() / qCount[2],
        qNear[3].toDouble() / qCount[3],
    )
    if (minMed >= CONTOUR_MOAT_TIER2_MIN_WHITE_CHANNEL &&
        maxMed - minMed <= CONTOUR_MOAT_TIER2_MAX_WHITE_CHROMA &&
        nearFraction >= CONTOUR_MOAT_TIER2_MIN_NEAR_MEDIAN &&
        minQuadNear >= CONTOUR_MOAT_TIER2_MIN_QUAD_NEAR &&
        !hasChromaticOutlier &&
        nearCount > 0
    ) {
        val inlierMeanR = inlierSumR.toDouble() / nearCount
        val inlierMeanG = inlierSumG.toDouble() / nearCount
        val inlierMeanB = inlierSumB.toDouble() / nearCount
        val inlierMaxStd = maxOf(
            channelStd(inlierSumSqR, inlierMeanR, nearCount),
            channelStd(inlierSumSqG, inlierMeanG, nearCount),
            channelStd(inlierSumSqB, inlierMeanB, nearCount),
        )
        if (inlierMaxStd <= CONTOUR_MOAT_MAX_CHANNEL_STD) {
            val inlierMeanLum = 0.299 * inlierMeanR + 0.587 * inlierMeanG + 0.114 * inlierMeanB
            return ContourMoatFlatBackground(
                FlatBackground(medArgb, inlierMaxStd.toFloat(), inlierMeanLum.toFloat()),
                preserveDarkBorderAtOuterHalo = hasDarkBorderOutlier,
            )
        }
    }
    return null
}

private fun histogramMedian(histograms: IntArray, base: Int, target: Int): Int {
    var acc = 0
    for (value in 0 until 256) {
        acc += histograms[base + value]
        if (acc >= target) return value
    }
    return 255
}

private fun channelStd(sumSq: Long, mean: Double, count: Int): Double =
    sqrt((sumSq.toDouble() / count - mean * mean).coerceAtLeast(0.0))

private fun quadMeanRange(qSum: LongArray, qCount: IntArray): Double {
    var minMean = Double.POSITIVE_INFINITY
    var maxMean = Double.NEGATIVE_INFINITY
    for (q in 0 until 4) {
        val mean = qSum[q].toDouble() / qCount[q]
        if (mean < minMean) minMean = mean
        if (mean > maxMean) maxMean = mean
    }
    return maxMean - minMean
}
