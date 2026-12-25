package li.joye.yakuyomi.engine

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Rect

/**
 * A read-only RGB-analysis view of a caller-owned source image.
 *
 * Actual transparency is composited over white BEFORE resizing, warping or RGB conversion.
 * Opaque inputs are borrowed without changing pixels, alpha metadata, density or ownership.
 * This is NEVER for masks, saved originals, output pages or original-pixel certainty checks.
 *
 * A caller owns the lease, not necessarily its bitmap. Analysis consumers borrow this lease and
 * MUST NOT close it. The owner keeps it alive until all structured native/parallel children return.
 * Do not close concurrently with readers; close is idempotent but not a concurrent reclamation API.
 */
@InternalEngineApi
class AnalysisRgb private constructor(
    private val image: Bitmap,
    private val ownsImage: Boolean,
) : AutoCloseable {
    private var closed = false

    val bitmap: Bitmap
        get() {
            check(!closed) { "RGB analysis lease is closed" }
            return image
        }

    override fun close() {
        if (closed) return
        closed = true
        if (ownsImage) image.recycle()
    }

    companion object {
        /** Stable, secret-free source interpretation identity, shared by resume/context consumers. */
        const val POLICY_ID = "source-alpha-white-analysis-v1"

        // <=32 KiB IntArray scratch, independent of full source width/height.
        private const val TILE_PIXELS = 8192

        /**
         * Software-readable Bitmap input is required, as by the existing RGB-model entrypoints.
         * !hasAlpha returns immediately. Alpha-flagged-but-opaque PNGs require one bounded scan and
         * are also borrowed. Only an actual alpha<255 pixel triggers a full-size ARGB8888 RGB view.
         *
         * checkActive may throw cancellation; it runs before scan tiles and before/after copying.
         * It is deliberately not retained after acquire returns. No source mutation or caching.
         */
        fun acquire(source: Bitmap, checkActive: () -> Unit = {}): AnalysisRgb =
            acquire(source, Long.MAX_VALUE, checkActive)

        fun acquire(source: Bitmap, maxPixels: Long, checkActive: () -> Unit = {}): AnalysisRgb {
            require(maxPixels > 0L) { "RGB analysis pixel budget must be positive" }
            check(!source.isRecycled) { "RGB analysis source is recycled" }
            checkActive()
            if (!source.hasAlpha()) return AnalysisRgb(source, false)
            if (!hasTransparency(source, checkActive)) return AnalysisRgb(source, false)

            requirePixelBudget(source.width, source.height, maxPixels)

            // Check arithmetic before a potentially large new bitmap allocation. This overflow
            // guard is not a memory budget; actual transparency needs another four bytes per pixel.
            val bytes = source.width.toLong() * source.height.toLong() * Int.SIZE_BYTES
            require(bytes in 1..Int.MAX_VALUE.toLong()) { "RGB analysis bitmap is too large" }
            checkActive()
            val opaque = Bitmap.createBitmap(source.width, source.height, Bitmap.Config.ARGB_8888)
            var transferred = false
            return try {
                opaque.density = source.density
                // White drawing establishes every destination pixel before source-over blending.
                Canvas(opaque).apply {
                    drawColor(Color.WHITE)
                    drawBitmap(source, 0f, 0f, null)
                }
                opaque.setHasAlpha(false)
                checkActive()
                AnalysisRgb(opaque, true).also { transferred = true }
            } finally {
                if (!transferred) opaque.recycle()
            }
        }

        internal fun requirePixelBudget(width: Int, height: Int, maxPixels: Long) {
            require(maxPixels > 0L) { "RGB analysis pixel budget must be positive" }
            require(width > 0 && height > 0) { "RGB analysis source dimensions must be positive" }
            require(width.toLong() * height.toLong() <= maxPixels) { "RGB analysis source exceeds pixel budget" }
        }

        private fun hasTransparency(source: Bitmap, checkActive: () -> Unit): Boolean {
            val tileWidth = minOf(source.width, TILE_PIXELS)
            val tileRows = minOf(source.height, maxOf(1, TILE_PIXELS / tileWidth))
            val pixels = IntArray(tileWidth * tileRows)
            for (y in 0 until source.height step tileRows) {
                val rows = minOf(tileRows, source.height - y)
                for (x in 0 until source.width step tileWidth) {
                    checkActive()
                    val width = minOf(tileWidth, source.width - x)
                    source.getPixels(pixels, 0, width, x, y, width, rows)
                    for (i in 0 until width * rows) {
                        if ((pixels[i] ushr 24) != 255) return true
                    }
                }
            }
            checkActive()
            return false
        }

        /**
         * Bounded Canvas-reference white-matte read for CLEANED ARGB renderer background sampling.
         * Mirrors Bitmap.getPixels argument order, except positive stride is required. No full-page
         * normalization/copy is allocated; scratch pixel and bitmap tiles are each <=32 KiB.
         * Fully opaque tiles retain their getPixels values exactly and never allocate a matte tile.
         * Never call this for binary masks or original-ARGB equality/protection evidence.
         */
        fun readWhitePixels(
            source: Bitmap,
            target: IntArray,
            offset: Int,
            stride: Int,
            x: Int,
            y: Int,
            width: Int,
            height: Int,
            checkActive: () -> Unit = {},
        ) {
            check(!source.isRecycled) { "RGB sample source is recycled" }
            require(x >= 0 && y >= 0 && width > 0 && height > 0)
            require(x.toLong() + width <= source.width && y.toLong() + height <= source.height)
            require(offset >= 0 && stride >= width)
            require(offset.toLong() + (height - 1L) * stride + width <= target.size)
            checkActive()
            if (!source.hasAlpha()) {
                source.getPixels(target, offset, stride, x, y, width, height)
                checkActive()
                return
            }
            val tileWidth = minOf(width, TILE_PIXELS)
            val tileRows = minOf(height, maxOf(1, TILE_PIXELS / tileWidth))
            val pixels = IntArray(tileWidth * tileRows)
            var matte: Bitmap? = null
            var matteCanvas: Canvas? = null
            val srcRect = Rect()
            val dstRect = Rect()
            try {
                for (dy in 0 until height step tileRows) {
                    val rows = minOf(tileRows, height - dy)
                    for (dx in 0 until width step tileWidth) {
                        checkActive()
                        val columns = minOf(tileWidth, width - dx)
                        source.getPixels(pixels, 0, columns, x + dx, y + dy, columns, rows)
                        var hasNonOpaque = false
                        for (i in 0 until columns * rows) {
                            if ((pixels[i] ushr 24) != 255) {
                                hasNonOpaque = true
                                break
                            }
                        }
                        if (hasNonOpaque) {
                            val surface = matte ?: Bitmap.createBitmap(
                                tileWidth, tileRows, Bitmap.Config.ARGB_8888,
                            ).also {
                                matte = it
                                it.density = source.density
                                matteCanvas = Canvas(it)
                            }
                            srcRect.set(x + dx, y + dy, x + dx + columns, y + dy + rows)
                            dstRect.set(0, 0, columns, rows)
                            requireNotNull(matteCanvas).apply {
                                drawColor(Color.WHITE)
                                drawBitmap(source, srcRect, dstRect, null)
                            }
                            surface.getPixels(pixels, 0, columns, 0, 0, columns, rows)
                        }
                        for (row in 0 until rows) {
                            pixels.copyInto(
                                target,
                                offset + (dy + row) * stride + dx,
                                row * columns,
                                (row + 1) * columns,
                            )
                        }
                    }
                }
                checkActive()
            } finally {
                matte?.recycle()
            }
        }
    }
}
