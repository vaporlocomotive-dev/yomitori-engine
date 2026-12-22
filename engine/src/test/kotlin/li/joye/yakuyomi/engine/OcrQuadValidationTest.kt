package li.joye.yakuyomi.engine

import org.junit.Assert.assertEquals
import org.junit.Assert.fail
import org.junit.Test
import java.lang.reflect.InvocationTargetException

class OcrQuadValidationTest {
    private fun bareOcr(): Ocr {
        val unsafeClass = Class.forName("sun.misc.Unsafe")
        val theUnsafe = unsafeClass.getDeclaredField("theUnsafe").apply { isAccessible = true }.get(null)
        val allocateInstance = unsafeClass.getMethod("allocateInstance", Class::class.java)
        return allocateInstance.invoke(theUnsafe, Ocr::class.java) as Ocr
    }

    @Test
    fun `sortPnts rejects non four point or non finite quads explicitly`() {
        val ocr = bareOcr()
        val sortPnts = Ocr::class.java.getDeclaredMethod("sortPnts", List::class.java)
            .apply { isAccessible = true }
        val invalidQuads = listOf(
            emptyList<Pt>(),
            listOf(Pt(0f, 0f), Pt(1f, 1f)),
            listOf(Pt(0f, 0f), Pt(1f, 0f), Pt(1f, 1f)),
            listOf(Pt(0f, 0f), Pt(1f, 0f), Pt(1f, 1f), Pt(0f, 1f), Pt(2f, 2f)),
            listOf(Pt(Float.NaN, 0f), Pt(1f, 0f), Pt(1f, 1f), Pt(0f, 1f)),
        )
        for (quad in invalidQuads) {
            try {
                sortPnts.invoke(ocr, quad)
                fail("expected IllegalArgumentException for quad size=${quad.size}")
            } catch (failure: InvocationTargetException) {
                assertEquals(IllegalArgumentException::class.java, failure.cause?.javaClass)
            }
        }
    }
}
