package li.joye.yakuyomi.engine

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class PipelinePageBudgetTest {

    @Test
    fun enforcesSixtyFourMegapixelBudget() {
        assertTrue(Pipeline.isWithinPagePixelBudget(1750, 2000))
        assertTrue(Pipeline.isWithinPagePixelBudget(8192, 8192))
        assertFalse(Pipeline.isWithinPagePixelBudget(8193, 8192))
        assertFalse(Pipeline.isWithinPagePixelBudget(67_108_865, 1))
        assertFalse(Pipeline.isWithinPagePixelBudget(Int.MAX_VALUE, 2))
        assertFalse(Pipeline.isWithinPagePixelBudget(0, 100))
        assertFalse(Pipeline.isWithinPagePixelBudget(100, -1))
    }
}
