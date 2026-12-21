package li.joye.yakuyomi.engine

import org.junit.Assert.assertThrows
import org.junit.Test

class AnalysisRgbBudgetTest {

    @Test
    fun enforcesPixelBudgetAndValidatesBounds() {
        AnalysisRgb.requirePixelBudget(1750, 2000, 3_500_000L)
        assertThrows(IllegalArgumentException::class.java) {
            AnalysisRgb.requirePixelBudget(1751, 2000, 3_500_000L)
        }
        assertThrows(IllegalArgumentException::class.java) {
            AnalysisRgb.requirePixelBudget(Int.MAX_VALUE, 2, 3_500_000L)
        }
        assertThrows(IllegalArgumentException::class.java) {
            AnalysisRgb.requirePixelBudget(0, 100, 3_500_000L)
        }
        assertThrows(IllegalArgumentException::class.java) {
            AnalysisRgb.requirePixelBudget(100, 100, 0L)
        }
    }
}
