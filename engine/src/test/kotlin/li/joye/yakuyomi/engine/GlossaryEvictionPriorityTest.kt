package li.joye.yakuyomi.engine

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class GlossaryEvictionPriorityTest {
    @Test
    fun `user pinned and hidden entries survive eviction ahead of settled votes`() {
        val glossary = AidokuGlossary()
        glossary.record(
            listOf(
                AidokuTerm("主人公", "주인공", read = true),
                AidokuTerm("영웅", "히어로", read = true),
                AidokuTerm("정착용어", "번역정착", read = true),
            ),
        )
        glossary.pin("主人公", "주인공")
        glossary.hide("영웅", true)
        // Fill past the 5,000-entry cap with settled 2-vote (tier 1) terms.
        val terms = (0 until 5_001).map {
            AidokuTerm("용어$it", "번역$it", read = true)
        }
        glossary.record(terms)
        assertEquals(AidokuGlossary.MAXIMUM_ENTRIES, glossary.entries.size)
        val pinned = glossary.entries["主人公"]
        assertEquals("주인공", pinned?.pinned)
        val hidden = glossary.entries["영웅"]
        assertEquals(true, hidden?.hidden)
        assertNull("Oldest settled entry should be evicted before pinned/hidden overrides", glossary.entries["정착용어"])
    }

    @Test
    fun `transparent evidence sample blocks flat fill`() {
        val width = 96
        val height = 96
        val evidence = FlatBackgroundEvidence(width, height)
        for (y in 0 until height) {
            for (x in 0 until width) {
                val argb = if (x == 48 && y == 48) 0x80FFFFFF.toInt() else rgb(255, 255, 255)
                evidence.observe(x, y, argb, false)
            }
        }
        assertNull(evidence.classify())
    }

    private fun rgb(r: Int, g: Int, b: Int): Int = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
}
