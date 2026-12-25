package li.joye.yakuyomi.engine

import org.json.JSONObject
import java.text.Normalizer
import kotlin.math.min

/**
 * Port of Aidoku V2 `PipelineGlossary.swift`:
 * series-wide glossary settled by cross-page vote (2 votes, or 2x vote weight when ruby reading
 * was printed on the page), with sub-name tie-breaking, user pin/hide overrides, and JSON persistence.
 */
class AidokuGlossary(
    initialEntries: Map<String, Entry> = emptyMap(),
    initialPages: Int = 0,
) {
    data class Entry(
        val votes: MutableMap<String, Int> = LinkedHashMap(),
        var lastPage: Int = 0,
        var pinned: String? = null,
        var hidden: Boolean = false,
        var display: String? = null,
    ) {
        fun copyEntry(): Entry = Entry(
            votes = LinkedHashMap(votes),
            lastPage = lastPage,
            pinned = pinned,
            hidden = hidden,
            display = display,
        )
    }

    /**
     * Mutable term map. Concurrent callers must synchronize on this [AidokuGlossary] instance
     * or use the `@Synchronized` helper methods below.
     */
    val entries: MutableMap<String, Entry> = LinkedHashMap<String, Entry>().apply {
        initialEntries.forEach { (k, v) -> put(k, v.copyEntry()) }
    }

    /** Total recorded pages. Concurrent callers must synchronize on this instance or call [currentPages]. */
    var pages: Int = initialPages
        private set

    @Synchronized
    fun isEmpty(): Boolean = entries.isEmpty()

    @Synchronized
    fun currentPages(): Int = pages

    @Synchronized
    fun snapshotEntries(): Pair<Int, Map<String, Entry>> {
        val copied = LinkedHashMap<String, Entry>(entries.size)
        for ((k, v) in entries) copied[k] = v.copyEntry()
        return pages to copied
    }

    @Synchronized
    fun display(source: String): String = entries[source]?.display ?: source

    @Synchronized
    fun settled(entry: Entry, source: String? = null): Pair<String, Int>? {
        if (entry.hidden) return null
        val pinned = entry.pinned
        if (pinned != null) return pinned to Int.MAX_VALUE
        val top = entry.votes.values.maxOrNull() ?: return null
        if (top < 2) return null
        val tied = entry.votes.filterValues { it == top }.keys.toList()
        if (tied.size == 1) return tied[0] to top
        if (source == null) return null

        val parts = entries.entries.mapNotNull { (inner, innerEntry) ->
            if (inner == source || inner.codePointCount(0, inner.length) < 2 || !source.contains(inner)) {
                return@mapNotNull null
            }
            settled(innerEntry, inner)?.let { unspaced(it.first) }
        }
        val agreeing = tied.map { target ->
            val compact = unspaced(target)
            target to parts.count { compact.contains(it) }
        }
        val best = agreeing.maxOfOrNull { it.second } ?: return null
        if (best <= 0) return null
        val winners = agreeing.filter { it.second == best }
        return if (winners.size == 1) winners[0].first to top else null
    }

    /** Records one page's reply terms; `read == true` contributes 2 votes instead of 1. */
    @Synchronized
    fun record(terms: List<AidokuTerm>) {
        pages += 1
        val counted = HashSet<Pair<String, String>>()
        for (term in terms) {
            val source = normalized(term.source)
            var target = term.target.trim()
            val known = entries[source]?.votes?.keys?.firstOrNull { unspaced(it) == unspaced(target) }
            if (known != null) target = known
            if (source.codePointCount(0, source.length) < 2 || target.isEmpty() ||
                normalized(target) == source || !isName(source) || !isName(target) ||
                !counted.add(source to target)
            ) {
                continue
            }
            val entry = entries.getOrPut(source) { Entry() }
            entry.votes[target] = (entry.votes[target] ?: 0) + if (term.read) 2 else 1
            entry.lastPage = pages
            if (entry.display == null) entry.display = displayForm(term.source, source)
        }
        if (entries.size > MAXIMUM_ENTRIES) {
            fun kept(entry: Entry): Int = when {
                entry.pinned != null || entry.hidden -> 2
                entry.votes.values.any { it >= 2 } -> 1
                else -> 0
            }
            val order = entries.entries.sortedWith(compareBy({ kept(it.value) }, { it.value.lastPage }))
            val dropCount = entries.size - MAXIMUM_ENTRIES
            for (i in 0 until min(dropCount, order.size)) {
                entries.remove(order[i].key)
            }
        }
    }

    @Synchronized
    fun pin(sourceRaw: String, targetRaw: String?) {
        val source = normalized(sourceRaw)
        if (source.isEmpty()) return
        val target = targetRaw?.trim()?.takeIf { it.isNotEmpty() }
        val entry = entries.getOrPut(source) { Entry() }
        entry.pinned = target
        if (entry.display == null) entry.display = displayForm(sourceRaw, source)
        entry.hidden = false
        if (entry.pinned == null && entry.votes.isEmpty()) {
            entries.remove(source)
        }
    }

    @Synchronized
    fun hide(sourceRaw: String, hidden: Boolean) {
        val source = normalized(sourceRaw)
        val entry = entries[source] ?: return
        entry.hidden = hidden
        if (hidden) entry.pinned = null
        if (entry.votes.isEmpty() && entry.pinned == null) {
            entries.remove(source)
        }
    }

    /** Returns up to [MAXIMUM_PER_PAGE] settled terms found in [sources], skipping subsumed sub-names. */
    @Synchronized
    fun page(sources: List<String>): List<AidokuTerm> {
        val text = sources.joinToString("\n") { normalized(it) }
        val found = entries.entries.mapNotNull { (source, entry) ->
            if (!text.contains(source)) return@mapNotNull null
            val s = settled(entry, source) ?: return@mapNotNull null
            AidokuTerm(source, s.first) to s.second
        }
        val kept = found.filter { (term, _) ->
            val compactTerm = unspaced(term.target)
            found.none { (other, _) ->
                other.source != term.source &&
                    other.source.contains(term.source) &&
                    unspaced(other.target).contains(compactTerm)
            }
        }
        return kept.sortedWith(
            compareByDescending<Pair<AidokuTerm, Int>> { it.second }
                .thenByDescending { it.first.source },
        ).take(MAXIMUM_PER_PAGE).map { it.first }
    }

    @Synchronized
    fun toJson(): String {
        val root = JSONObject()
        root.put("pages", pages)
        val entriesObj = JSONObject()
        for ((k, e) in entries) {
            val eo = JSONObject()
            val votesObj = JSONObject()
            e.votes.forEach { (t, c) -> votesObj.put(t, c) }
            eo.put("votes", votesObj)
            eo.put("lastPage", e.lastPage)
            if (e.pinned != null) eo.put("pinned", e.pinned)
            if (e.hidden) eo.put("hidden", true)
            if (e.display != null) eo.put("display", e.display)
            entriesObj.put(k, eo)
        }
        root.put("entries", entriesObj)
        return root.toString()
    }

    companion object {
        const val MAXIMUM_ENTRIES = 5_000
        const val MAXIMUM_PER_PAGE = 20
        const val MAXIMUM_NAME_LENGTH = 24

        private val STRIP_WS_AND_DOTS = Regex("""[\s・·]+""")
        private val LONG_VOWEL_VARIANTS = Regex("""[〜~ｰ−—―‐-]""")

        fun normalized(text: String): String =
            Normalizer.normalize(text, Normalizer.Form.NFKC)
                .replace(STRIP_WS_AND_DOTS, "")
                .replace(LONG_VOWEL_VARIANTS, "ー")

        fun isName(text: String): Boolean {
            val cps = ArrayList<Int>(text.length)
            var i = 0
            while (i < text.length) {
                val cp = text.codePointAt(i)
                cps.add(cp)
                i += Character.charCount(cp)
            }
            if (cps.size > MAXIMUM_NAME_LENGTH) return false
            for (idx in cps.indices) {
                val cp = cps[idx]
                if (!isTerminalPunctuation(cp)) continue
                var nextIdx = idx + 1
                while (nextIdx < cps.size && Character.isWhitespace(cps[nextIdx])) nextIdx++
                val inWord = cp == '.'.code && idx > 0 &&
                    Character.isAlphabetic(cps[idx - 1]) &&
                    nextIdx < cps.size && Character.isAlphabetic(cps[nextIdx])
                if (!inWord) return false
            }
            return true
        }

        /** Marks terms whose reading was printed in ruby on [blocks] (`base=reading`). */
        fun markReadTerms(terms: List<AidokuTerm>, blocks: List<AidokuBlock>): List<AidokuTerm> {
            val bases = blocks.flatMap { it.readings }
                .mapNotNull { entry ->
                    entry.substringBefore('=', missingDelimiterValue = "")
                        .takeIf { it.isNotEmpty() }
                        ?.let(::normalized)
                }
                .filter { it.codePointCount(0, it.length) >= 2 }
            if (bases.isEmpty()) return terms
            return terms.map { term ->
                val src = normalized(term.source)
                val read = src.codePointCount(0, src.length) >= 2 &&
                    bases.any { it.contains(src) || src.contains(it) }
                term.copy(read = read)
            }
        }

        fun fromJson(raw: String): AidokuGlossary {
            val root = JSONObject(raw)
            val pages = root.optInt("pages", 0)
            val entriesObj = root.optJSONObject("entries") ?: return AidokuGlossary(emptyMap(), pages)
            val map = LinkedHashMap<String, Entry>()
            val keys = entriesObj.keys()
            while (keys.hasNext()) {
                val key = keys.next()
                val eo = entriesObj.optJSONObject(key) ?: continue
                val votes = LinkedHashMap<String, Int>()
                val vo = eo.optJSONObject("votes")
                if (vo != null) {
                    val vk = vo.keys()
                    while (vk.hasNext()) {
                        val t = vk.next()
                        votes[t] = vo.optInt(t, 0)
                    }
                }
                map[key] = Entry(
                    votes = votes,
                    lastPage = eo.optInt("lastPage", 0),
                    pinned = if (eo.isNull("pinned")) null else eo.optString("pinned").takeIf { it.isNotEmpty() },
                    hidden = eo.optBoolean("hidden", false),
                    display = if (eo.isNull("display")) null else eo.optString("display").takeIf { it.isNotEmpty() },
                )
            }
            return AidokuGlossary(map, pages)
        }

        private fun unspaced(text: String): String = text.filter { !it.isWhitespace() }

        private fun displayForm(written: String, key: String): String? {
            val collapsed = written.trim().split(Regex("\\s+")).filter { it.isNotEmpty() }.joinToString(" ")
            return if (collapsed.isEmpty() || collapsed == key) null else collapsed
        }

        private fun isTerminalPunctuation(cp: Int): Boolean =
            cp == '.'.code || cp == '!'.code || cp == '?'.code ||
                cp == ','.code || cp == ':'.code || cp == ';'.code ||
                cp == '。'.code || cp == '！'.code || cp == '？'.code ||
                cp == '、'.code || cp == '，'.code || cp == '．'.code ||
                cp == '：'.code || cp == '；'.code || cp == '…'.code ||
                cp == '‥'.code || cp == '⁉'.code || cp == '‼'.code ||
                cp == '⁇'.code || cp == '⁈'.code
    }
}
