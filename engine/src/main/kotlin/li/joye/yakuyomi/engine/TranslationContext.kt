package li.joye.yakuyomi.engine

import java.nio.ByteBuffer
import java.security.MessageDigest

/**
 * Secret-free identity of translation meaning, rather than a provider or rendering configuration.
 * Only a SHA-256 digest is retained: endpoint, model and credentials never enter this identity.
 * A null context means an implementation cannot promise compatible saved-target reuse.
 */
data class TranslationContext(val semanticFingerprint: String) {
    init {
        require(semanticFingerprint.matches(Regex("[0-9a-f]{64}"))) { "Invalid translation context fingerprint" }
    }

    companion object {
        /** Hash the actual effective prompt, including accepted few-shot messages and language rules. */
        fun fromTranslator(config: TranslatorConfig): TranslationContext =
            fromOptions(config, TranslationPromptOptions.EMPTY)

        internal fun fromOptions(
            config: TranslatorConfig,
            options: TranslationPromptOptions,
        ): TranslationContext = if (!config.aidokuProtocol) {
            fingerprint(
                // Bump when request/response ownership or postprocessing semantics change independently
                // of the prompt. Prompt edits themselves automatically change the digest below.
                listOf("page-translation-exact-ids-v1") +
                    TranslationPrompt.messages(emptyList(), config, options).flatMap { listOf(it.role, it.content) },
            )
        } else {
            fingerprint(
                listOf(
                    "aidoku-page-translation-v1",
                    AidokuTranslationProtocol.LETTERING_POLICY,
                    config.fromLangName,
                    config.toLangName,
                    config.sendPageImage.toString(),
                    config.apiProtocol,
                    options.isEmpty().toString(),
                    options.wireJson(),
                ),
            )
        }

        /**
         * Ordinary recovery/precision tuning preserves targets; explicit horizontal policies differ.
         * Existing helpers retain their uniform-crop contract. Actual OCR passes both explicit policies.
         */
        fun forOcrPolicy(
            ignoreBubble: Int,
            horizontalContextPolicy: HorizontalOcrContextPolicy = HorizontalOcrContextPolicy.LEGACY_16,
            horizontalCropPolicy: HorizontalOcrCropPolicy = HorizontalOcrCropPolicy.UNIFORM,
        ): TranslationContext {
            val fields = listOf(
                "ocr-intentional-filter-v1",
                AnalysisRgb.POLICY_ID,
                ignoreBubble.takeIf { it in 1..50 }?.toString() ?: "0",
            )
            val contextFields = when (horizontalContextPolicy) {
                HorizontalOcrContextPolicy.LEGACY_16 -> fields
                HorizontalOcrContextPolicy.GUARDED_32 ->
                    fields + "horizontal-white-context32-stemmed-ring-fallback16-v1"
                HorizontalOcrContextPolicy.GUARDED_48_DIAGNOSTIC ->
                    fields + "horizontal-white-context48-stemmed-ring-fallback16-diagnostic-v1"
            }
            return fingerprint(
                when (horizontalCropPolicy) {
                    HorizontalOcrCropPolicy.UNIFORM -> contextFields
                    HorizontalOcrCropPolicy.X4_Y2_DIAGNOSTIC ->
                        contextFields + "horizontal-crop-config4-attempt4-x4-y2-diagnostic-v1"
                },
            )
        }

        private const val DEFAULT_FURIGANA_BBOX_PAD = 16

        /** Use actual components, not the potentially different configuration used to assemble them. */
        @JvmOverloads
        fun forPipeline(
            translator: TranslationContext?,
            intentionalFilter: TranslationContext?,
            filterText: String?,
            furiganaBboxPad: Int = DEFAULT_FURIGANA_BBOX_PAD,
            readingDirection: AidokuReadingDirection = AidokuReadingDirection.RIGHT_TO_LEFT,
        ): TranslationContext? {
            if (translator == null || intentionalFilter == null) return null
            val activeFilter = filterText?.takeIf { it.isNotEmpty() }
            val baseFields = listOf(
                "pipeline-target-selection-v1",
                AnalysisRgb.POLICY_ID,
                "aidoku-v2-pipeline-v1",
                // Fresh original-source white analysis can join columns into one complete source.
                // Old pending IDs/targets must restart from the preserved original in the app.
                "vertical-balloon-grouping-white-analysis-enclosure-v2",
                "horizontal-caption-local-reading-order-v1",
                "vertical-column-local-reading-order-v1",
                "furigana-suppression-and-polarity-split-v3",
                translator.semanticFingerprint,
                intentionalFilter.semanticFingerprint,
                // TextFilter's blank/numeric/source-equality rules are covered by this version.
                "text-filter-v1",
                if (activeFilter == null) "absent" else "present",
                activeFilter.orEmpty(),
            )
            var fields = if (furiganaBboxPad == DEFAULT_FURIGANA_BBOX_PAD) {
                baseFields
            } else {
                baseFields + "furigana-bbox-pad=$furiganaBboxPad"
            }
            if (readingDirection != AidokuReadingDirection.RIGHT_TO_LEFT) {
                fields = fields + "reading-direction=${readingDirection.name}"
            }
            return fingerprint(fields)
        }

        private fun fingerprint(fields: List<String>): TranslationContext {
            val digest = MessageDigest.getInstance("SHA-256")
            fields.forEach { field ->
                val bytes = field.toByteArray(Charsets.UTF_8)
                digest.update(ByteBuffer.allocate(Int.SIZE_BYTES).putInt(bytes.size).array())
                digest.update(bytes)
            }
            return TranslationContext(digest.digest().joinToString("") { "%02x".format(it) })
        }
    }
}
