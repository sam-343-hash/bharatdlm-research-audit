# Common masked-span reconstruction protocol

## Status

The 100-record development pilot is an implementation and feasibility pilot, balanced by source corpus. It is not the final score. The full comparison is an exploratory development-set comparison because the project's original test split was already inspected. No hyperparameter selection uses the full development comparison; only code-path and runtime feasibility are checked on the pilot.

## Inputs and pairing

The original corrected manifest is `bharatdlm-reproducibility/project/outputs/v3_mask_robustness/data/group_modelview_v2_manifest.csv` (SHA-256 `08ca1a4dfa9ab095a9ebfed6176bb24a29be06d6c9bb0c12f0fdb683758eef77`). Only rows labelled `dev` are used in the full shared-span comparison. Each model receives the same NFC-normalized first-64-codepoint model view for each row. The same original record IDs and deterministic masking-seed-202 span candidates are paired across every model.

To avoid splitting a Devanagari grapheme, text is normalized to NFC and truncated to the last complete Unicode grapheme cluster that fits within 64 codepoints. A stable SHA-256-derived per-record RNG selects one 1–3-grapheme substring within one non-whitespace word. The seed, record ID, selected half-open offsets, and common half-open offsets are written to the mask manifest.

## Tokenizer boundary adapter

For each fixed candidate span, each of the four frozen tokenizers provides character-offset mappings. The initial candidate is expanded to the union of every overlapping token's codepoint offsets across all four tokenizers, iterating until boundaries are stable. This makes the final hidden Unicode codepoint span and visible Unicode context identical for every tokenizer-based model. Model input IDs for tokens that overlap the common span are replaced with that model's native mask token. A model is not passed the original target token IDs or hidden target characters; the uncorrupted text is retained only by the evaluator as ground truth.

The boundary adapter can enlarge a candidate span beyond its initial 1–3 graphemes. Both candidate and common spans are saved. The number of extra codepoints hidden and per-model masked-token count are reported. Token context-retention is `1 - masked_token_count / unpadded_token_count`; it is not interpreted as a character-retention score.

## Decoding

Each pretrained MLM receives one corrupted sequence and predicts all native masked token positions in one forward pass. Per-position argmax is applied independently to the logits from that same pass. All tokenizer special IDs are excluded from candidate predictions, following fill-mask pipeline behavior. There is no iterative or autoregressive update between masks. Predicted masked-token IDs are decoded together using the model's tokenizer. This is tokenizer-aware native MLM infilling with a shared Unicode span and shared visible text, not an identical character-token prediction protocol.

BharatDLM is evaluated separately on the same final Unicode spans using its seed-specific character vocabulary and its existing baseline diffusion sampler (16 configured steps, deterministic seed derived from the fixed span seed and record ID). It masks exactly the common codepoint positions; unlike the MLMs, the native decoder can make iterative commits. The bidirectional 5-gram uses the original training-only implementation and alpha 0.01 to predict each masked codepoint from visible context. These decoder differences are inherent and are shown with measured latency and call counts rather than concealed.

## Metrics

Metrics are computed on the expanded common masked span. Character edit distance is Levenshtein distance over NFC Unicode codepoints. CER is edit distance divided by gold masked-span codepoint count. Normalized edit similarity is `1 - edit_distance / max(gold_length, prediction_length, 1)`. Exact span accuracy is the proportion of exact predicted strings; whole-record exact match substitutes the decoded span back into the original model view and requires an exact record match. Character accuracy, space precision/recall/F1, and non-space accuracy use a deterministic minimum-edit alignment; insertions and deletions are included in the relevant space denominators. Both source/script strata are reported. Source and script are confounded in the existing corpus and cannot be interpreted as separate causal effects.

Latency is end-to-end evaluation wall time per record with batched model tokenization and forward passes; resource files additionally report batch-forward time, total wall time, parameter count, and observed process RSS. Hardware is CPU-only Apple Silicon, with no GPU. CPU results are machine-specific. Models are fixed zero-shot checkpoints; training-seed variability does not apply to them. The three BharatDLM checkpoint seeds are all evaluated and their finite-sample mean and sample SD are reported separately.

For paired comparisons on the project development set, uncertainty intervals resample source groups with replacement within each source corpus, retaining the same sampled records for both methods. The same record and span remain paired across every method. Repeated masks are not treated as new test examples. These intervals condition on this finite development set, one masking seed, and the fixed external checkpoints; for BharatDLM the bootstrap also conditions on the three reported checkpoints unless seed results are separately displayed. They are exploratory and do not turn development data into a confirmatory test set.

## Fresh test data

No new eligible source-disjoint test corpus was locally available. The official FLORES-200 Hugging Face dataset card states that files require acceptance of access conditions; no account token or accepted conditions were present. The previously inspected project test split is not reused. The final results therefore remain development-only and exploratory. Pretraining overlap with public web text cannot be ruled out for any pretrained checkpoint.

