# Model architecture and decoding

## Frozen neural checkpoint

The tested reference has hidden size 128, four Transformer encoder layers, four attention heads, maximum sequence length 64 Unicode codepoints, 876,837 parameters, and an output vocabulary of 293 symbols. The vocabulary contains three special symbols plus 290 character symbols. In the seed-13 checkpoint, 271 character symbols occur in the training-derived encoded 64-codepoint prefixes; 19 listed symbols have zero observed count. These are checkpoint-bound measurements, not a claim that all future input characters are covered.

The implementation uses token and positional embeddings, pre-normalized Transformer encoder layers with feed-forward width four times hidden size, final layer normalization, and a linear vocabulary output. The exact implementation is in the source snapshot and original `tiny_dlmver2.py` at lines 384–412.

## Unicode and vocabulary

The corrected data pipeline applies NFC normalization and constructs the model view as the first 64 Unicode codepoints (`NFC(text)[:64]`) after deterministic model-view deduplication. This is codepoint-level processing, not byte-level processing and not a complete grapheme-aware language representation. A Devanagari grapheme may contain multiple codepoints; some earlier corruption experiments split grapheme clusters, while the later grapheme-safe pilots explicitly addressed that issue. The training vocabulary is checkpoint-derived and has an unknown-token fallback.

## Original iterative decoder

`DiffusionSampler.generate` is the original iterative masked reconstruction path. Across configured denoising steps it obtains logits for unresolved positions, ranks candidate commits using the configured confidence rule, commits a decreasing number of positions, and may apply configured remasking behavior. The sampler is an iterative infiller; it does not generate an unconstrained sequence from scratch. The specific common-span benchmark used the frozen baseline's configured 16-step sampler.

## Entropy-confidence decoder

The exploratory variant recomputes predictive entropy from the current per-position output distribution at each step and uses the resulting confidence order for commit scheduling. It changes the order in which unresolved targets are committed and therefore the subsequent contexts. It does not modify weights, vocabulary, data, or model architecture. Exact code and results are in `research/bharatdlm_rapid_improvement/run_margin_decoders.py` and `MARGIN_DECODER_RESULTS.csv` (method `entropy_confidence_recomputed`).

## Checkpoints and environment

Three 30k-step 128/4 checkpoint hashes are documented in `RUN_METADATA.json` in the rapid-improvement experiment. The reported runtime environment was Python 3.12.14, PyTorch 2.14.1, NumPy 2.2.6, macOS 26.6.2 ARM64, CPU only, eight logical CPUs, and four PyTorch intra-op threads. No CUDA or MPS device was available. The checkpoints are preserved locally but are not included in this handoff archive; redistribution terms must be reviewed separately.
