# Rapid improvement screening protocol

## Frozen comparison

- Checkpoints: `research/one_day_model_rescue/128h_4l/seed13.pt`, `seed21.pt`, and `seed42.pt`; each metadata step is 30,000.
- Evaluation: the saved `full_dev_seed202/mask_manifest_dev_seed202_full.csv`, 1,686 development records and 8,326 Unicode codepoint targets per seed. The underlying text is NFC and the saved target slice is checked against `target_span`.
- Training split: the corrected group/model-view-safe manifest bound to the checkpoint. The reranker count tables use only `train` records from this manifest.
- Test split: not scored.

## Top-k diagnostic

The first-pass masked logits in the saved baseline diagnostics are ranked after the model's three special symbols are excluded, matching the inference decoder. The regenerated top-five candidate artifact computes ranks from frozen checkpoint logits and matches the saved ranks for every seed-record-position key. Coverage is reported by training seed, span length, visible context, source corpus, and target type.

## Decoder comparison

Every method starts from the same reference token IDs and masks the same common span. Each performs at most 16 denoising steps. At each active step, it recomputes model probabilities from the current partially filled sequence and commits `ceil(unresolved_positions / steps_left)` positions. The original method orders by top-one probability; the genuine margin method orders by `p(top1)-p(top2)`; the entropy method orders by normalized entropy confidence. Ties break by position. The baseline must reproduce all previously saved per-record spans exactly before comparisons are accepted.

## Candidate reranking

The one-pass pilot retains each BharatDLM position's top five valid character candidates. A beam of width 32 scores span sequences with model log probabilities and a bidirectional character n-gram count model estimated only from the checkpoint-bound training split. Forward and reverse counts use up to two adjacent codepoints and additive smoothing 0.1. The external score multiplier grid is `{0, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6}`. A deterministic SHA-256 fold assignment maps each composite `(source corpus, source group)` to one of five folds. For each held-out fold, choose the multiplier maximizing edit-aligned character accuracy across the other four folds, pooling the three finite checkpoint seeds; ties choose the smaller multiplier. The held-out fold is then predicted using that selected multiplier. This is development-only tuning and is exploratory.

The reranker is a one-pass variant; it is not presented as the existing iterative decoder. It cannot select a character outside BharatDLM's top five candidates. The selected value zero means the external context score was rejected in each fold.

## Statistics

Paired changes use identical record IDs and targets. The source-group bootstrap is stratified by source corpus and resamples composite source groups, retaining all their records. The same sampled clusters are applied to each of the three seeds, then the three seed-specific effects are averaged. Record bootstrap intervals are included for sensitivity only. The intervals condition on this finite seed set and one mask seed; they do not account for training-seed or mask-seed uncertainty and do not convert repeatedly inspected development data into a fresh test set.
