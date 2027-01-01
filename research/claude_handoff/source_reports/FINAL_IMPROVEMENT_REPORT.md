# BharatDLM rapid improvement screening report

## Executive result

The frozen BharatDLM checkpoints and original research artifacts were preserved. This pass did not retrain a model, change architecture, change vocabulary, alter any split, or score the held-out test set. It used only the fixed common-span development manifest: 1,686 records and 8,326 masked codepoints for each of seeds 13, 21, and 42.

The gold character appears in the frozen model's first five candidates for 50.76% of masked positions, and is first for 22.28%. A real top-1/top-2 margin decoder did not help the primary metric on average and worsened CER. Recomputed normalized entropy confidence improved the benchmark's edit-aligned micro accuracy on all three seeds by 0.68, 1.15, and 0.61 percentage points. Mean accuracy moved from 25.52% to 26.34%; mean CER from 75.79% to 74.68%; mean exact-span accuracy from 4.80% to 5.34%.

The improvement is modest and exploratory. The source-group paired interval for mean accuracy difference is +0.43 to +1.22 percentage points, conditional on these three finite training seeds and the one fixed mask seed. It is not confirmatory evidence because the development set has already been inspected during prior model work. The top-five training-only n-gram reranker selected weight zero in each source-group-held-out fold and therefore did not improve BharatDLM.

## Frozen baseline and decoder results

All rows below use the same saved examples, targets, and checkpoint-specific mask. The primary micro accuracy follows the benchmark's edit alignment; direct position accuracy is included to expose alignment-sensitive differences.

| Decoder | Mean accuracy | Seed sample SD | Mean direct position accuracy | Mean CER | Seed sample SD CER | Mean exact-span accuracy | Mean space F1 | Mean non-space accuracy | Mean CPU ms/record |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original iterative argmax baseline | 25.52% | 0.45 pp | 22.76% | 75.79% | 0.43 pp | 4.80% | 65.63% | 16.64% | 4.97 |
| Genuine top-1/top-2 margin ordering | 25.45% | 0.40 pp | 21.86% | 76.28% | 0.45 pp | 4.88% | 63.76% | 17.21% | 4.58 |
| Recomputed entropy confidence | 26.34% | 0.55 pp | 24.23% | 74.68% | 0.58 pp | 5.34% | 67.98% | 16.97% | 4.58 |

Each method used 8,326 network calls and 8,326 sequence evaluations per seed. Timing is a measured single-machine CPU diagnostic, not a portable service-level latency guarantee. Equal forward-call counts alone do not establish equal total computation. Peak RAM was not measured for these new decoder runs.

| Seed | Baseline accuracy | Margin accuracy | Entropy accuracy | Baseline CER | Margin CER | Entropy CER |
|---:|---:|---:|---:|---:|---:|---:|
| 13 | 25.03% | 25.03% | 25.71% | 76.27% | 76.74% | 75.31% |
| 21 | 25.62% | 25.83% | 26.77% | 75.68% | 75.83% | 74.17% |
| 42 | 25.91% | 25.49% | 26.52% | 75.43% | 76.26% | 74.56% |

The genuine margin order is not consistent: its edit-aligned accuracy ties on seed 13, rises slightly on seed 21, and falls on seed 42, while CER is worse for all seeds. Entropy confidence improves accuracy and CER on each seed, but the small differences remain development-set exploratory findings.

## Prediction ranks and space behaviour

Among 24,978 first-pass seed-position observations, top-1, top-2, top-3, and top-5 gold-character coverage is 22.28%, 32.41%, 39.59%, and 50.76%. Coverage is lower for long spans and positions without visible context; the CSV contains the full per-seed breakdown by span length, visible context, corpus, and target type. Since roughly half the gold characters are outside top five, a top-five reranker has a hard candidate ceiling on those positions.

The first-pass argmax chooses space for 50.55% of positions although 16.56% of targets are spaces. This is a first-pass distribution, not the final iterative decoder's predicted-space frequency. The final baseline has mean space F1 65.63%; entropy recomputation raises mean space F1 to 67.98%. Non-space accuracy changes only modestly (16.64% to 16.97%). Per-character and confusion CSVs preserve the detailed results.

## Candidate reranking

The pilot used a width-32 span beam over each frozen model's top-five valid character candidates, scored with BharatDLM log probabilities and a bidirectional character n-gram count model estimated only from the checkpoint-bound training split. A deterministic five-fold grouping kept every source group in one fold and separated PHINC from IndicCorpV2 by corpus. Fold tuning pooled only the four training folds; each selected alpha was evaluated on the held-out fold.

All five folds selected alpha 0.0. The out-of-fold result exactly equals the frozen model's one-pass top-1 output. This is a negative reranking result, not an iterative-decoder improvement. Candidate ranks match the existing saved logit ranks for all 24,978 position keys; zero candidates or gold labels were substituted.

## Source-group uncertainty and limits

The paired bootstrap used 10,000 reproducible replicates (RNG seed 20261231), stratified by source corpus, with 1,041 composite development clusters: 355 IndicCorpV2 groups and 686 PHINC groups. The same cluster draws were applied across training seeds, preserving record pairing. Full record-bootstrap and source-group-bootstrap comparisons appear in `STATISTICAL_ANALYSIS.md` and `PAIRED_SOURCE_GROUP_BOOTSTRAP.csv`.

The entropy decoder's mean paired differences versus baseline are +0.82 percentage points in edit-aligned accuracy (source-group 95% percentile interval +0.43 to +1.22 pp), −1.11 pp CER (−1.48 to −0.76 pp), and +0.53 pp exact-span accuracy (+0.22 to +0.83 pp). These intervals capture source-record sampling conditional on three fixed trained checkpoints and one mask seed. Training-seed standard deviations are reported separately. Masking-seed variability is not estimated here. The 1,686 records are not new independent test sets, and the analysis does not undo previous development-set inspection.

## Benchmark context

The original saved common-span development comparison remains: BharatDLM 128/4 seed mean 25.52%, character 5-gram 19.70%, IndicBERTv2 32.09%, MuRIL 30.93%, Hindi ModernBERT 47.84%, and NandiBERT 48.21%. These saved results use this exploratory development benchmark. BharatDLM remains below all listed transformer competitors; the character 5-gram result does not establish general language-generation superiority. NandiBERT's saved measured parameter count is 223,742,464 even though its benchmark label is NandiBERT-150M.

## Remaining tracks

- Teacher distillation: **NOT RUN**. CUDA and MPS were unavailable. No new NandiBERT revision or local teacher checkpoint hash was verified, and no teacher predictions or pseudo-targets were generated.
- Orthography-aware training: **NOT RUN**. Prior grapheme-safe corruption work is preserved and summarized in `ORTHOGRAPHY_EXPERIMENT_REPORT.md`; this pass trained no representation or objective variant.
- Full training reproduction and full benchmark regeneration: **NOT RUN**.
- The original model and checkpoints remain unchanged.

## Recommendation

The entropy-based decoder is the only candidate in this screening pass that improved the predeclared development primary metric across all three seeds without worsening CER or exact-span accuracy. It is reasonable to retain it as an explicitly post-hoc decoder variant for a future independent evaluation on a newly collected or newly split corpus. Do not call it a confirmed model improvement or select it as a final test-set winner from this repeatedly inspected development set. Do not continue the tested n-gram weight grid: its group-held-out choice was zero in every fold.

## Reproducibility and files

The integrity check covered the 33,710-row corrected manifest and found all 1,686 mask records in development, all 8,326 target positions aligned to the saved text spans, no duplicate result keys, no manifest/result ID mismatches, no source-group split leakage, and zero top-five rank mismatches against the saved baseline diagnostics. The baseline decoder reproduced all three saved checkpoint predictions exactly. The final work is on local branch `codex/bharatdlm-rapid-improvement`, based on `9498789bfce3dba2cdcb6b03aad2406b4095eab7`; nothing was committed or pushed. The original paper and three frozen checkpoints are unchanged.

Exact commands, environment, output validation, failure history, checkpoint SHA-256 values, and manifest digests are recorded in `EXECUTION_LOG.md`, `RUN_METADATA.json`, and `INTEGRITY_VALIDATION.json`. Source-group results, confidence/rank diagnostics, figures, and 30 reconstruction examples are in the neighboring CSV, Markdown, and SVG artifacts. `SHA256SUMS.csv` lists the final artifact hashes for every file except the checksum file itself.
