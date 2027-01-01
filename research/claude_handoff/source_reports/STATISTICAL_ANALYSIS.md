# Statistical analysis

The decoder comparison uses the fixed common-span development set (1,686 records, 8,326 target codepoints per seed) and the same mask manifest. The primary metric uses the benchmark's edit-aligned character count; direct same-position accuracy is reported separately. Source-group bootstrap resampling is stratified by corpus and resamples `(source_corpus, source_group_id)` clusters, preserving every record in a selected cluster and pairing methods on identical records. The same sampled clusters are applied to each of the three finite checkpoint seeds; the point estimate is the mean of the three seed-specific paired differences. This interval captures record/source sampling uncertainty conditional on these trained seeds and this single mask seed, not seed or mask uncertainty. The interval does not make this repeatedly inspected development set an independent test set.

The analysis ran 10,000 percentile replicates with RNG seed 20261231. A record-level bootstrap is shown only as a sensitivity comparator and does not account for within-source dependence. There are 1041 composite source-group clusters (IndicCorpV2: 355, PHINC: 686).

## Paired results

| Method difference | Metric | Estimate | Record bootstrap 95% CI | Source-group bootstrap 95% CI |
|---|---:|---:|---:|---:|
| genuine_margin_order − baseline | micro_accuracy | -0.0007 | [-0.0042, +0.0028] | [-0.0042, +0.0032] |
| genuine_margin_order − baseline | CER | +0.0048 | [+0.0016, +0.0082] | [+0.0013, +0.0081] |
| genuine_margin_order − baseline | exact_span_accuracy | +0.0008 | [-0.0020, +0.0038] | [-0.0020, +0.0039] |
| genuine_margin_order − baseline | space_f1 | -0.0188 | [-0.0257, -0.0118] | [-0.0263, -0.0106] |
| genuine_margin_order − baseline | nonspace_accuracy | +0.0049 | [+0.0008, +0.0089] | [+0.0006, +0.0096] |
| entropy_confidence_recomputed − baseline | micro_accuracy | +0.0082 | [+0.0043, +0.0121] | [+0.0043, +0.0122] |
| entropy_confidence_recomputed − baseline | CER | -0.0111 | [-0.0148, -0.0076] | [-0.0148, -0.0076] |
| entropy_confidence_recomputed − baseline | exact_span_accuracy | +0.0053 | [+0.0022, +0.0085] | [+0.0022, +0.0083] |
| entropy_confidence_recomputed − baseline | space_f1 | +0.0234 | [+0.0165, +0.0305] | [+0.0155, +0.0315] |
| entropy_confidence_recomputed − baseline | nonspace_accuracy | +0.0043 | [-0.0004, +0.0090] | [-0.0004, +0.0089] |

## Seed variability

Training seeds are the finite set 13, 21, and 42. Seed means and sample standard deviations are descriptive and are not folded into the source-group intervals.

| Method | Mean aligned accuracy | Sample SD | Mean CER | Sample SD CER | Mean exact-span accuracy |
|---|---:|---:|---:|---:|---:|
| greedy_argmax_baseline | 0.2552 | 0.0045 | 0.7579 | 0.0043 | 0.0480 |
| genuine_margin_order | 0.2545 | 0.0040 | 0.7628 | 0.0045 | 0.0488 |
| entropy_confidence_recomputed | 0.2634 | 0.0055 | 0.7468 | 0.0058 | 0.0534 |

The margin-order method did not consistently improve the primary metric or CER. Entropy-based confidence recomputation improved edit-aligned character accuracy on all three seeds, while source-group intervals are reported above for uncertainty. The magnitude is small and the analysis is exploratory; no confirmatory claim is warranted. The reranker chose zero external-LM weight in each group-held-out fold, so it made no change to the frozen model's one-pass top-1 output.
