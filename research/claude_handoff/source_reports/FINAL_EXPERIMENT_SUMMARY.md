# Final experiment summary

## Provenance and environment

- Local branch: codex/one-day-model-rescue
- Starting commit: 9498789bfce3dba2cdcb6b03aad2406b4095eab7
- Corrected manifest SHA-256: 08ca1a4dfa9ab095a9ebfed6176bb24a29be06d6c9bb0c12f0fdb683758eef77
- Split: 30,338 train, 1,686 dev, 1,686 test
- Python 3.12.14, PyTorch 2.14.1, NumPy 2.2.6
- macOS 26.6.2 ARM64 CPU, 8 logical CPUs, 4 Torch intra-op threads
- Original paper directory unchanged; historical checkpoints and results retained

## Development and test accuracy

| Model | Dev seed 13 | Dev seed 21 | Dev seed 42 | Dev mean ± SD | Post-hoc test 13 | Test 21 | Test 42 | Test mean ± SD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Historical 64/2, 3k | 18.29% | 18.23% | 17.86% | 18.13 ± 0.23% | 18.24% | 18.13% | 17.78% | 18.05 ± 0.24% |
| 64/2, 30k | 21.00% | 19.33% | 19.53% | 19.95 ± 0.91% | 20.90% | 19.21% | 19.45% | 19.85 ± 0.91% |
| 128/4, 30k | 27.24% | 27.47% | 27.08% | 27.26 ± 0.20% | 27.24% | 27.38% | 27.04% | 27.22 ± 0.17% |
| 128/4 class-weighted, 30k | 27.19% | 27.23% | 26.70% | 27.04 ± 0.30% | 27.14% | 27.26% | 26.83% | 27.08 ± 0.25% |

The bidirectional character 5-gram scores 28.66% on dev with alpha 0.01 and train-only counts. It was not evaluated on test. All neural development models use the same 1,686 records and 46,994 mask positions. Test analysis is post-hoc because examples were inspected in previous project work. Test metrics were not used to choose the correction.

## Prediction-bias findings

The actual 64-character training prefixes contain 1,704,156 non-special character positions; space is 304,552 (17.87%). Development masked targets are 17.68% spaces. Yet the unweighted 128/4 model predicts spaces for 56.11% of masked positions. Its space precision is 28.51%, recall 90.46%, F1 43.35%, and non-space accuracy 13.69%.

Mean predicted space probability is around 18%, and the output-layer space bias term is modest. Thus the marginal target prior and output bias alone do not explain why argmax chooses space so often. Space contributes only around 7.4% of total unweighted masked CE. The evidence is consistent with ambiguous local context and a top-1 decision problem. More training and capacity each reduced space predictions; this is descriptive and not a causal decomposition.

## One correction experiment

Class weights were derived only from training-prefix frequencies for 271 active character classes. Nineteen character symbols had zero frequency in encoded training prefixes and retained weight 1. The fixed formula was clipped square-root inverse frequency, normalized to arithmetic mean one across active classes; no coefficient search was performed. The 128/4 architecture, training steps, optimizer, and other settings were unchanged. Checkpoint selection used unweighted development masked cross-entropy.

Paired fixed-mask development results:

- Unweighted 128/4: 27.26 ± 0.20% accuracy; CE 2.8311 ± 0.0084; predicted spaces 56.11 ± 1.57%; non-space accuracy 13.69 ± 0.36%; exact spans 23.11 ± 0.34%.
- Class-weighted 128/4: 27.04 ± 0.30%; CE 2.8435 ± 0.0157; predicted spaces 56.48 ± 1.30%; non-space accuracy 13.34 ± 0.49%; exact spans 22.75 ± 0.42%.

The correction did not improve the result. The unweighted 128/4 remains the best current neural dev checkpoint.

## Source-group bootstrap

10,000 source-stratified cluster bootstrap replicates used RNG seed 20261013. The dev split has 355 IndicCorpV2 source groups across 1,000 records, and 686 singleton PHINC groups across 686 records (1,041 total). One IndicCorpV2 group contains 122 records, which limits confidence in a population interpretation.

Class-weighted minus unweighted 128/4 mean paired differences across training seeds:

- Micro accuracy: −0.222 percentage points; 95% cluster interval [−0.337, −0.109].
- Macro record accuracy: −0.369 points; interval [−0.597, −0.159].
- The across-seed SD of the three micro differences is 0.162 points.

These development intervals condition on three saved checkpoint pairs and one fixed mask realization. They are not confirmatory significance evidence. Training-seed variability is reported separately and is not absorbed into the cluster interval. The repeated masks are not treated as independent records.

## Runtime and artifacts

Primary 64/2 30k run times: 257.2, 256.8, and 270.3 seconds. Original 128/4 30k runs: 794.7, 846.0, and 771.2 seconds. Final matched-thread weighted 128/4 runs: 796.5, 782.9, and 762.0 seconds (4 intra-op, 8 inter-op threads). All used CPU. Logs and configs include peak RSS. The preliminary thread-4 correction runs are preserved separately and excluded from final comparisons.

The exact per-seed and per-position outputs, all 12 checkpoint files, source-group bootstrap CSV, class-weight metadata, paper source, and SHA-256 manifest are retained under this directory. The model’s example reconstruction remains wrong: भारत की राजधानी दिल्ली है। becomes भारत की के काया दिल्ली है।. The study is small-scale and does not establish general language-generation ability.
