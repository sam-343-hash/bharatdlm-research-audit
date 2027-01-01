# Entropy-confidence decoder: exploratory result

## Intervention

The frozen 128/4 checkpoints and common mask targets were retained. At each iterative reconstruction step, the decoder recomputed token predictive entropy from current logits and used the resulting confidence order to schedule commits. No training, architecture, vocabulary, data, or split change occurred. This is a decoder-ordering variant, not a new trained model.

## Aggregate results

| Decoder | Mean edit-aligned accuracy | Seed SD | Mean CER | Seed SD | Exact span | Space F1 | Non-space accuracy | CPU ms/record |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original iterative argmax | 25.52% | 0.45 pp | 75.79% | 0.43 pp | 4.80% | 65.63% | 16.64% | 4.97 |
| Genuine top-1/top-2 margin order | 25.45% | 0.40 pp | 76.28% | 0.45 pp | 4.88% | 63.76% | 17.21% | 4.58 |
| Recomputed entropy confidence | 26.34% | 0.55 pp | 74.68% | 0.58 pp | 5.34% | 67.98% | 16.97% | 4.58 |

Entropy-order accuracy gains by training seed were +0.68, +1.15, and +0.61 percentage points (13, 21, 42). Each decoder used 8,326 network calls and sequence evaluations per seed. Equal forward-call count is not proof of equal total computation. Timing is machine-specific and not a service-level guarantee.

The paired mean accuracy difference was +0.82 percentage points with a source-group 95% percentile interval of +0.43 to +1.22 points. The interval used 10,000 source-stratified cluster bootstrap replicates and RNG seed 20261231. It conditions on three fixed checkpoints, one mask seed, and a repeatedly inspected development set. Training-seed variability is separately reported; mask-seed variability is not estimated. See `STATISTICAL_ANALYSIS.md` and included `PAIRED_SOURCE_GROUP_BOOTSTRAP.csv`.

The frozen model's first-pass top-5 coverage was 50.76%, while first-pass top-1 space frequency was 50.55% against 16.56% target spaces. These are first-pass quantities and differ from final iterative metrics. The entropy variant did not establish a new SOTA, confirmatory improvement, or novelty. It merits independent evaluation on new source-disjoint data with multiple mask seeds.
