# Experiment history and authority

## Historical preparation and split

An earlier 33,733-record sentence-level split was superseded by the corrected 33,710-row group/model-view split. Both remain preserved in the project. Current frozen-checkpoint and benchmark claims use the corrected manifest digest in `DATASET_AND_SPLITS.md`. The earlier split is historical evidence, not a source for current metrics.

## Track A: independent character masking

The development set contains 1,686 records and 46,994 fixed masked positions. The historical 64/2, 3k-step model averaged 18.13%; a 64/2, 30k-step model averaged 19.95%; the 128/4, 30k-step model averaged 27.26%; the training-frequency class-weighted 128/4 averaged 27.04%; and a train-only bidirectional character 5-gram scored 28.66%. These are development results under the original character-mask protocol. The n-gram has not been evaluated on the project test split. Source: `research/one_day_model_rescue/FINAL_EXPERIMENT_SUMMARY.md`.

## Track B: shared Unicode spans

The common-span comparison uses the same 1,686 development records and 8,326 hidden codepoints per run. It includes the three 128/4 checkpoints, NandiBERT, Hindi ModernBERT, MuRIL, IndicBERTv2, and a character 5-gram. The protocol expands initial spans to a shared union of tokenizer boundaries for the pretrained MLMs and uses each model's native decoding; BharatDLM uses its iterative character decoder. This is a separate benchmark from Track A.

## Error analysis and interventions

1. The initial prediction diagnosis found first-pass space argmax frequency near 50.55% against target-space frequency 16.56%, and top-five gold coverage 50.76%. These are first-pass values, not final iterative output values.
2. Training-derived class weighting did not help Track A: 27.04% versus 27.26% unweighted mean accuracy.
3. The earlier stored top-1-confidence CGR path did not change final predictions and increased calls; it is not the same as the later genuine margin decoder.
4. Genuine top-1/top-2 margin ordering did not improve mean primary accuracy and worsened mean CER.
5. The source-group five-fold top-five character n-gram reranker selected weight zero in all folds and matched one-pass output.
6. Contiguous-span training collapsed toward spaces and performed poorly; its training geometry differed from evaluation.
7. A grapheme-safe matched-corruption pilot was lower than the frozen baseline and had severe predicted-space collapse; it used a short 3,372-step budget and profile-conditioned record selection.
8. A/B/C confound screening at 3,372 steps found no credible improvement. A and B had uniform record sampling; C was profile-conditioned and is not a clean causal contrast with B under all setup differences.
9. Latest entropy-confidence recomputation improved common-span development accuracy on all three seeds. It is post-hoc, fixed-mask, and requires independent confirmation.

## Preserving conflicting evidence

The Track A direct masked-position accuracy and Track B edit-aligned accuracy are different metrics. The Track B baseline first-pass logits, one-pass top-1, and final iterative reconstruction also have different scores. The older preliminary split, one-shot predictions, and final iterative outputs must not be silently reconciled. Treat `FINAL_IMPROVEMENT_REPORT.md` in the rapid-improvement directory as the latest summary for the entropy decoder, and retain older reports as historical evidence.
