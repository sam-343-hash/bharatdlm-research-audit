# Project overview

## Motivation and question

The project asks whether a very small neural model can restore masked Hindi-related text while using a character-level vocabulary and modest CPU resources. Its scientific question is narrow: how does a compact bidirectional masked-character model perform on fixed-span text reconstruction, and which data, corruption, and decoding choices explain its errors?

## Task

Given a normalized text view and a set of hidden Unicode codepoint positions, predict the hidden characters and insert them back into the view. Evaluation uses exact hidden spans and edit-aligned character metrics. This is restoration with visible left and right context, not open-ended generation.

## Model and inference

The reference is a 128-hidden-dimension, four-layer, four-head Transformer encoder, 64-codepoint input view, 876,837 parameters, and a checkpoint-bound 293-symbol character vocabulary. It is trained with independent character masking and a masked-token cross-entropy objective. The original iterative decoder commits high-confidence character predictions over configured denoising steps; the exploratory entropy-order decoder recomputes predictive entropy at each step and uses that order to schedule commits. It does not change weights or the architecture.

## Data and experiments

The corrected group/model-view manifest contains 30,338 training, 1,686 development, and 1,686 test records, derived from PHINC and a streamed subset of the first Hindi IndicCorpV2 shard. The two main results tracks are not interchangeable: (A) the original character-mask development benchmark with 46,994 masked positions; and (B) the common Unicode-span development benchmark with 8,326 masked codepoints. Track B compares BharatDLM, four pretrained Hindi/Indic encoders, and a character 5-gram under shared spans, with different native decoding procedures disclosed.

## Main finding and boundaries

On Track A, the original 128/4 neural model has 27.26% development accuracy, below the train-only bidirectional character 5-gram at 28.66%. On Track B, the 128/4 seed mean is 25.52% edit-aligned accuracy, below all four evaluated transformer competitors and above the character 5-gram at 19.70%. A post-hoc entropy-order decoder increased Track B development edit-aligned accuracy to 26.34% and reduced CER to 74.68%; this remains exploratory. Several training and decoding changes did not help.

The work does not establish general language-generation ability, a new state of the art, or a novel method. A fresh source-disjoint confirmatory evaluation, matched-budget corruption study, and full clean-clone training/benchmark reproduction are not complete. See `CURRENT_RESEARCH_STATE.md`, `FAILED_EXPERIMENTS.md`, and `LIMITATIONS.md`.

## Potential application and future work

Possible downstream uses include constrained text restoration, typo repair, and uncertainty-aware editing, but these uses have not been validated. The next scientific steps are a genuinely source-disjoint test corpus, a preregistered decoder comparison with multiple mask seeds, a controlled training comparison with equal steps and sampling, and human-reviewed error analysis. No downstream deployment claim is justified yet.
