# Limitations and interpretation

- **Exploratory development evidence:** The development set has informed repeated diagnostics, tuning decisions, and decoder experiments. Bootstrap intervals do not convert it into an independent test.
- **Post-hoc test inspection:** The project test split was inspected in prior project work. Current claims are not confirmatory test claims.
- **Finite seed/mask design:** Three trained checkpoints are a small finite seed set. Entropy analysis uses one mask seed; cluster intervals condition on the checkpoints and mask realization. Training-seed SD and source-group uncertainty are distinct; mask-seed variance is unmeasured.
- **Source dependence and confounding:** IndicCorpV2 and PHINC source group sizes differ, and corpus is confounded with script/content style. One Indic development group is large (122 records), limiting population interpretation.
- **Dataset construction:** IndicCorpV2 was streamed in source order from only its first Hindi shard; segmentation is heuristic. PHINC groups are singletons because no group key was available. Deduplication/model-view truncation may remove or clip useful context.
- **Model scope:** 876,837 parameters and a 293-symbol vocabulary suit a constrained restoration study, not broad language generation. Rare or unseen symbols fall back to unknown. The training prefix observes 271 character symbols; 19 vocabulary character entries have zero observed training-prefix count for the seed-13 vocabulary audit.
- **Benchmark fairness:** Native tokenizer models use token-boundary expansion and one-pass native MLM decoding; BharatDLM uses an iterative character decoder. Same hidden Unicode spans do not make tokenization or compute identical. Equal network calls do not equal total computation.
- **Comparative results:** BharatDLM remains below evaluated transformer competitors on the common-span dev task. The character 5-gram is a narrow task baseline, not a general generation comparator.
- **Reproducibility:** Saved checkpoint inference and development evaluation have been reported as locally tested, but full training reproduction and full benchmark regeneration from a fresh clone have not been demonstrated.
- **Licensing and upstream rights:** Dataset cards provide licenses/terms, but they do not settle all rights or privacy issues inherited from upstream web text. Pretraining overlap cannot be ruled out for pretrained competitors.
- **Novelty:** The method's novelty and priority have not been established by a systematic literature review.
- **Application:** No downstream restoration deployment, user study, or safety evaluation has been conducted.
