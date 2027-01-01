# Open research questions

1. Does the entropy-order decoder retain its gain on a new source-disjoint Hindi/Hinglish corpus, with multiple independently chosen masks and a preregistered primary metric?
2. How much variance comes from training seeds versus mask seeds? The current decoder interval conditions on a single mask seed.
3. Can a genuinely controlled, matched-budget comparison isolate corruption geometry from record sampling and random-stream differences?
4. Which errors reflect insufficient context, Unicode/grapheme representation, script/source confounding, or decoder scheduling?
5. Does a calibrated confidence criterion improve exact-span and non-space reconstruction without trade-offs under an independent evaluation?
6. Is the entropy-order rule novel relative to prior masked diffusion / iterative infilling literature? No novelty claim is made until a systematic literature review is completed.
7. What are the licensing, pretraining overlap, and privacy constraints of source corpora and pretrained competitors?
8. Can another researcher reproduce checkpoint loading and inference from a clean clone, and separately reproduce training and all benchmark runs? Only local inference and a development evaluation were previously reported as passing; full training and full benchmark regeneration remain unverified.
9. How should Roman-script Hinglish be identified without conflating script and corpus source?
10. Which human-reviewed reconstruction errors matter for an actual restoration use case?
