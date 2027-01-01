# Independent research audit request for Claude

You are an independent NLP and reproducibility reviewer. Audit BharatDLM using the materials in this handoff. Do not assume the authors' summaries are correct: check formulas, scripts, CSV schemas, metric definitions, pairing, bootstrap estimands, licenses, and branch provenance.

## Required review questions

1. Is the research question narrow, useful, and accurately described as masked text restoration rather than general language generation?
2. Are the two benchmark tracks methodologically separate and reported without mixing metrics?
3. Do the implementation and training objective match the descriptions? Are there hidden evaluation/data leakage risks?
4. Are paired metrics and source-group bootstrap sampling valid? Is the estimand explicit, and are repeated masks / finite seeds handled honestly?
5. Is the entropy-order change a meaningful and novel algorithmic contribution, or an implementation of a known scheduling principle? Identify relevant prior work and avoid unsupported novelty claims.
6. Are comparisons with pretrained MLMs fair enough for the claims made, given token-boundary expansion and different decoding procedures?
7. What claims are supported, unsupported, or need to be softened? Suggest exact safer wording.
8. What minimum new experiment would provide independent evidence without using the already inspected test split?
9. What dataset/model licensing or privacy issues require further action before public release?
10. Is this work ready for an ACL-style paper? Give a candid readiness assessment and prioritized fixes.

## Review constraints

- Treat all current development evidence as exploratory.
- Do not call the entropy result confirmatory, a new SOTA, or a demonstrated general-purpose language model.
- Do not treat three checkpoints or repeated masks as independent test sets.
- Do not infer that equal forward-call counts mean equal total compute.
- Do not interpret script/source-stratified scores causally because corpus and script are confounded.
- Call out missing or conflicting evidence rather than reconciling it silently.

Return a concise report with: (A) critical validity issues, (B) metric/statistical audit, (C) novelty and literature gaps, (D) licensing/reproducibility issues, (E) exact claim edits, and (F) a ranked next-step plan.
