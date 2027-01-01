# Current research state

## Verified state at handoff

- A frozen 128/4 character-level reconstruction model exists for training seeds 13, 21, and 42 (30,000 steps each).
- Corrected manifest: 33,710 rows; 30,338 train, 1,686 dev, 1,686 test. SHA-256: `08ca1a4dfa9ab095a9ebfed6176bb24a29be06d6c9bb0c12f0fdb683758eef77`.
- Track A original-mask development benchmark and Track B common-span development benchmark are distinct and must not be merged.
- Four pretrained Hindi/Indic competitors were evaluated on the shared development spans.
- A post-hoc entropy-confidence ordering pass improved the common-span development metric for each of the three frozen seeds. This is promising screening evidence only.
- The original 128/4 checkpoint remains the reference. The entropy decoder changes inference ordering, not the checkpoint.
- Multiple proposed training and decoding changes failed or were inconclusive.
- The original project test split was inspected in earlier work. No current result should be described as confirmatory test evidence.

## Not established

- Matched-budget A/B span-training comparison: unresolved.
- Fresh source-disjoint confirmatory evaluation: not completed.
- Full training reproduction from a fresh clone: not demonstrated.
- Full benchmark regeneration from a fresh clone: not demonstrated.
- Novelty of the entropy-order decoder: not established by a literature review.
- A general-purpose Hindi language model or unrestricted text generator: not established.

## Research readiness

This is a useful reproducibility and diagnostic study in progress, not yet an ACL-ready empirical contribution. The currently defensible contribution is a carefully scoped account of small-model masked reconstruction, controlled benchmark protocols, observed failure modes, and exploratory decoder screening. A paper should emphasize the limitations and avoid a superiority claim.

## Provenance caveat

Latest rapid-improvement artifacts live as untracked local work on the branch `codex/bharatdlm-rapid-improvement` at base `9498789bfce3dba2cdcb6b03aad2406b4095eab7`; they are not committed to the public repository. The handoff branch is also local/uncommitted. Their status is recorded in `BRANCH_AND_COMMIT_PROVENANCE.md`.
