# Reproducibility guide

## Available artifacts

The public repository at base commit `9498789bfce3dba2cdcb6b03aad2406b4095eab7` includes the committed model implementation and benchmark scaffolding. The latest rapid decoder analyses are uncommitted local artifacts on `codex/bharatdlm-rapid-improvement`; this handoff provides a selected source snapshot and aggregate results so an independent reviewer can inspect the latest method without being told it is already in the public repository.

The relevant exact-run metadata records Python 3.12.14, PyTorch 2.14.1, NumPy 2.2.6, macOS 26.6.2 ARM64 CPU, 8 logical CPUs, 4 PyTorch intra-op threads, and no CUDA/MPS. The pinned lock file is `bharatdlm-reproducibility/project/outputs/v3_mask_robustness/requirements.txt`; consult its install guide before reproducing. The previous local CPU inference and development evaluation checks passed, but that is distinct from a fresh GitHub clone acceptance test.

## What has and has not been reproduced

- Local saved-checkpoint loading and Hindi sample reconstruction: previously reported passing in a fresh local Python environment.
- Development evaluation: previously reported passing (1,686 examples, 18.01% for that specific separate evaluation command/protocol). This number is not the Track A final test score and is not comparable with Track B.
- Full training from scratch: not run as a clean-clone acceptance test.
- Full benchmark regeneration: not run from a fresh clone.
- Latest entropy decoder: analysis code and aggregate results are preserved in the uncommitted local work and source snapshot; this handoff itself does not re-run it.

## Suggested audit procedure

1. Verify `SHA256SUMS.csv` for this package.
2. Confirm each included source snapshot hash against `ARTIFACT_MANIFEST.csv` and inspect the corresponding original repository path.
3. Recompute aggregate tables from the included aggregate CSVs; do not use record-level outputs or the project test split.
4. Audit the decoder implementation and paired bootstrap independently.
5. Treat any new experiment as exploratory unless it uses a genuinely independent source-disjoint evaluation and a prespecified protocol.

The included aggregate CSVs deliberately omit text, record IDs, mask manifests, and per-record predictions.
