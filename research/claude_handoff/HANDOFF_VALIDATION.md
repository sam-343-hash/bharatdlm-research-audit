# Handoff validation record

## Scope

Documentation and evidence packaging only. No model, checkpoint, dataset, original paper, training run, or benchmark output was modified. No benchmark was rerun for this handoff.

## Verified source facts

- Corrected manifest SHA-256 recomputed as `08ca1a4dfa9ab095a9ebfed6176bb24a29be06d6c9bb0c12f0fdb683758eef77`; CSV parser found 33,710 rows and split counts 30,338/1,686/1,686.
- All three frozen checkpoint files exist and match their recorded SHA-256 values. Each is 3,530,937 bytes.
- Every included source-code snapshot is byte-identical to its original repository source path.
- Track B aggregate values were recomputed from `MODEL_COMPARISON_RESULTS.csv`: NandiBERT 48.21/59.66/32.38%; Hindi ModernBERT 47.84/68.82/32.15%; MuRIL 30.93/75.44/3.08%; IndicBERTv2 32.09/77.77/1.60%; BharatDLM 25.52/75.79/4.80%; character 5-gram 19.70/80.35/0.95% (accuracy/CER/exact span).
- Decoder means and sample SDs were recomputed from nine rows in `MARGIN_DECODER_RESULTS.csv`. The entropy method gives 26.34% mean accuracy (0.55 percentage-point seed SD), 74.68% mean CER (0.58-point SD), 5.34% exact span, and 67.98% space F1.
- Source-group bootstrap rows in `PAIRED_SOURCE_GROUP_BOOTSTRAP.csv` report 10,000 replicates and RNG seed 20261231. The micro-accuracy difference is +0.8167 percentage points with 95% percentile interval +0.4255 to +1.2154 points, rounded in the report to +0.43 to +1.22.
- The source-group interval conditions on three finite trained checkpoints and one mask seed; this is stated throughout the handoff.

## File and security checks

- All required handoff documents and the explicit code-file index are present.
- Aggregate evidence tables contain no text, record ID, or prediction columns.
- Secret-pattern scan found no credential-like match and no `.env` file.
- No raw corpus, per-record predictions, record-linked mask manifests, checkpoint weights, large ledger, or large archive is packaged.
- SHA-256 entries cover all package files except `SHA256SUMS.csv` itself; `ARTIFACT_MANIFEST.csv` records source snapshots, evidence copies, and exclusions.
- The original tracked `bharatdlm-paper/` directory is unchanged (`git diff --exit-code HEAD -- bharatdlm-paper/` passed).

## Git state

The active branch is `codex/claude-research-handoff` at base/HEAD `9498789bfce3dba2cdcb6b03aad2406b4095eab7`. No commit, push, or staging operation was performed. Existing untracked experiment directories, failed runs, cache folders, and `paper_drafts/` remain in place and are not included in the handoff archive.
