# BharatDLM research handoff for independent review

## What this package is

This is a sanitized research handoff for a critical review of BharatDLM. It summarizes the implementation, data pipeline, benchmark protocols, actual development results, negative experiments, limitations, and provenance. It is not a claim that the work is publication-ready, and it does not contain raw PHINC or IndicCorpV2 data, checkpoint files, the SQLite ledger, per-record predictions, or reconstruction text examples.

BharatDLM is a compact character-level bidirectional masked-reconstruction model for restoring hidden text spans in Hindi-related text. It is not an established general-purpose Hindi LLM or unrestricted text generator.

## Review order

1. Read `CURRENT_RESEARCH_STATE.md` and `LIMITATIONS.md`.
2. Check the two distinct protocols in `BENCHMARK_PROTOCOL.md` before comparing any numbers.
3. Inspect `CODE_FILE_INDEX.csv`, then the source snapshot and `source_reports/` evidence.
4. Audit the claim-to-evidence links in `CLAIM_EVIDENCE_MATRIX.csv`.
5. Use `CLAUDE_RESEARCH_AUDIT_PROMPT.md` for the requested independent review.

## Evidence status

The latest entropy-confidence decoder results are from one repeatedly inspected development set, one mask seed, and three fixed training checkpoints. The source-group bootstrap conditions on those checkpoints and that mask seed. The project test split was previously inspected in earlier work; no result here is a fresh confirmatory test result. The newly prepared handoff branch is local and uncommitted.

The code index identifies original paths and line references. A small byte-preserving source snapshot, selected authoritative reports and run metadata, and a limited set of aggregate, non-record-level CSVs are included for review. File hashes and inclusion decisions are in `ARTIFACT_MANIFEST.csv` and `SHA256SUMS.csv`.

## Exclusions

No corpus downloads, raw text, record-level predictions, human credentials, `.env` files, multi-gigabyte archives, large SQLite ledgers, or checkpoints are included. Checkpoint SHA-256 values and existing repository locations are documented. Redistribution terms for model weights must be checked before public redistribution.

## Current branch

Branch: `codex/claude-research-handoff`  
Base: `9498789bfce3dba2cdcb6b03aad2406b4095eab7`  
No handoff changes have been committed or pushed.
