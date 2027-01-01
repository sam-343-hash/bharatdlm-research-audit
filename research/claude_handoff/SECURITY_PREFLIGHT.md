# Security and publication preflight

Scope: every packaged handoff file, including source snapshots, source reports, and aggregate CSVs.

- Secret-pattern scan: **PASS**; credential-like matches: 0.
- `.env` files: 0.
- Aggregate CSVs with text, record ID, or prediction columns: 0.
- Raw PHINC and IndicCorpV2 data: not included.
- Record-level predictions, mask manifests, and reconstruction text examples: not included.
- SQLite run ledger and large archives: not included.
- Checkpoints: not included; hashes are provided for identity only.
- Dataset and checkpoint redistribution cautions are documented in `SOURCE_PROVENANCE_AND_LICENSES.md`.

No secret values are displayed. Any candidate match would be listed only by path and class.
