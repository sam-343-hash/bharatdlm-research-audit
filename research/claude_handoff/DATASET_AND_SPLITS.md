# Dataset, provenance, and split

## Sources

**PHINC** is the LingoIITGN/PHINC Hugging Face dataset, cited as Srivastava and Singh (2020), *PHINC: A Parallel Hinglish Social Media Code-Mixed Corpus for Machine Translation*. The Hub card reports CC BY 4.0; attribution is required. The English translation side was not used. PHINC records have no documented document-group key in this pipeline, so each retained row is its own group. Roman script is not a reliable label for Hinglish.

**AI4Bharat IndicCorpV2 Hindi** uses configuration `indiccorp_v2`, streaming the first Hindi shard `data/hi-1.txt`; the full shard was not downloaded. The Hub card describes data created as part of the work as CC0 and cites Doddapaneni et al. (2023), *Towards Leaving No Indic Language Behind*. This does not resolve every upstream text-rights or privacy issue. The local sample is source-order limited and may be biased.

## Processing

Text is stripped and NFC-normalized. Indic segments were split with danda, `!`, `?`, and source-line boundaries; this is a transparent heuristic, not a linguistically validated sentence segmenter. The model view is the first 64 Unicode codepoints of normalized text. Records are deduplicated on that model view before splitting. Indic source groups use filename plus original line number parsed from the parent identifier. PHINC uses a singleton group per row due missing group metadata.

The corrected split assigns whole source groups after deterministic largest-first placement, using split seed `20261011` and 90/5/5 target proportions. No group crosses train/dev/test. The manifest is `bharatdlm-reproducibility/project/outputs/v3_mask_robustness/data/group_modelview_v2_manifest.csv`, 33,710 rows, SHA-256 `08ca1a4dfa9ab095a9ebfed6176bb24a29be06d6c9bb0c12f0fdb683758eef77`.

| Source | Train records/groups | Dev records/groups | Test records/groups |
|---|---:|---:|---:|
| PHINC | 12,343 / 12,343 | 686 / 686 | 686 / 686 |
| IndicCorpV2 Hindi | 17,995 / 6,500 | 1,000 / 355 | 1,000 / 358 |
| Total records | 30,338 | 1,686 | 1,686 |

## Confounding and caution

In this selected data, IndicCorpV2 contributes Devanagari Hindi and PHINC contributes much of the Roman/code-mixed material. Source corpus and script are therefore confounded. Source-stratified results do not identify a causal script effect. The corrected split fixes documented source-group and model-view leakage, but cannot remove source-order bias in streamed IndicCorpV2, pretraining overlap, or the fact that the project test split has already been inspected in earlier work.

No raw dataset text is copied into this handoff. See `SOURCE_PROVENANCE_AND_LICENSES.md` for citations and redistribution cautions.
