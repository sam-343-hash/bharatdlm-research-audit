# Source provenance and licensing

## Data

- PHINC: LingoIITGN/PHINC dataset card reports CC BY 4.0. Cite Srivastava and Singh (2020), *PHINC: A Parallel Hinglish Social Media Code-Mixed Corpus for Machine Translation*, WNUT 2020, https://aclanthology.org/2020.wnut-1.7/. Attribution and license notice are required for any redistribution of permitted derivatives. No raw PHINC records are included here.
- IndicCorpV2: AI4Bharat IndicCorpV2 dataset card describes data created as part of the work as CC0 and cites Doddapaneni et al. (2023), *Towards Leaving No Indic Language Behind*, ACL 2023, https://aclanthology.org/2023.acl-long.693/. No raw records are included. The broad upstream provenance of web text may not be fully resolvable from the card.

## Code and checkpoints

Code snapshot files are copied byte-for-byte from the listed repository paths; source path, size, and SHA-256 are recorded in `ARTIFACT_MANIFEST.csv`. This handoff does not add new external code. The existing repository license, model-specific terms, and upstream dependency licenses still apply.

The three frozen checkpoint SHA-256 values (seed 13: `dca6f5d989441f142bec171bc9095bcfe0d03a6b59b99aca9b65e213718b31cf`; seed 21: `5ffb27a4c8e7e18d3730eaf436dff3ddef88bed7861b8121c73f785b89042f74`; seed 42: `eb7502b94077f42f18d7ac45c41e44bd96840dd53eea56f06b96304226f0fbfc`) are provided for identity checks only. Checkpoint files are excluded from the handoff archive. Before redistributing weights, verify the project license, training data permissions, and any pretrained upstream terms.

## Competitor models

The common-span benchmark used published pretrained Hindi/Indic models. Their own model cards and licenses govern weight and output redistribution. This handoff includes only aggregate metrics and model names, not their weights or record-level predictions. The “NandiBERT-150M” alias is retained from the benchmark while the measured parameter count is documented as 223,742,464.

## Sensitive material excluded

No raw dataset rows, record-level predictions, mask manifests, examples containing corpus text, credentials, `.env` files, large SQLite ledger, or large archive is included. Aggregated metric tables do not contain record IDs or text. `ARTIFACT_MANIFEST.csv` makes the boundary auditable.
