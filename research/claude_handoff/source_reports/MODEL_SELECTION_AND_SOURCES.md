# Model selection and sources

This is an exploratory comparison of frozen public masked-language-model checkpoints. “Strong” here means an established pretrained Indic or Hindi encoder with a released masked-language-model head; it does not mean that the checkpoint has a published masked-character score. Revisions below are pinned to the Hugging Face commit SHA observed before the pilot. Licenses are the model cards' declarations, not a separate legal review.

| Checkpoint | Model-card architecture and languages | Model-card parameter claim | Model-card license | Revision |
|---|---|---:|---|---|
| `kkkamur07/hindi-modernbert` | ModernBERT MLM; Hindi | about 188M | Apache-2.0 | `6f3c9ca7cc6d2502574dffdf60396c479676a6c0` |
| `google/muril-base-cased` | BERT MLM; 17 Indic languages and transliterated forms | to be recorded from the loaded checkpoint | Apache-2.0 | `afd9f36c7923d54e97903922ff1b260d091d202f` |
| `ai4bharat/IndicBERTv2-MLM-only` | BERT MLM; 23 Indic languages and English | about 278M | MIT | `8598f13fe52443bc3fc054fcd665944560145b5c` |
| `FrontiersMind/NandiBERT-150M` | Nandi encoder MLM; English, 13 Indic languages, Indonesian, Malay, Arabic; supports romanized forms for 11 languages | 146M encoder; 224M parameters including its untied MLM output head | Apache-2.0 | `d5b5f366e3fd12279613bb5333b0ba37699743a3` |

## Availability and loading

Before the pilot, the Hugging Face model APIs returned all four public repositories and pinned revisions. Their model files were available without login. The environment had 16 GiB of free disk at the beginning of the download; the largest inspected weight files were approximately 0.60 GB (Hindi ModernBERT), 0.95 GB (MuRIL), 1.12 GB (IndicBERTv2) and 0.45 GB (NandiBERT). Models are loaded one at a time on CPU. The optional NandiBERT-450M checkpoint was not selected or downloaded.

NandiBERT's pinned repository requires `trust_remote_code=True`. Before using that setting, the pinned `configuration_nandi_encoder.py`, `modeling_nandi_encoder.py` and `tokenization_nandi_encoder.py` were downloaded and inspected. The inspected files import Python, PyTorch, and Transformers components and define model/configuration/tokenizer classes; no subprocess, network client, dynamic `exec`/`eval`, or file-writing behavior was found. The code is still third-party executable model code, so the run pins the repository commit and limits this setting to NandiBERT.

## Published reference scores

Published scores in `PUBLISHED_BENCHMARK_REFERENCE_TABLE.csv` are contextual reference points only. They come from different supervised downstream tasks and are not masked-span reconstruction results. The ModernBERT card's comparison row reports Hindi Naamapadam NER F1 and Hindi MASSIVE intent Macro-F1 for MuRIL and IndicBERTv2 alongside the Hindi ModernBERT checkpoint. NandiBERT's card reports a seven-task Indic benchmark average. No score from these references is converted to masked-character accuracy, CER, or span accuracy.

## Source links

- [Hindi ModernBERT model card](https://huggingface.co/kkkamur07/hindi-modernbert) — Apache-2.0 declaration, architecture, parameter count, release details, and project-reported fine-tuned task scores.
- [MuRIL model card](https://huggingface.co/google/muril-base-cased) — Apache-2.0 declaration and supported-use/model details.
- [IndicBERTv2 MLM-only model card](https://huggingface.co/ai4bharat/IndicBERTv2-MLM-only) — MIT declaration and the checkpoint selected for loading.
- [IndicBERT v2/IndicCorp paper](https://aclanthology.org/2023.acl-long.693/) — peer-reviewed ACL 2023 paper; these paper results do not constitute our masked-span evaluation.
- [NandiBERT-150M model card](https://huggingface.co/FrontiersMind/NandiBERT-150M) — Apache-2.0 declaration, architecture, checkpoint-size distinction, usage and project-reported benchmark table.
- [MuRIL paper](https://arxiv.org/abs/2103.10730) — model-family research paper; task results are reported in the model card/source referenced in the reference CSV.
- [FLORES-200 dataset card](https://huggingface.co/datasets/facebook/flores) and [official archived repository](https://github.com/facebookresearch/flores) — the official public dataset files are currently gated behind an access-conditions screen; no credentials or terms were supplied in this environment.

