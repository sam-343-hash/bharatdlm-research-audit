# Common-span development comparison

All values below are Track B development results on 1,686 records and 8,326 shared masked codepoints. They are exploratory, not confirmatory. Values are aggregate seed means where a BharatDLM training seed applies. The source CSV is `research/sota_comparison/MODEL_COMPARISON_RESULTS.csv`; full method and protocol notes are in `COMMON_BENCHMARK_PROTOCOL.md`.

| Model | Edit-aligned character accuracy | CER | Exact span |
|---|---:|---:|---:|
| NandiBERT-150M | 48.21% | 59.66% | 32.38% |
| Hindi ModernBERT | 47.84% | 68.82% | 32.15% |
| MuRIL | 30.93% | 75.44% | 3.08% |
| IndicBERTv2 | 32.09% | 77.77% | 1.60% |
| BharatDLM 128/4, original decoder | 25.52% | 75.79% | 4.80% |
| Bidirectional character 5-gram | 19.70% | 80.35% | 0.95% |

These values do not show BharatDLM beating the pretrained transformers. NandiBERT's measured parameter count is 223,742,464 despite the “150M” benchmark label. Different native tokenizers and decoding paths remain a limitation. The 5-gram's result is a task-specific baseline and is not evidence of general language-generation superiority. The original Track A 28.66% 5-gram score uses another mask protocol and is not comparable to the Track B 19.70% score.
