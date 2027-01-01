# Execution log

## Environment

- Branch: `codex/bharatdlm-rapid-improvement`.
- Base commit: `9498789bfce3dba2cdcb6b03aad2406b4095eab7`.
- Python: 3.12.14.
- PyTorch: 2.14.1; NumPy: 2.2.6.
- Hardware: Apple Silicon CPU, 8 logical CPU count, four PyTorch intra-op threads; CUDA and MPS unavailable.
- Isolated environment: `/private/tmp/bharatdlm-rapid-venv`.
- Checkpoints and the original paper directory were not edited.

## Commands and outcomes

Environment setup, completed successfully:

```sh
/opt/homebrew/bin/python3.12 -m venv /private/tmp/bharatdlm-rapid-venv
/private/tmp/bharatdlm-rapid-venv/bin/python -m pip install --upgrade pip
/private/tmp/bharatdlm-rapid-venv/bin/python -m pip install -r requirements-lock-py312.txt
```

1. `/private/tmp/bharatdlm-rapid-venv/bin/python research/bharatdlm_rapid_improvement/diagnose_saved_predictions.py` — passed; generated 66 top-k strata and the baseline diagnosis.
2. `/private/tmp/bharatdlm-rapid-venv/bin/python research/bharatdlm_rapid_improvement/run_margin_decoders.py` — final no-gradient run passed for all 3 seeds × 3 methods; each method-seed cell has 1,686 records and 8,326 masked codepoints. Baseline predictions matched the saved local baseline predictions for all records and seeds. Each method used 8,326 network calls per seed.
3. `/private/tmp/bharatdlm-rapid-venv/bin/python research/bharatdlm_rapid_improvement/run_character_context_reranker.py` — final run passed; 24,978 candidate-position rows, five source-group folds, each fold selected alpha 0.0; 5,058 OOF record rows.
4. `/private/tmp/bharatdlm-rapid-venv/bin/python research/bharatdlm_rapid_improvement/analyze_rapid_results.py` — passed; generated 10,000 record bootstrap and 10,000 source-group bootstrap replicates for each paired decoder comparison and metric, seed 20261231.
5. `/private/tmp/bharatdlm-rapid-venv/bin/python research/bharatdlm_rapid_improvement/validate_outputs.py` — passed; no unmatched IDs, target mismatch, duplicate result keys, rank mismatch, or group/split leakage.
6. `/private/tmp/bharatdlm-rapid-venv/bin/python research/bharatdlm_rapid_improvement/build_diagnostics.py` — passed; generated source-stratified, span/context-stratified, per-character, confusion, and 30 reconstruction examples.
7. `/private/tmp/bharatdlm-rapid-venv/bin/python research/bharatdlm_rapid_improvement/test_decoders.py -v` — 3 tests passed.

## Preserved failed attempts and corrections

- The first decoder run enabled autograd in the custom methods. Its predictions matched the final no-gradient run, but its latency values are not used. Its CSVs are preserved under `logs/MARGIN_DECODER_FIRST_RUN_AUTOGRAD_TIMING*.csv`.
- The first test command `/private/tmp/bharatdlm-rapid-venv/bin/python -m unittest research.bharatdlm_rapid_improvement.test_decoders -v` failed because the test could not import `run_margin_decoders` from its local directory. A direct test-file invocation then exposed a mistaken helper name; the next invocation exposed a probability example whose margin did not reverse the order. After fixing the local import and example, the documented direct command passed 3/3.
- One reranker analysis attempt imported the larger benchmark module and failed because `psutil` was absent from the isolated environment. The final implementation contains the benchmark's alignment metric directly and does not need `psutil`.
- One reranker run completed candidate inference and fold selection but stopped while formatting summary rows due a missing `target_length` field. It wrote no final reranker result set for that run. The corrected full reranker run completed successfully; its fold selections and output counts are validated.

No failed training run occurred because no training was launched.
