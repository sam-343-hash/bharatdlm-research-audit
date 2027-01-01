import csv
import hashlib
import json
import platform
import random
import statistics
import subprocess
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
MASKS = ROOT / "research" / "sota_comparison" / "full_dev_seed202" / "mask_manifest_dev_seed202_full.csv"
FULL_MANIFEST = ROOT / "bharatdlm-reproducibility" / "project" / "outputs" / "v3_mask_robustness" / "data" / "group_modelview_v2_manifest.csv"
BOOTSTRAPS = 10000
RNG_SEED = 20261231


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def boot_data(rows, unit):
    grouped = defaultdict(list)
    for row in rows:
        key = row["record_id"] if unit == "record" else (row["source_corpus"], row["source_group_id"])
        grouped[key].append(row)
    unit_rows = {}
    for key, values in grouped.items():
        source = values[0]["source_corpus"]
        unique = {}
        for row in values:
            unique[row["record_id"]] = row
        unit_rows[(source, key)] = list(unique.values())
    strata = defaultdict(list)
    for key in unit_rows:
        strata[key[0]].append(key)
    return unit_rows, strata


def run_bootstrap(per_record):
    seed_rows = (13, 21, 42)
    comparisons = ("genuine_margin_order", "entropy_confidence_recomputed")
    metric_names = ("micro_accuracy", "CER", "exact_span_accuracy", "space_f1", "nonspace_accuracy")
    output = []
    rng = np.random.default_rng(RNG_SEED)
    method_rows = {(int(row["training_seed"]), row["record_id"], row["method"]): row for row in per_record}
    for comparison in comparisons:
        for unit in ("record", "group"):
            units, strata = boot_data(per_record, unit)
            unit_keys = list(units)
            unit_index = {key: index for index, key in enumerate(unit_keys)}
            values = np.zeros((len(unit_keys), len(seed_rows), 17), dtype=np.float64)
            for key, records in units.items():
                ui = unit_index[key]
                for row in records:
                    record_id = row["record_id"]
                    for si, seed in enumerate(seed_rows):
                        base = method_rows[(seed, record_id, "greedy_argmax_baseline")]
                        candidate = method_rows[(seed, record_id, comparison)]
                        values[ui, si] += [int(base["target_positions"]), 1, int(base["char_correct"]), int(candidate["char_correct"]), int(base["edit_distance"]), int(candidate["edit_distance"]), int(base["span_exact"]), int(candidate["span_exact"]), int(base["space_tp"]), int(candidate["space_tp"]), int(base["space_fp"]), int(candidate["space_fp"]), int(base["space_fn"]), int(candidate["space_fn"]), int(base["nonspace_correct"]), int(candidate["nonspace_correct"]), int(base["nonspace_total"])]
            point_totals = values.sum(axis=0)
            def calculate(sums):
                estimates = {name: [] for name in metric_names}
                for seed_values in sums:
                    pos, records, bc, cc, bd, cd, be, ce, btp, ctp, bfp, cfp, bfn, cfn, bn, cn, non = seed_values
                    estimates["micro_accuracy"].append((cc - bc) / pos)
                    estimates["CER"].append((cd - bd) / pos)
                    estimates["exact_span_accuracy"].append((ce - be) / records)
                    bf = 2 * btp / (2 * btp + bfp + bfn) if 2 * btp + bfp + bfn else 0
                    cf = 2 * ctp / (2 * ctp + cfp + cfn) if 2 * ctp + cfp + cfn else 0
                    estimates["space_f1"].append(cf - bf)
                    estimates["nonspace_accuracy"].append((cn - bn) / non if non else 0)
                return {name: statistics.mean(seed_estimates) for name, seed_estimates in estimates.items()}, estimates
            point, point_seeds = calculate(point_totals)
            distributions = {name: np.empty(BOOTSTRAPS, dtype=np.float64) for name in metric_names}
            source_indices = {source: np.array([unit_index[key] for key in keys], dtype=np.int64) for source, keys in strata.items()}
            for start in range(0, BOOTSTRAPS, 100):
                stop = min(BOOTSTRAPS, start + 100)
                sums = np.zeros((stop - start, len(seed_rows), 17), dtype=np.float64)
                for indices in source_indices.values():
                    picks = rng.integers(0, len(indices), size=(stop - start, len(indices)))
                    sums += values[indices[picks]].sum(axis=1)
                for local_index, replicate_values in enumerate(sums):
                    batch, _ = calculate(replicate_values)
                    for name in metric_names:
                        distributions[name][start + local_index] = batch[name]
            for name in metric_names:
                low, high = np.quantile(distributions[name], [0.025, 0.975])
                output.append({"comparison": f"{comparison} minus greedy_argmax_baseline", "metric": name, "resampling_unit": "record_id" if unit == "record" else "source_group", "records": 1686, "unique_source_groups": 1041, "training_seed_estimates": json.dumps(point_seeds[name]), "point_estimate_mean_over_three_seeds": point[name], "ci95_percentile_low": float(low), "ci95_percentile_high": float(high), "bootstrap_replicates": BOOTSTRAPS, "rng_seed": RNG_SEED, "corpus_stratified": True})
    return output


def rows_summary(source_path):
    grouped = defaultdict(list)
    for row in read(source_path):
        grouped[row["model"]].append(row)
    out = []
    for model, rows in grouped.items():
        total = sum(int(row["target_length"]) for row in rows)
        tp = sum(int(row["space_tp"]) for row in rows)
        fp = sum(int(row["space_fp"]) for row in rows)
        fn = sum(int(row["space_fn"]) for row in rows)
        out.append({"method": model, "records": len(rows), "positions": total,
                    "accuracy": sum(int(row["char_correct"]) for row in rows) / total,
                    "cer": sum(int(row["distance"]) for row in rows) / total,
                    "exact_span": sum(int(row["span_exact"]) for row in rows) / len(rows),
                    "space_f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0,
                    "nonspace_accuracy": sum(int(row["nonspace_correct"]) for row in rows) / max(sum(int(row["nonspace_total"]) for row in rows), 1),
                    "seconds": statistics.mean(float(row["inference_seconds"]) for row in rows)})
    return out


def benchmark_outputs():
    local = rows_summary(ROOT / "research" / "sota_comparison" / "full_dev_seed202" / "per_record_local_baselines.csv")
    external = rows_summary(ROOT / "research" / "sota_comparison" / "full_dev_seed202" / "per_record_predictions.csv")
    parameters = {"char_5gram_bidir": 0, "BharatDLM-128/4-seed13": 876837, "BharatDLM-128/4-seed21": 876837, "BharatDLM-128/4-seed42": 876837, "hindi-modernbert": 149655232, "MuRIL": 237755045, "IndicBERTv2-MLM-only": 278292880, "NandiBERT-150M": 223742464}
    output = []
    for item in local + external:
        output.append({"method": item["method"], "training_seed": item["method"].rsplit("seed", 1)[1] if "BharatDLM-128/4-seed" in item["method"] else "not_applicable", "split": "development", "records": item["records"], "masked_positions": item["positions"], "micro_character_accuracy": item["accuracy"], "CER": item["cer"], "exact_span_accuracy": item["exact_span"], "space_F1": item["space_f1"], "nonspace_accuracy": item["nonspace_accuracy"], "parameters_actual": parameters.get(item["method"], ""), "mean_CPU_inference_seconds_per_record": item["seconds"], "source_file": "research/sota_comparison/full_dev_seed202/per_record_local_baselines.csv" if item in local else "research/sota_comparison/full_dev_seed202/per_record_predictions.csv", "status": "saved exploratory common-span development result"})
    margin = read(OUT / "MARGIN_DECODER_RESULTS.csv")
    for item in margin:
        output.append({"method": item["method"], "training_seed": item["training_seed"], "split": "development", "records": item["records"], "masked_positions": item["masked_codepoints"], "micro_character_accuracy": item["micro_character_accuracy"], "CER": item["CER"], "exact_span_accuracy": item["exact_span_accuracy"], "space_F1": item["space_f1"], "nonspace_accuracy": item["nonspace_accuracy"], "parameters_actual": 876837, "mean_CPU_inference_seconds_per_record": float(item["mean_CPU_latency_ms_per_record"]) / 1000, "source_file": "research/bharatdlm_rapid_improvement/MARGIN_DECODER_RESULTS.csv", "status": "post-hoc decoder diagnostic; exploratory development result"})
    for item in read(OUT / "RERANKING_ABLATIONS.csv"):
        output.append({"method": item["method"], "training_seed": item["training_seed"], "split": "development", "records": item["records"], "masked_positions": item["masked_codepoints"], "micro_character_accuracy": item["micro_character_accuracy"], "CER": item["CER"], "exact_span_accuracy": item["exact_span_accuracy"], "space_F1": item["space_f1"], "nonspace_accuracy": item["nonspace_accuracy"], "parameters_actual": "876837 + nonparametric training-count tables", "mean_CPU_inference_seconds_per_record": "not measured end-to-end", "source_file": "research/bharatdlm_rapid_improvement/RERANKING_ABLATIONS.csv", "status": "one-pass top-five source-group OOF; alpha zero in every fold"})
    return output


def resource_outputs():
    path = ROOT / "research" / "sota_comparison" / "full_dev_seed202" / "model_resource_usage.csv"
    grouped = defaultdict(list)
    for row in read(path):
        grouped[row["model"]].append(row)
    output = []
    for model, values in grouped.items():
        row = values[0]
        output.append({"method": model, "actual_parameters": row["parameters_actual"], "device": row["device"], "records": row["records"], "forward_calls": row["network_calls"], "sequence_evaluations": row["sequence_evaluations"], "mean_end_to_end_seconds_per_record": row["mean_end_to_end_seconds_per_record"], "peak_rss_bytes_observed": row["peak_rss_bytes_observed"], "measurement_source": str(path.relative_to(ROOT)), "notes": "existing saved measurement; timing setup is as documented in source run metadata"})
    margins = read(OUT / "MARGIN_DECODER_RESULTS.csv")
    for method in ("greedy_argmax_baseline", "genuine_margin_order", "entropy_confidence_recomputed"):
        rows = [row for row in margins if row["method"] == method]
        output.append({"method": method, "actual_parameters": 876837, "device": "CPU", "records": 1686, "forward_calls": 8326, "sequence_evaluations": 8326, "mean_end_to_end_seconds_per_record": statistics.mean(float(row["mean_CPU_latency_ms_per_record"]) / 1000 for row in rows), "peak_rss_bytes_observed": "NOT MEASURED", "measurement_source": "research/bharatdlm_rapid_improvement/MARGIN_DECODER_RESULTS.csv", "notes": "same frozen checkpoint and method-specific actual CPU timing; three training seeds"})
    output.append({"method": "top5_bidirectional_character_ngram_reranker", "actual_parameters": "876837 neural + nonparametric train-only counts", "device": "CPU", "records": 1686, "forward_calls": "one first-pass forward per record", "sequence_evaluations": 1686, "mean_end_to_end_seconds_per_record": "NOT MEASURED end-to-end", "peak_rss_bytes_observed": "NOT MEASURED", "measurement_source": "research/bharatdlm_rapid_improvement/RERANKING_ABLATIONS.csv", "notes": "five-fold OOF selected alpha=0 in all folds; no accepted reranker"})
    return output


def draw_figures(bootstrap):
    figdir = OUT / "PUBLICATION_QUALITY_FIGURES"
    figdir.mkdir(exist_ok=True)
    top = read(OUT / "TOPK_COVERAGE_RESULTS.csv")
    pooled = [row for row in top if row["training_seed"] == "13" and row["dimension"] == "all" and row["bucket"] == "all"]
    keys = ("top1_coverage", "top2_coverage", "top3_coverage", "top5_coverage")
    sizes = (1000, 560)
    bars = []
    for index, key in enumerate(keys):
        value = statistics.mean(float(row[key]) for row in top if row["dimension"] == "all" and row["bucket"] == "all")
        y = 150 + index * 86
        bars.append(f'<text x="80" y="{y+25}" font-size="22">{key.replace("_coverage", "").upper()}</text><rect x="250" y="{y}" width="{700*value:.1f}" height="40" fill="#286090"/><text x="{270+700*value:.1f}" y="{y+28}" font-size="20">{value:.3f}</text>')
    svg = '<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="560" viewBox="0 0 1000 560"><rect width="100%" height="100%" fill="white"/><text x="70" y="60" font-size="28" font-family="Arial">Gold-character top-k coverage (pooled seed-position observations)</text>' + "".join(bars) + '<text x="80" y="520" font-size="18" font-family="Arial">Common-span development set; three frozen training seeds; one fixed mask seed.</text></svg>'
    (figdir / "topk_coverage.svg").write_text(svg, encoding="utf-8")
    methods = ["greedy_argmax_baseline", "genuine_margin_order", "entropy_confidence_recomputed"]
    margin = read(OUT / "MARGIN_DECODER_RESULTS.csv")
    colors = {methods[0]: "#555555", methods[1]: "#c44e52", methods[2]: "#4c9f70"}
    elements = []
    for index, method in enumerate(methods):
        vals = [float(row["micro_character_accuracy"]) for row in margin if row["method"] == method]
        mean = statistics.mean(vals)
        y = 150 + index * 96
        elements.append(f'<text x="70" y="{y+27}" font-size="20">{method}</text><rect x="400" y="{y}" width="{500*mean:.1f}" height="42" fill="{colors[method]}"/><text x="{410+500*mean:.1f}" y="{y+28}" font-size="20">{mean:.3f}</text>')
    svg = '<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="520" viewBox="0 0 1000 520"><rect width="100%" height="100%" fill="white"/><text x="70" y="60" font-size="28" font-family="Arial">Decoder comparison: mean edit-aligned micro accuracy</text>' + "".join(elements) + '<text x="70" y="485" font-size="18" font-family="Arial">Same frozen checkpoints, 1,686 development records, 8,326 masked codepoints per seed.</text></svg>'
    (figdir / "decoder_accuracy.svg").write_text(svg, encoding="utf-8")


def main():
    margins = read(OUT / "MARGIN_DECODER_PER_RECORD.csv")
    boot = run_bootstrap(margins)
    write(OUT / "PAIRED_SOURCE_GROUP_BOOTSTRAP.csv", boot)
    write(OUT / "BENCHMARK_COMPARISON.csv", benchmark_outputs())
    write(OUT / "RESOURCE_COMPARISON.csv", resource_outputs())
    draw_figures(boot)
    seed_stats = defaultdict(list)
    for row in read(OUT / "MARGIN_DECODER_RESULTS.csv"):
        seed_stats[row["method"]].append(row)
    source_counts = Counter(row["source_corpus"] for row in read(MASKS))
    group_counts = defaultdict(set)
    for row in read(MASKS):
        group_counts[row["source_corpus"]].add(row["source_group_id"])
    group_text = ", ".join(f"{source}: {len(groups)}" for source, groups in sorted(group_counts.items()))
    lines = ["# Statistical analysis", "", f"The decoder comparison uses the fixed common-span development set (1,686 records, 8,326 target codepoints per seed) and the same mask manifest. The primary metric uses the benchmark's edit-aligned character count; direct same-position accuracy is reported separately. Source-group bootstrap resampling is stratified by corpus and resamples `(source_corpus, source_group_id)` clusters, preserving every record in a selected cluster and pairing methods on identical records. The same sampled clusters are applied to each of the three finite checkpoint seeds; the point estimate is the mean of the three seed-specific paired differences. This interval captures record/source sampling uncertainty conditional on these trained seeds and this single mask seed, not seed or mask uncertainty. The interval does not make this repeatedly inspected development set an independent test set.", "", f"The analysis ran {BOOTSTRAPS:,} percentile replicates with RNG seed {RNG_SEED}. A record-level bootstrap is shown only as a sensitivity comparator and does not account for within-source dependence. There are {sum(len(groups) for groups in group_counts.values())} composite source-group clusters ({group_text}).", "", "## Paired results", "", "| Method difference | Metric | Estimate | Record bootstrap 95% CI | Source-group bootstrap 95% CI |", "|---|---:|---:|---:|---:|"]
    lookup = {(row["comparison"], row["metric"], row["resampling_unit"]): row for row in boot}
    for method in ("genuine_margin_order", "entropy_confidence_recomputed"):
        for metric in ("micro_accuracy", "CER", "exact_span_accuracy", "space_f1", "nonspace_accuracy"):
            comp = f"{method} minus greedy_argmax_baseline"
            record = lookup[(comp, metric, "record_id")]
            group = lookup[(comp, metric, "source_group")]
            lines.append(f"| {method} − baseline | {metric} | {float(group['point_estimate_mean_over_three_seeds']):+.4f} | [{float(record['ci95_percentile_low']):+.4f}, {float(record['ci95_percentile_high']):+.4f}] | [{float(group['ci95_percentile_low']):+.4f}, {float(group['ci95_percentile_high']):+.4f}] |")
    lines += ["", "## Seed variability", "", "Training seeds are the finite set 13, 21, and 42. Seed means and sample standard deviations are descriptive and are not folded into the source-group intervals.", "", "| Method | Mean aligned accuracy | Sample SD | Mean CER | Sample SD CER | Mean exact-span accuracy |", "|---|---:|---:|---:|---:|---:|"]
    for method, rows in seed_stats.items():
        accuracy = [float(row["micro_character_accuracy"]) for row in rows]
        cer = [float(row["CER"]) for row in rows]
        exact = [float(row["exact_span_accuracy"]) for row in rows]
        lines.append(f"| {method} | {statistics.mean(accuracy):.4f} | {statistics.stdev(accuracy):.4f} | {statistics.mean(cer):.4f} | {statistics.stdev(cer):.4f} | {statistics.mean(exact):.4f} |")
    lines += ["", "The margin-order method did not consistently improve the primary metric or CER. Entropy-based confidence recomputation improved edit-aligned character accuracy on all three seeds, while source-group intervals are reported above for uncertainty. The magnitude is small and the analysis is exploratory; no confirmatory claim is warranted. The reranker chose zero external-LM weight in each group-held-out fold, so it made no change to the frozen model's one-pass top-1 output.", ""]
    (OUT / "STATISTICAL_ANALYSIS.md").write_text("\n".join(lines), encoding="utf-8")
    write_metadata()
    print(f"wrote {len(boot)} paired bootstrap rows and analysis reports")


def write_metadata():
    branch = subprocess.run(["git", "branch", "--show-current"], cwd=ROOT, text=True, capture_output=True).stdout.strip()
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, capture_output=True).stdout.strip()
    checkpoints = {str(path.relative_to(ROOT)): digest(path) for path in sorted((ROOT / "research" / "one_day_model_rescue" / "128h_4l").glob("seed*.pt")) if path.name in {"seed13.pt", "seed21.pt", "seed42.pt"}}
    info = {"branch": branch, "base_commit": commit, "python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__, "platform": platform.platform(), "cpu_count": __import__("os").cpu_count(), "device": "CPU", "cuda_available": torch.cuda.is_available(), "mps_available": bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()), "checkpoint_sha256": checkpoints, "training_manifest_sha256": digest(FULL_MANIFEST), "common_span_mask_manifest_sha256": digest(MASKS), "records": 1686, "masked_codepoints_per_seed": 8326, "training_seeds": [13, 21, 42], "mask_seed": 202, "test_scored": False, "bootstrap_replicates": BOOTSTRAPS, "bootstrap_seed": RNG_SEED, "commands": ["/private/tmp/bharatdlm-rapid-venv/bin/python research/bharatdlm_rapid_improvement/diagnose_saved_predictions.py", "/private/tmp/bharatdlm-rapid-venv/bin/python research/bharatdlm_rapid_improvement/run_margin_decoders.py", "/private/tmp/bharatdlm-rapid-venv/bin/python research/bharatdlm_rapid_improvement/run_character_context_reranker.py", "/private/tmp/bharatdlm-rapid-venv/bin/python -m unittest research/bharatdlm_rapid_improvement.test_decoders -v"]}
    (OUT / "RUN_METADATA.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
