import csv
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "research" / "bharatdlm_improvement" / "baseline" / "baseline_per_position.csv"
OUT = Path(__file__).resolve().parent


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def summarize(rows, seed, dimension, bucket):
    ranks = [int(row["first_target_rank"]) for row in rows]
    n = len(rows)
    gold_space = sum(row["target"] == " " for row in rows)
    pred_space = sum(row["first_top1_prediction"] == " " for row in rows)
    true_space = sum(row["target"] == " " and row["first_top1_prediction"] == " " for row in rows)
    nonspace = [row for row in rows if row["target"] != " "]
    return {
        "training_seed": seed,
        "dimension": dimension,
        "bucket": bucket,
        "positions": n,
        "top1_coverage": sum(rank <= 1 for rank in ranks) / n,
        "top2_coverage": sum(rank <= 2 for rank in ranks) / n,
        "top3_coverage": sum(rank <= 3 for rank in ranks) / n,
        "top5_coverage": sum(rank <= 5 for rank in ranks) / n,
        "outside_top5": sum(rank > 5 for rank in ranks) / n,
        "mean_correct_rank": statistics.mean(ranks),
        "median_correct_rank": statistics.median(ranks),
        "mean_probability_margin_top1_top2": statistics.mean(float(row["first_top1_top2_probability_margin"]) for row in rows),
        "mean_logit_margin_top1_top2": statistics.mean(float(row["first_top1_top2_logit_margin"]) for row in rows),
        "mean_gold_probability": statistics.mean(float(row["first_target_probability"]) for row in rows),
        "mean_prediction_entropy_nats": statistics.mean(float(row["first_entropy_nats"]) for row in rows),
        "target_space_frequency": gold_space / n,
        "argmax_space_frequency": pred_space / n,
        "space_precision": true_space / pred_space if pred_space else 0.0,
        "space_recall": true_space / gold_space if gold_space else 0.0,
        "space_f1": 2 * true_space / (pred_space + gold_space) if pred_space + gold_space else 0.0,
        "nonspace_accuracy": sum(row["target"] == row["first_top1_prediction"] for row in nonspace) / len(nonspace) if nonspace else 0.0,
    }


def main():
    source_rows = read_rows(SOURCE)
    dimensions = {
        "all": lambda row: "all",
        "span_length": lambda row: row["span_length_bucket"],
        "visible_context": lambda row: row["visible_context"],
        "source_corpus": lambda row: row["source_corpus"],
        "target_type": lambda row: row["target_type"],
    }
    output = []
    for seed in sorted({row["training_seed"] for row in source_rows}, key=int):
        seed_rows = [row for row in source_rows if row["training_seed"] == seed]
        for dimension, key_fn in dimensions.items():
            buckets = defaultdict(list)
            for row in seed_rows:
                buckets[key_fn(row)].append(row)
            for bucket, rows in sorted(buckets.items()):
                output.append(summarize(rows, seed, dimension, bucket))
    path = OUT / "TOPK_COVERAGE_RESULTS.csv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    all_rows = [row for row in source_rows]
    aggregate = summarize(all_rows, "pooled_descriptive", "all", "all")
    seed_summaries = [summarize([row for row in source_rows if row["training_seed"] == seed], seed, "all", "all") for seed in ("13", "21", "42")]
    report = [
        "# Baseline prediction diagnosis",
        "",
        "Scope: first-pass probabilities saved by the existing common-span development evaluation for frozen 128/4 checkpoints trained with seeds 13, 21, and 42. This is development analysis only; no held-out test data were read. Each seed has 8,326 matched masked positions. The stored rank is the rank of the gold character among valid character outputs before iterative decoding. It does not imply that a later decoder can recover every candidate without changing context.",
        "",
        "## Top-k answerability",
        "",
        f"Across {len(all_rows)} seed-position observations, pooled descriptive top-1/top-2/top-3/top-5 coverage is {aggregate['top1_coverage']:.3%}/{aggregate['top2_coverage']:.3%}/{aggregate['top3_coverage']:.3%}/{aggregate['top5_coverage']:.3%}. The corresponding seed means are {statistics.mean(x['top1_coverage'] for x in seed_summaries):.3%}/{statistics.mean(x['top2_coverage'] for x in seed_summaries):.3%}/{statistics.mean(x['top3_coverage'] for x in seed_summaries):.3%}/{statistics.mean(x['top5_coverage'] for x in seed_summaries):.3%}. Thus the gold symbol is among the first five candidates for about half of masked positions, while it is the first choice for about 22.8%.",
        "",
        "The evidence supports a bounded candidate-reranking pilot, but not an expectation of broad recovery: roughly half of gold characters are outside top five on the initial masked context. The top-k ceiling applies to this first-pass distribution, not to the iterative final output.",
        "",
        "## Space and context diagnostics",
        "",
        f"The target space frequency is {aggregate['target_space_frequency']:.3%}; first-pass argmax space frequency is {aggregate['argmax_space_frequency']:.3%}. First-pass space precision/recall/F1 are {aggregate['space_precision']:.3%}/{aggregate['space_recall']:.3%}/{aggregate['space_f1']:.3%}; non-space accuracy is {aggregate['nonspace_accuracy']:.3%}. These values describe initial masked-position logits and differ from the final iterative reconstruction metrics.",
        "",
        "Top-five coverage differs by span length and visible context. Use `TOPK_COVERAGE_RESULTS.csv` for per-seed counts and strata. The smallest one-character stratum has only 16 positions per seed and should not be interpreted as stable.",
        "",
        "## Decision",
        "",
        "Proceed with inference-only decoder ordering comparisons and a small training-only character-context reranker pilot on this development benchmark. Keep the existing model/checkpoints immutable. Reranker tuning must use source-group-separated folds, and its out-of-fold aggregate must remain exploratory because this development set has informed many prior model choices. If the gold candidate is absent from top five, reranking cannot repair that position under a top-five candidate restriction.",
        "",
        "## Provenance",
        "",
        f"Source: `{SOURCE.relative_to(ROOT)}`. Input rows: {len(source_rows)}. The source has three checkpoint seeds and a shared mask seed recorded in each row. Results are generated by `diagnose_saved_predictions.py`.",
    ]
    (OUT / "BASELINE_PREDICTION_DIAGNOSIS.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"wrote {path} ({len(output)} strata) and BASELINE_PREDICTION_DIAGNOSIS.md")
    print({key: aggregate[key] for key in ("positions", "top1_coverage", "top2_coverage", "top3_coverage", "top5_coverage", "target_space_frequency", "argmax_space_frequency")})


if __name__ == "__main__":
    main()
