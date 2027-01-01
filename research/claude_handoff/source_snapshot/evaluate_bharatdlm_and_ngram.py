import argparse
import csv
import sys
import time
from pathlib import Path

import psutil
import torch

ROOT = Path(__file__).resolve().parents[2]
PROJECT = ROOT / "bharatdlm-reproducibility" / "project" / "outputs" / "v3_mask_robustness"
RESCUE = ROOT / "research" / "one_day_model_rescue"
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(ROOT / "benchmarking" / "baselines"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import tiny_dlmver2 as dlm
from character_baselines import BidirectionalCharacterNGram, MASK, corrupt_view, view
from run_masked_span_benchmark import FIELDS, align_metrics, save_csv


def read_csv(path):
    with open(path, encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def evaluate_ngram(mask_rows, train_rows):
    fit_start = time.perf_counter()
    model = BidirectionalCharacterNGram(5, 0.01).fit(row["text"] for row in train_rows)
    fit_seconds = time.perf_counter() - fit_start
    output = []
    inference_wall = 0.0
    for row in mask_rows:
        item_start = time.perf_counter()
        text = row["text_nfc"]
        start = int(row["common_start"])
        end = int(row["common_end"])
        masked = list(text)
        for position in range(start, end):
            masked[position] = MASK
        predictions = [model.predict(masked, position) for position in range(start, end)]
        prediction = "".join(predictions)
        metrics = align_metrics(row["target_span"], prediction)
        full = text[:start] + prediction + text[end:]
        seconds = time.perf_counter() - item_start
        inference_wall += seconds
        output.append({"model": "char_5gram_bidir", **row, "prediction_span": prediction, "reconstructed_text": full, "mask_token_count": end - start, "tokens_total": 64, "context_retention": 1 - (end - start) / 64, "span_exact": int(prediction == row["target_span"]), "whole_record_exact": int(full == text), **metrics, "inference_seconds": seconds, "batch_size": 1})
    stored_counts = sum(sum(counter.values()) for counter in model.left.context_counts.values()) + sum(sum(counter.values()) for counter in model.right.context_counts.values())
    return output, stored_counts, fit_seconds, inference_wall


def evaluate_dlm(mask_rows, checkpoint, seed):
    device = torch.device("cpu")
    model, state = dlm.load_checkpoint(str(checkpoint), device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    symbols = state["symbols"]
    stoi = {symbol: index for index, symbol in enumerate(symbols)}
    seq_len = int(state["model_config"]["seq_len"])
    sampler = dlm.DiffusionSampler(model, device, symbols, dlm.build_word_flags(symbols), {})
    output = []
    for row in mask_rows:
        text = row["text_nfc"]
        start = int(row["common_start"])
        end = int(row["common_end"])
        encoded = [stoi.get(character, dlm.UNK_ID) for character in text]
        reference = torch.full((seq_len,), dlm.PAD_ID, dtype=torch.long)
        reference[:len(encoded)] = torch.tensor(encoded, dtype=torch.long)
        generated = torch.zeros(seq_len, dtype=torch.bool)
        generated[start:end] = True
        begin = time.perf_counter()
        result = sampler.generate(reference, generated, dlm.SamplerConfig(name="baseline", steps=16), seed=seed)
        prediction = "".join(symbols[token] for token in result.tokens[start:end])
        seconds = time.perf_counter() - begin
        metrics = align_metrics(row["target_span"], prediction)
        full = text[:start] + prediction + text[end:]
        output.append({"model": f"BharatDLM-128/4-seed{seed}", **row, "prediction_span": prediction, "reconstructed_text": full, "mask_token_count": end - start, "tokens_total": len(text), "context_retention": 1 - (end - start) / max(len(text), 1), "span_exact": int(prediction == row["target_span"]), "whole_record_exact": int(full == text), **metrics, "inference_seconds": seconds, "batch_size": 1, "network_calls": result.network_calls, "sequence_evaluations": result.sequence_evaluations})
    return output, parameter_count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default=str(PROJECT / "data" / "group_modelview_v2_manifest.csv"))
    parser.add_argument("--mask-manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seeds", default="13,21,42")
    args = parser.parse_args()
    manifest = read_csv(args.manifest)
    train = [row for row in manifest if row["split"] == "train"]
    mask_rows = read_csv(args.mask_manifest)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    process = psutil.Process()
    all_rows, stored_counts, ngram_fit_seconds, ngram_inference_wall = evaluate_ngram(mask_rows, train)
    resources = [{"model": "char_5gram_bidir", "parameters_actual": 0, "parameter_type": "non-neural sparse count table", "stored_count_events": stored_counts, "device": "cpu", "records": len(all_rows), "network_calls": 0, "sequence_evaluations": 0, "mean_end_to_end_seconds_per_record": ngram_inference_wall / max(len(all_rows), 1), "wall_seconds": ngram_fit_seconds + ngram_inference_wall, "training_fit_seconds": ngram_fit_seconds, "inference_wall_seconds": ngram_inference_wall, "peak_rss_bytes_observed": process.memory_info().rss}]
    for seed in [int(value) for value in args.seeds.split(",") if value]:
        checkpoint = RESCUE / "128h_4l" / f"seed{seed}.pt"
        memory_before = process.memory_info().rss
        rows, parameter_count = evaluate_dlm(mask_rows, checkpoint, seed)
        all_rows.extend(rows)
        resources.append({"model": f"BharatDLM-128/4-seed{seed}", "checkpoint": str(checkpoint.relative_to(ROOT)), "parameters_actual": parameter_count, "parameter_type": "neural parameters", "device": "cpu", "records": len(rows), "network_calls": sum(int(row.get("network_calls", 0)) for row in rows), "sequence_evaluations": sum(int(row.get("sequence_evaluations", 0)) for row in rows), "mean_end_to_end_seconds_per_record": sum(float(row["inference_seconds"]) for row in rows) / max(len(rows), 1), "wall_seconds": sum(float(row["inference_seconds"]) for row in rows), "peak_rss_bytes_observed": max(memory_before, process.memory_info().rss)})
    save_csv(out / "per_record_local_baselines.csv", all_rows, FIELDS)
    resource_fields = list(dict.fromkeys(key for row in resources for key in row))
    save_csv(out / "local_baseline_resource_usage.csv", resources, resource_fields)
    print(f"records_per_model={len(mask_rows)} local_baseline_rows={len(all_rows)}")


if __name__ == "__main__":
    main()
