import csv
import json
import math
import sys
import time
import unicodedata
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
PROJECT = ROOT / "bharatdlm-reproducibility" / "project" / "outputs" / "v3_mask_robustness"
MASKS = ROOT / "research" / "sota_comparison" / "full_dev_seed202" / "mask_manifest_dev_seed202_full.csv"
CHECKPOINTS = ROOT / "research" / "one_day_model_rescue" / "128h_4l"
sys.path.insert(0, str(PROJECT))
import tiny_dlmver2 as dlm


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def distance(left, right):
    old = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        new = [i]
        for j, b in enumerate(right, 1):
            new.append(min(new[-1] + 1, old[j] + 1, old[j - 1] + int(a != b)))
        old = new
    return old[-1]


def align_metrics(gold, prediction):
    n, m = len(gold), len(prediction)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    op = [[""] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        d[i][0], op[i][0] = i, "D"
    for j in range(1, m + 1):
        d[0][j], op[0][j] = j, "I"
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            choices = [(d[i - 1][j - 1] + int(gold[i - 1] != prediction[j - 1]), 0, "M" if gold[i - 1] == prediction[j - 1] else "S"), (d[i - 1][j] + 1, 1, "D"), (d[i][j - 1] + 1, 2, "I")]
            d[i][j], _, op[i][j] = min(choices)
    i, j = n, m
    correct = tp = fp = fn = non_correct = non_total = 0
    while i or j:
        step = op[i][j]
        if step in ("M", "S"):
            a, b = gold[i - 1], prediction[j - 1]
            correct += step == "M"
            if a == " ":
                tp += b == " "
                fn += b != " "
            elif b == " ":
                fp += 1
            else:
                non_total += 1
                non_correct += step == "M"
            i -= 1
            j -= 1
        elif step == "D":
            fn += gold[i - 1] == " "
            non_total += gold[i - 1] != " "
            i -= 1
        else:
            fp += prediction[j - 1] == " "
            j -= 1
    return {"char_correct": correct, "distance": d[n][m], "space_tp": tp, "space_fp": fp, "space_fn": fn, "nonspace_correct": non_correct, "nonspace_total": non_total}


def order(prob, positions, criterion):
    scored = []
    for pos in positions:
        values = prob[pos]
        if criterion == "top1_probability":
            score = float(values.max())
        elif criterion == "top1_top2_margin":
            top = torch.topk(values, 2).values
            score = float(top[0] - top[1])
        elif criterion == "entropy_confidence":
            score = 1 - float(-(values * values.clamp_min(1e-12).log()).sum()) / math.log(values.numel())
        else:
            raise ValueError(criterion)
        scored.append((score, pos))
    return [pos for score, pos in sorted(scored, key=lambda item: (-item[0], item[1]))]


@torch.inference_mode()
def custom_decode(model, reference, start, end, symbols, criterion):
    tokens = reference.clone()
    tokens[start:end] = dlm.MASK_ID
    calls = 0
    for step in range(16):
        positions = [pos for pos in range(start, end) if int(tokens[pos]) == dlm.MASK_ID]
        if not positions:
            break
        logits = model(tokens.unsqueeze(0))[0]
        logits = logits.masked_fill(torch.arange(logits.shape[-1]) < dlm.NUM_SPECIAL, -1e9)
        probability = F.softmax(logits, dim=-1)
        calls += 1
        count = math.ceil(len(positions) / (16 - step))
        for pos in order(probability, positions, criterion)[:count]:
            tokens[pos] = int(probability[pos].argmax())
    prediction = "".join(symbols[int(tokens[pos])] for pos in range(start, end))
    if dlm.MASK_ID in tokens[start:end].tolist():
        raise RuntimeError("unfilled target position")
    return prediction, calls


def metrics(method, seed, rows):
    n = sum(int(row["target_positions"]) for row in rows)
    records = len(rows)
    tp, fp, fn = (sum(int(row[key]) for row in rows) for key in ("space_tp", "space_fp", "space_fn"))
    non_correct = sum(int(row["nonspace_correct"]) for row in rows)
    non_total = sum(int(row["nonspace_total"]) for row in rows)
    return {"method": method, "training_seed": seed, "records": records, "masked_codepoints": n,
            "micro_character_accuracy": sum(int(row["char_correct"]) for row in rows) / n,
            "direct_position_accuracy": sum(int(row["position_correct"]) for row in rows) / n,
            "CER": sum(int(row["edit_distance"]) for row in rows) / n,
            "exact_span_accuracy": sum(int(row["span_exact"]) for row in rows) / records,
            "space_precision": tp / (tp + fp) if tp + fp else 0,
            "space_recall": tp / (tp + fn) if tp + fn else 0,
            "space_f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0,
            "nonspace_accuracy": non_correct / non_total if non_total else 0,
            "network_calls": sum(int(row["network_calls"]) for row in rows),
            "mean_network_calls_per_record": sum(int(row["network_calls"]) for row in rows) / records,
            "mean_CPU_latency_ms_per_record": 1000 * sum(float(row["seconds"]) for row in rows) / records}


def main():
    torch.set_num_threads(4)
    masks = read(MASKS)
    saved = read(ROOT / "research" / "sota_comparison" / "full_dev_seed202" / "per_record_local_baselines.csv")
    summaries, per_record = [], []
    for seed in (13, 21, 42):
        model, state = dlm.load_checkpoint(str(CHECKPOINTS / f"seed{seed}.pt"), torch.device("cpu"))
        symbols = state["symbols"]
        stoi = {char: index for index, char in enumerate(symbols)}
        sampler = dlm.DiffusionSampler(model, torch.device("cpu"), symbols, dlm.build_word_flags(symbols), {})
        seed_rows = []
        for index, meta in enumerate(masks, 1):
            text = unicodedata.normalize("NFC", meta["text_nfc"])
            start, end = int(meta["common_start"]), int(meta["common_end"])
            target = text[start:end]
            if target != meta["target_span"]:
                raise ValueError(f"manifest target mismatch: {meta['record_id']}")
            reference = torch.full((64,), dlm.PAD_ID, dtype=torch.long)
            ids = [stoi.get(char, dlm.UNK_ID) for char in text[:64]]
            reference[:len(ids)] = torch.tensor(ids, dtype=torch.long)
            generated = torch.zeros(64, dtype=torch.bool)
            generated[start:end] = True
            methods = {}
            before = time.perf_counter()
            baseline = sampler.generate(reference, generated, dlm.SamplerConfig(name="baseline", steps=16), seed=seed)
            methods["greedy_argmax_baseline"] = ("".join(symbols[int(baseline.tokens[pos])] for pos in range(start, end)), baseline.network_calls, time.perf_counter() - before)
            for criterion, name in (("top1_top2_margin", "genuine_margin_order"), ("entropy_confidence", "entropy_confidence_recomputed")):
                before = time.perf_counter()
                prediction, calls = custom_decode(model, reference, start, end, symbols, criterion)
                methods[name] = (prediction, calls, time.perf_counter() - before)
            for method, (prediction, calls, elapsed) in methods.items():
                aligned = align_metrics(target, prediction)
                seed_rows.append({"method": method, "training_seed": seed, "record_id": meta["record_id"], "source_corpus": meta["source_corpus"], "source_group_id": meta["source_group_id"], "target_span": target, "prediction_span": prediction, "target_positions": len(target), "char_correct": aligned["char_correct"], "position_correct": sum(a == b for a, b in zip(target, prediction)), "edit_distance": aligned["distance"], "span_exact": int(target == prediction), "space_tp": aligned["space_tp"], "space_fp": aligned["space_fp"], "space_fn": aligned["space_fn"], "nonspace_correct": aligned["nonspace_correct"], "nonspace_total": aligned["nonspace_total"], "network_calls": calls, "seconds": elapsed})
            if index % 500 == 0:
                print(f"seed={seed} records={index}/{len(masks)}", flush=True)
        expected = {row["record_id"]: row["prediction_span"] for row in saved if row["model"] == f"BharatDLM-128/4-seed{seed}"}
        actual = {row["record_id"]: row["prediction_span"] for row in seed_rows if row["method"] == "greedy_argmax_baseline"}
        if expected and expected != actual:
            raise RuntimeError(f"baseline check failed for seed {seed}: {sum(expected.get(key) != actual.get(key) for key in set(expected) | set(actual))} mismatches")
        for method in ("greedy_argmax_baseline", "genuine_margin_order", "entropy_confidence_recomputed"):
            selected = [row for row in seed_rows if row["method"] == method]
            result = metrics(method, seed, selected)
            result["checkpoint_step"] = state["step"]
            summaries.append(result)
            per_record.extend(selected)
            print(json.dumps(result), flush=True)
    out = Path(__file__).resolve().parent
    write(out / "MARGIN_DECODER_RESULTS.csv", summaries)
    write(out / "MARGIN_DECODER_PER_RECORD.csv", per_record)
    print(json.dumps({"records_per_method_seed": len(masks), "baseline_matches_saved_predictions": True, "test_scored": False}))


if __name__ == "__main__":
    main()
