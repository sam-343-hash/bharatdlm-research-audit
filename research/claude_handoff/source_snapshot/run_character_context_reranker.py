import csv
import hashlib
import json
import math
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
PROJECT = ROOT / "bharatdlm-reproducibility" / "project" / "outputs" / "v3_mask_robustness"
TRAIN_MANIFEST = PROJECT / "data" / "group_modelview_v2_manifest.csv"
MASKS = ROOT / "research" / "sota_comparison" / "full_dev_seed202" / "mask_manifest_dev_seed202_full.csv"
CHECKPOINTS = ROOT / "research" / "one_day_model_rescue" / "128h_4l"
ALPHAS = (0.0, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6)
FOLDS = 5
BEAM_WIDTH = 32
TOP_K = 5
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


def fold_for(source, group):
    token = f"{source}\0{group}".encode("utf-8")
    return int(hashlib.sha256(token).hexdigest()[:8], 16) % FOLDS


def train_lm(lines, symbols):
    valid = set(symbols[dlm.NUM_SPECIAL:])
    counts = [Counter(), Counter(), Counter()]
    totals = [Counter(), Counter(), Counter()]
    for line in lines:
        text = unicodedata.normalize("NFC", line)[:64]
        for index, char in enumerate(text):
            if char not in valid:
                continue
            contexts = ("", text[max(0, index - 1):index], text[max(0, index - 2):index])
            for length, context in enumerate(contexts):
                counts[length][(context, char)] += 1
                totals[length][context] += 1
    return counts, totals, valid


def lm_logprob(model, char, context):
    counts, totals, vocabulary = model
    smoothing = 0.1
    for length in range(min(2, len(context)), -1, -1):
        key = context[-length:] if length else ""
        total = totals[length][key]
        if total:
            return math.log((counts[length][(key, char)] + smoothing) / (total + smoothing * len(vocabulary)))
    return math.log(1.0 / len(vocabulary))


def score_sequence(candidates, left, right, alpha, forward, backward):
    beam = [(0.0, "")]
    for position_candidates in candidates:
        expanded = []
        for score, prefix in beam:
            context = (left + prefix)[-2:]
            for char, model_logprob in position_candidates:
                next_score = score + model_logprob + alpha * lm_logprob(forward, char, context)
                expanded.append((next_score, prefix + char))
        expanded.sort(key=lambda item: (-item[0], item[1]))
        beam = expanded[:BEAM_WIDTH]
    rescored = []
    for score, sequence in beam:
        reverse_score = 0.0
        for index, char in enumerate(sequence):
            following = sequence[index + 1:index + 3] + right
            reverse_score += lm_logprob(backward, char, following[:2])
        rescored.append((score + alpha * reverse_score, sequence))
    return sorted(rescored, key=lambda item: (-item[0], item[1]))[0][1]


def edit_distance(left, right):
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
    return {"char_correct": correct, "distance": d[n][m], "target_length": n, "space_tp": tp, "space_fp": fp, "space_fn": fn, "nonspace_correct": non_correct, "nonspace_total": non_total}


def summarize(seed, method, rows):
    records = len(rows)
    values = [align_metrics(row["target"], row["prediction"]) for row in rows]
    total = sum(item["target_length"] for item in values)
    gold_space = sum(item["space_tp"] + item["space_fn"] for item in values)
    predicted_space = sum(item["space_tp"] + item["space_fp"] for item in values)
    return {"method": method, "training_seed": seed, "records": records, "masked_codepoints": total,
            "micro_character_accuracy": sum(item["char_correct"] for item in values) / total,
            "direct_position_accuracy": sum(sum(a == b for a, b in zip(row["target"], row["prediction"])) for row in rows) / total,
            "CER": sum(item["distance"] for item in values) / total,
            "exact_span_accuracy": sum(row["prediction"] == row["target"] for row in rows) / records,
            "target_space_frequency": gold_space / total,
            "predicted_space_frequency": predicted_space / total,
            "space_precision": sum(item["space_tp"] for item in values) / predicted_space if predicted_space else 0,
            "space_recall": sum(item["space_tp"] for item in values) / gold_space if gold_space else 0,
            "space_f1": 2 * sum(item["space_tp"] for item in values) / (gold_space + predicted_space) if gold_space + predicted_space else 0,
            "nonspace_accuracy": sum(item["nonspace_correct"] for item in values) / max(sum(item["nonspace_total"] for item in values), 1)}


def main():
    torch.set_num_threads(4)
    mask_rows = read(MASKS)
    candidate_rows = []
    prediction_rows = []
    fold_groups = set()
    model_data = {}
    training_digest = None
    for seed in (13, 21, 42):
        checkpoint = CHECKPOINTS / f"seed{seed}.pt"
        args = SimpleNamespace(checkpoint=str(checkpoint), device="cpu", data=None, manifest=str(TRAIN_MANIFEST), variants_file=None)
        context = dlm.build_context(args, need_data=True)
        state = context.state
        if state.get("manifest_sha256") != hashlib.sha256(TRAIN_MANIFEST.read_bytes()).hexdigest():
            raise RuntimeError("training manifest/checkpoint digest mismatch")
        digest = state["split_digests"]["train"]
        if training_digest is not None and digest != training_digest:
            raise RuntimeError("training data differ across frozen checkpoint seeds")
        training_digest = digest
        forward = train_lm(context.data.train_lines, context.symbols)
        backward = train_lm([line[::-1] for line in context.data.train_lines], context.symbols)
        seed_predictions = []
        for item_index, meta in enumerate(mask_rows, 1):
            text = unicodedata.normalize("NFC", meta["text_nfc"])
            start, end = int(meta["common_start"]), int(meta["common_end"])
            target = text[start:end]
            if target != meta["target_span"]:
                raise ValueError(f"manifest target mismatch: {meta['record_id']}")
            ids = [context.stoi.get(char, dlm.UNK_ID) for char in text[:state["model_config"]["seq_len"]]]
            reference = torch.full((state["model_config"]["seq_len"],), dlm.PAD_ID, dtype=torch.long)
            reference[:len(ids)] = torch.tensor(ids, dtype=torch.long)
            noisy = reference.clone()
            noisy[start:end] = dlm.MASK_ID
            with torch.inference_mode():
                logits = context.model(noisy.unsqueeze(0))[0, start:end, dlm.NUM_SPECIAL:]
                log_prob = F.log_softmax(logits, dim=-1)
                values, indexes = torch.topk(log_prob, k=TOP_K, dim=-1)
            candidates = []
            for offset in range(end - start):
                target_id = context.stoi.get(target[offset], dlm.UNK_ID) - dlm.NUM_SPECIAL
                rank = int((logits[offset] > logits[offset, target_id]).sum()) + 1 if target_id >= 0 else -1
                cand = [(context.symbols[int(index) + dlm.NUM_SPECIAL], float(score)) for score, index in zip(values[offset], indexes[offset])]
                candidates.append(cand)
                candidate_rows.append({"training_seed": seed, "record_id": meta["record_id"], "source_corpus": meta["source_corpus"], "source_group_id": meta["source_group_id"], "mask_seed": meta["mask_seed"], "position": start + offset, "target": target[offset], "target_rank": rank, "top5_candidates_json": json.dumps([char for char, score in cand], ensure_ascii=False), "top5_logprobs_json": json.dumps([score for char, score in cand]), "left_visible_context": text[max(0, start - 2):start], "right_visible_context": text[end:min(len(text), end + 2)]})
            left = text[max(0, start - 2):start]
            right = text[end:min(len(text), end + 2)]
            fold = fold_for(meta["source_corpus"], meta["source_group_id"])
            fold_groups.add((meta["source_corpus"], fold, meta["source_group_id"]))
            choices = {}
            for alpha in ALPHAS:
                before = time.perf_counter()
                prediction = score_sequence(candidates, left, right, alpha, forward, backward)
                elapsed = time.perf_counter() - before
                choices[alpha] = (prediction, elapsed)
            seed_predictions.append({"training_seed": seed, "record_id": meta["record_id"], "source_corpus": meta["source_corpus"], "source_group_id": meta["source_group_id"], "fold": fold, "target": target, "choices": choices})
            if item_index % 500 == 0:
                print(f"seed={seed} records={item_index}/{len(mask_rows)}", flush=True)
        model_data[seed] = seed_predictions
        print(f"finished candidate extraction seed={seed}", flush=True)
    fold_selection = {}
    for fold in range(FOLDS):
        training = [row for seed in (13, 21, 42) for row in model_data[seed] if row["fold"] != fold]
        scores = {alpha: sum(sum(a == b for a, b in zip(row["target"], row["choices"][alpha][0])) for row in training) for alpha in ALPHAS}
        best = sorted(ALPHAS, key=lambda alpha: (-scores[alpha], alpha))[0]
        fold_selection[fold] = best
        print(json.dumps({"heldout_fold": fold, "selected_alpha_from_other_source_groups": best, "training_positions": sum(len(row["target"]) for row in training), "fold_accuracy_by_alpha": {str(alpha): scores[alpha] / sum(len(row["target"]) for row in training) for alpha in ALPHAS}}), flush=True)
    result_rows = []
    for seed, predictions in model_data.items():
        baseline = [{**row, "prediction": row["choices"][0.0][0]} for row in predictions]
        oof = [{**row, "prediction": row["choices"][fold_selection[row["fold"]]][0], "selected_alpha": fold_selection[row["fold"]]} for row in predictions]
        result_rows.append(summarize(seed, "frozen_model_top1_one_pass", baseline))
        result_rows.append(summarize(seed, "source_group_5fold_oof_top5_bidirectional_character_ngram_beam32", oof))
        for row in oof:
            prediction_rows.append({"training_seed": seed, "record_id": row["record_id"], "source_corpus": row["source_corpus"], "source_group_id": row["source_group_id"], "fold": row["fold"], "selected_alpha": row["selected_alpha"], "target_span": row["target"], "prediction_span": row["prediction"], "span_exact": int(row["target"] == row["prediction"]), "char_correct": sum(a == b for a, b in zip(row["target"], row["prediction"])), "edit_distance": edit_distance(row["target"], row["prediction"]), "rerank_seconds": row["choices"][row["selected_alpha"]][1]})
        for row in result_rows[-2:]:
            print(json.dumps(row), flush=True)
    out = Path(__file__).resolve().parent
    write(out / "RERANKING_CANDIDATES.csv", candidate_rows)
    write(out / "RERANKING_OOF_PREDICTIONS.csv", prediction_rows)
    write(out / "RERANKING_ABLATIONS.csv", result_rows)
    write(out / "RERANKING_FOLD_SELECTION.csv", [{"heldout_source_group_fold": fold, "selected_alpha": alpha, "beam_width": BEAM_WIDTH, "candidate_top_k": TOP_K} for fold, alpha in sorted(fold_selection.items())])
    counts = Counter((source, fold) for source, fold, group in fold_groups)
    write(out / "RERANKING_FOLD_GROUP_COUNTS.csv", [{"source_corpus": source, "fold": fold, "unique_source_groups": count} for (source, fold), count in sorted(counts.items())])
    print(json.dumps({"manifest_records": len(mask_rows), "candidate_rows": len(candidate_rows), "top_k": TOP_K, "beam_width": BEAM_WIDTH, "train_split_hash": training_digest, "folds": FOLDS, "test_scored": False}))


if __name__ == "__main__":
    main()
