import argparse
import csv
import hashlib
import json
import random
import resource
import statistics
import sys
import time
import unicodedata
from pathlib import Path

import psutil
import regex
import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
PROJECT = ROOT / "bharatdlm-reproducibility" / "project" / "outputs" / "v3_mask_robustness"
MODELS = [
    {"name": "hindi-modernbert", "repo": "kkkamur07/hindi-modernbert", "revision": "6f3c9ca7cc6d2502574dffdf60396c479676a6c0", "license": "Apache-2.0", "trust_remote_code": False, "published_params": 188000000},
    {"name": "MuRIL", "repo": "google/muril-base-cased", "revision": "afd9f36c7923d54e97903922ff1b260d091d202f", "license": "Apache-2.0", "trust_remote_code": False, "published_params": None},
    {"name": "IndicBERTv2-MLM-only", "repo": "ai4bharat/IndicBERTv2-MLM-only", "revision": "8598f13fe52443bc3fc054fcd665944560145b5c", "license": "MIT", "trust_remote_code": False, "published_params": 278000000},
    {"name": "NandiBERT-150M", "repo": "FrontiersMind/NandiBERT-150M", "revision": "d5b5f366e3fd12279613bb5333b0ba37699743a3", "license": "Apache-2.0", "trust_remote_code": True, "published_params": 224000000},
]
FIELDS = ["model", "record_id", "source_corpus", "source_group_id", "script", "mask_seed", "text_nfc", "selected_start", "selected_end", "common_start", "common_end", "target_span", "prediction_span", "reconstructed_text", "mask_token_count", "tokens_total", "context_retention", "extra_context_codepoints_masked", "span_exact", "whole_record_exact", "distance", "char_correct", "target_length", "space_tp", "space_fp", "space_fn", "nonspace_correct", "nonspace_total", "cer", "normalized_edit_similarity", "character_accuracy", "space_precision", "space_recall", "space_f1", "nonspace_accuracy", "inference_seconds", "batch_size"]


def load_rows(path, split):
    with open(path, encoding="utf-8", newline="") as stream:
        return [row for row in csv.DictReader(stream) if row["split"] == split]


def nfc_prefix(text, limit=64):
    text = unicodedata.normalize("NFC", text)
    out = []
    count = 0
    for match in regex.finditer(r"\X", text):
        if count + len(match.group()) > limit:
            break
        out.append(match.group())
        count += len(match.group())
    return "".join(out)


def initial_span(text, record_id, seed):
    words = list(regex.finditer(r"\S+", text))
    eligible = []
    for word in words:
        clusters = list(regex.finditer(r"\X", word.group()))
        if clusters:
            eligible.append((word, clusters))
    if not eligible:
        raise ValueError(f"no maskable word for {record_id}")
    digest = hashlib.sha256(f"{seed}\0{record_id}".encode()).digest()
    rng = random.Random(int.from_bytes(digest[:8], "big"))
    word, clusters = rng.choice(eligible)
    count = rng.randint(1, min(3, len(clusters)))
    start_index = rng.randint(0, len(clusters) - count)
    start = word.start() + clusters[start_index].start()
    end = word.start() + clusters[start_index + count - 1].end()
    return start, end


def token_offsets(tokenizer, text):
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True, truncation=False)
    return [(int(a), int(b)) for a, b in encoded["offset_mapping"] if b > a]


def common_span(text, start, end, tokenizers):
    old = None
    while old != (start, end):
        old = (start, end)
        for tokenizer in tokenizers:
            for left, right in token_offsets(tokenizer, text):
                if left < end and right > start:
                    start = min(start, left)
                    end = max(end, right)
    return start, end


def make_mask_rows(rows, tokenizers, seed):
    results = []
    for row in rows:
        text = nfc_prefix(row["text"])
        if len(text) < 3:
            continue
        start, end = initial_span(text, row["row_id"], seed)
        common_start, common_end = common_span(text, start, end, tokenizers)
        if not (0 <= common_start < common_end <= len(text)):
            raise ValueError(f"invalid common span for {row['row_id']}: {(common_start, common_end)}")
        item = {"record_id": row["row_id"], "source_corpus": row["source_corpus"], "source_group_id": row.get("source_group_id", row["row_id"]), "script": row["script"], "text_nfc": text, "mask_seed": seed, "selected_start": start, "selected_end": end, "common_start": common_start, "common_end": common_end, "selected_span": text[start:end], "target_span": text[common_start:common_end], "extra_context_codepoints_masked": (common_end - common_start) - (end - start)}
        results.append(item)
    return results


def paired_mask_rows(dev_rows, limit, seed):
    by_source = {}
    for row in dev_rows:
        by_source.setdefault(row["source_corpus"], []).append(row)
    for values in by_source.values():
        values.sort(key=lambda item: item["row_id"])
    if limit:
        rng = random.Random(seed)
        selected = []
        names = sorted(by_source)
        base, extra = divmod(limit, len(names))
        for index, name in enumerate(names):
            count = base + int(index < extra)
            choices = by_source[name]
            if count > len(choices):
                raise ValueError(f"pilot request exceeds source rows for {name}")
            selected.extend(rng.sample(choices, count))
        return sorted(selected, key=lambda item: (item["source_corpus"], item["row_id"]))
    return sorted(dev_rows, key=lambda item: (item["source_corpus"], item["row_id"]))


def align_metrics(gold, pred):
    n, m = len(gold), len(pred)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    op = [[""] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        d[i][0], op[i][0] = i, "D"
    for j in range(1, m + 1):
        d[0][j], op[0][j] = j, "I"
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            diag = d[i - 1][j - 1] + int(gold[i - 1] != pred[j - 1])
            choices = [(diag, 0, "M" if gold[i - 1] == pred[j - 1] else "S"), (d[i - 1][j] + 1, 1, "D"), (d[i][j - 1] + 1, 2, "I")]
            d[i][j], _, op[i][j] = min(choices)
    i, j = n, m
    correct = target_spaces = predicted_spaces = tp = fp = fn = nonspace_correct = nonspace_total = 0
    while i or j:
        step = op[i][j]
        if step in ("M", "S"):
            a, b = gold[i - 1], pred[j - 1]
            correct += int(step == "M")
            if a == " ":
                target_spaces += 1
                if b == " ":
                    tp += 1
                else:
                    fn += 1
            elif b == " ":
                fp += 1
            else:
                nonspace_total += 1
                nonspace_correct += int(step == "M")
            predicted_spaces += int(b == " ")
            i -= 1
            j -= 1
        elif step == "D":
            target_spaces += int(gold[i - 1] == " ")
            fn += int(gold[i - 1] == " ")
            nonspace_total += int(gold[i - 1] != " ")
            i -= 1
        else:
            predicted_spaces += int(pred[j - 1] == " ")
            fp += int(pred[j - 1] == " ")
            j -= 1
    precision = tp / predicted_spaces if predicted_spaces else 0.0
    recall = tp / target_spaces if target_spaces else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"distance": d[n][m], "char_correct": correct, "target_length": n, "space_tp": tp, "space_fp": fp, "space_fn": fn, "nonspace_correct": nonspace_correct, "nonspace_total": nonspace_total, "character_accuracy": correct / max(n, 1), "cer": d[n][m] / max(n, 1), "normalized_edit_similarity": 1 - d[n][m] / max(n, m, 1), "space_precision": precision, "space_recall": recall, "space_f1": f1, "nonspace_accuracy": nonspace_correct / nonspace_total if nonspace_total else 0.0}


def save_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default=str(PROJECT / "data" / "group_modelview_v2_manifest.csv"))
    parser.add_argument("--output", required=True)
    parser.add_argument("--split", default="dev")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--seed", type=int, default=202)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--model", action="append", choices=[m["name"] for m in MODELS])
    args = parser.parse_args()
    torch.set_num_threads(4)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = Path(args.manifest)
    selected = paired_mask_rows(load_rows(manifest_path, args.split), args.limit, args.seed)
    tokenizers = {}
    failures = []
    for spec in MODELS:
        if args.model and spec["name"] not in args.model:
            continue
        try:
            tokenizers[spec["name"]] = AutoTokenizer.from_pretrained(spec["repo"], revision=spec["revision"], trust_remote_code=spec["trust_remote_code"], local_files_only=True)
        except Exception as exc:
            failures.append({"model": spec["name"], "stage": "tokenizer_load", "error": repr(exc)})
    active_specs = [spec for spec in MODELS if spec["name"] in tokenizers]
    if not active_specs:
        raise RuntimeError(f"no tokenizer loaded: {failures}")
    mask_rows = make_mask_rows(selected, [tokenizers[s["name"]] for s in active_specs], args.seed)
    mask_path = out / f"mask_manifest_{args.split}_seed{args.seed}_{'pilot' if args.limit else 'full'}.csv"
    mask_fields = ["record_id", "source_corpus", "source_group_id", "script", "mask_seed", "text_nfc", "selected_start", "selected_end", "common_start", "common_end", "selected_span", "target_span", "extra_context_codepoints_masked"]
    save_csv(mask_path, mask_rows, mask_fields)
    result_rows = []
    resource_rows = []
    process = psutil.Process()
    base_rss = process.memory_info().rss
    for spec in active_specs:
        rss_before = process.memory_info().rss
        start_all = time.perf_counter()
        try:
            model = AutoModelForMaskedLM.from_pretrained(spec["repo"], revision=spec["revision"], trust_remote_code=spec["trust_remote_code"], use_safetensors=spec["repo"] in {"kkkamur07/hindi-modernbert", "FrontiersMind/NandiBERT-150M"}, low_cpu_mem_usage=True, local_files_only=True)
            model.to("cpu")
            model.eval()
            parameter_count = sum(parameter.numel() for parameter in model.parameters())
            tok = tokenizers[spec["name"]]
            if tok.mask_token_id is None:
                raise RuntimeError("tokenizer has no mask token")
            special = sorted(set(int(value) for value in tok.all_special_ids))
            peak_rss = process.memory_info().rss
            model_rows = []
            batch_seconds = []
            network_calls = 0
            seq_evals = 0
            for offset in range(0, len(mask_rows), args.batch_size):
                batch = mask_rows[offset:offset + args.batch_size]
                batch_start = time.perf_counter()
                texts = [row["text_nfc"] for row in batch]
                encoding = tok(texts, add_special_tokens=True, return_offsets_mapping=True, padding=True, truncation=True, max_length=512, return_tensors="pt")
                offsets = encoding.pop("offset_mapping")
                input_ids = encoding["input_ids"].clone()
                positions = []
                for index, row in enumerate(batch):
                    current = [pos for pos, (left, right) in enumerate(offsets[index].tolist()) if int(left) < row["common_end"] and int(right) > row["common_start"] and int(right) > int(left)]
                    if not current:
                        raise RuntimeError(f"no token positions for {spec['name']} record {row['record_id']}")
                    positions.append(current)
                    input_ids[index, current] = tok.mask_token_id
                model_inputs = {key: value for key, value in encoding.items() if key in {"input_ids", "attention_mask"}}
                model_inputs["input_ids"] = input_ids
                call_start = time.perf_counter()
                with torch.inference_mode():
                    logits = model(**model_inputs).logits
                    if special:
                        logits[:, :, special] = -torch.inf
                    predicted_ids = logits.argmax(dim=-1)
                elapsed = time.perf_counter() - call_start
                batch_seconds.append(elapsed / len(batch))
                network_calls += 1
                seq_evals += len(batch)
                batch_rows = []
                for index, row in enumerate(batch):
                    pred_text = tok.decode(predicted_ids[index, positions[index]].tolist(), skip_special_tokens=True, clean_up_tokenization_spaces=False)
                    gold = row["target_span"]
                    full = row["text_nfc"][:row["common_start"]] + pred_text + row["text_nfc"][row["common_end"]:]
                    metrics = align_metrics(gold, pred_text)
                    total_tokens = int((encoding["attention_mask"][index] != 0).sum().item())
                    item = {"model": spec["name"], **row, "prediction_span": pred_text, "reconstructed_text": full, "mask_token_count": len(positions[index]), "tokens_total": total_tokens, "context_retention": 1 - len(positions[index]) / max(total_tokens, 1), "span_exact": int(pred_text == gold), "whole_record_exact": int(full == row["text_nfc"]), **metrics, "inference_seconds": 0.0, "batch_size": len(batch)}
                    batch_rows.append(item)
                    peak_rss = max(peak_rss, process.memory_info().rss)
                batch_wall = time.perf_counter() - batch_start
                for item in batch_rows:
                    item["inference_seconds"] = batch_wall / len(batch)
                    model_rows.append(item)
            result_rows.extend(model_rows)
            save_csv(out / f"per_record_{spec['name']}.csv", model_rows, FIELDS)
            resource_rows.append({"model": spec["name"], "repo": spec["repo"], "revision": spec["revision"], "license": spec["license"], "parameters_actual": parameter_count, "parameters_published": spec["published_params"], "device": "cpu", "records": len(model_rows), "network_calls": network_calls, "sequence_evaluations": seq_evals, "wall_seconds": time.perf_counter() - start_all, "mean_end_to_end_seconds_per_record": statistics.mean(row["inference_seconds"] for row in model_rows), "mean_batch_forward_seconds_per_record": statistics.mean(batch_seconds) if batch_seconds else 0.0, "median_batch_forward_seconds_per_record": statistics.median(batch_seconds) if batch_seconds else 0.0, "peak_rss_bytes_observed": peak_rss, "rss_before_model_bytes": rss_before, "rss_delta_bytes": peak_rss - rss_before, "process_base_rss_bytes": base_rss, "max_rss_resource_bytes_process": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
            del model
            del logits
            del encoding
            del input_ids
            del predicted_ids
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
        except Exception as exc:
            failures.append({"model": spec["name"], "stage": "inference", "error": repr(exc)})
        finally:
            import gc
            gc.collect()
    save_csv(out / "per_record_predictions.csv", result_rows, FIELDS)
    save_csv(out / "model_resource_usage.csv", resource_rows, list(resource_rows[0]) if resource_rows else ["model", "error"])
    save_csv(out / "model_failures.csv", failures, ["model", "stage", "error"])
    meta = {"split": args.split, "mask_seed": args.seed, "limit": args.limit, "batch_size": args.batch_size, "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(), "python": sys.version, "torch": torch.__version__, "transformers": __import__("transformers").__version__, "device": "cpu", "models": [{key: spec[key] for key in ("name", "repo", "revision", "license", "trust_remote_code")} for spec in active_specs], "pilot_is_full_evaluation": not bool(args.limit), "candidate_records": len(selected), "completed_model_rows": len(result_rows), "failures": failures}
    (out / "run_metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
