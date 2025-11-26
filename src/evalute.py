# src/evaluate_full.py

import json
import logging
import os
import time
import numpy as np
from collections import defaultdict
from tqdm import tqdm
import torch
from transformers import AutoTokenizer

from src.config import ID2LABEL, label_is_pii
from src.model import load_model_for_inference

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')


def load_jsonl(path):
    data = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip(): continue
            obj = json.loads(line)
            uid = obj["id"]
            entities = obj.get("entities", []) or obj.get("predictions", [])
            data[uid] = [(e["start"], e["end"], e["label"]) for e in entities]
    return data


def compute_span_metrics(gold_dict, pred_dict):
    tp = defaultdict(int)
    fp = defaultdict(int)
    fn = defaultdict(int)
    all_labels = set()

    for uid in gold_dict:
        g_set = set(gold_dict[uid])
        p_set = set(pred_dict.get(uid, []))
        all_labels.update(l for _, _, l in g_set)

        for span in p_set:
            if span in g_set:
                tp[span[2]] += 1
            else:
                fp[span[2]] += 1
        for span in g_set:
            if span not in p_set:
                fn[span[2]] += 1

    results = {}
    macro_f1 = 0.0
    pii_f1 = 0.0
    pii_tp = pii_fp = pii_fn = 0

    for label in sorted(all_labels):
        p = tp[label] / (tp[label] + fp[label]) if (tp[label] + fp[label]) > 0 else 0.0
        r = tp[label] / (tp[label] + fn[label]) if (tp[label] + fn[label]) > 0 else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        results[label] = (p, r, f1)
        macro_f1 += f1

        if label_is_pii(label):
            pii_tp += tp[label]
            pii_fp += fp[label]
            pii_fn += fn[label]
            pii_f1 += f1

    macro_f1 /= len(all_labels) if all_labels else 1
    pii_prec = pii_tp / (pii_tp + pii_fp) if (pii_tp + pii_fp) > 0 else 0.0
    pii_rec  = pii_tp / (pii_tp + pii_fn) if (pii_tp + pii_fn) > 0 else 0.0
    pii_f1   = 2 * pii_prec * pii_rec / (pii_prec + pii_rec) if (pii_prec + pii_rec) > 0 else 0.0

    return {
        "per_entity": results,
        "macro_f1": macro_f1,
        "pii_precision": pii_prec,
        "pii_recall": pii_rec,
        "pii_f1": pii_f1,
        "overall_span_f1": macro_f1
    }


@torch.no_grad()
def measure_latency(model, tokenizer, texts, device="cpu", batch_size=32, max_length=256):
    model.eval()
    latencies = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        enc = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt"
        ).to(device)

        start = time.perf_counter()
        _ = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
        end = time.perf_counter()

        batch_time = end - start
        per_sample = batch_time / len(batch)
        latencies.extend([per_sample] * len(batch))

    latencies_ms = np.array(latencies) * 1000
    p50 = float(np.percentile(latencies_ms, 50))
    p95 = float(np.percentile(latencies_ms, 95))
    return p50, p95, latencies_ms.mean()


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", default="out")
    parser.add_argument("--gold", required=True, help="data/dev.jsonl or data/test.jsonl")
    parser.add_argument("--pred", required=True, help="predictions.jsonl")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--batch_size", type=int, default=32)
    args = parser.parse_args()

    logger.info("Loading model and tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model = load_model_for_inference(
        args.model_dir,
        device=args.device,
        use_half_precision=(args.device == "cuda")
    )

    logger.info("Loading gold and predictions...")
    gold = load_jsonl(args.gold)
    pred = load_jsonl(args.pred)

    texts = []
    with open(args.gold, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                texts.append(json.loads(line)["text"])

    logger.info("Computing span metrics...")
    metrics = compute_span_metrics(gold, pred)

    logger.info("Measuring inference latency...")
    p50, p95, avg = measure_latency(
        model, tokenizer, texts,
        device=args.device,
        batch_size=args.batch_size
    )

    # Final report
    logger.info("\n" + "="*80)
    logger.info("FINAL LEADERBOARD METRICS")
    logger.info("="*80)
    logger.info(f"Overall Span Macro-F1      : {metrics['overall_span_f1']:.4f}")
    logger.info(f"PII-only F1                : {metrics['pii_f1']:.4f}")
    logger.info(f"PII Precision              : {metrics['pii_precision']:.4f}")
    logger.info(f"p50 Latency (ms)           : {p50:.2f}")
    logger.info(f"p95 Latency (ms)           : {p95:.2f}  →  {'PASS' if p95 <= 20.0 else 'FAIL'} (must ≤20ms)")
    logger.info(f"Average Latency (ms)       : {avg:.2f}")
    logger.info("="*80)

    # Detailed per-entity table
    logger.info("\nPer-Entity Span F1")
    logger.info("-"*60)
    logger.info(f"{'Entity':<20} {'P':<6} {'R':<6} {'F1':<6}")
    logger.info("-"*60)
    for label, (p, r, f1) in metrics["per_entity"].items():
        marker = " (PII)" if label_is_pii(label) else ""
        logger.info(f"{label:<20} {p:.3f}  {r:.3f}  {f1:.3f}{marker}")
    logger.info("-"*60)


if __name__ == "__main__":
    main()