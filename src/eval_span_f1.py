"""
Span-level F1 evaluation with per-entity metrics and PII classification.
"""

import json
import logging
from collections import defaultdict
from src.config import label_is_pii

logger = logging.getLogger(__name__)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)


def load_gold(path):
    """Load gold annotations."""
    gold = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            uid = obj["id"]
            spans = []
            for e in obj.get("entities", []):
                spans.append((e["start"], e["end"], e["label"]))
            gold[uid] = spans
    return gold


def load_pred(path):
    """Load predictions."""
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    pred = {}
    for uid, ents in obj.items():
        spans = []
        for e in ents:
            spans.append((e["start"], e["end"], e["label"]))
        pred[uid] = spans
    return pred


def compute_prf(tp, fp, fn):
    """Compute precision, recall, F1."""
    prec = tp / (tp + fp) if tp + fp > 0 else 0.0
    rec = tp / (tp + fn) if tp + fn > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0
    return prec, rec, f1


def main():
    import argparse
    
    ap = argparse.ArgumentParser(description="Evaluate span-level F1")
    ap.add_argument("--gold", required=True, help="Gold labels (JSONL)")
    ap.add_argument("--pred", required=True, help="Predictions (JSON)")
    args = ap.parse_args()
    
    gold = load_gold(args.gold)
    pred = load_pred(args.pred)
    
    # Collect all labels
    labels = set()
    for spans in gold.values():
        for _, _, lab in spans:
            labels.add(lab)
    
    # Compute per-label metrics
    tp = defaultdict(int)
    fp = defaultdict(int)
    fn = defaultdict(int)
    
    for uid in gold.keys():
        g_spans = set(gold.get(uid, []))
        p_spans = set(pred.get(uid, []))
        
        for span in p_spans:
            if span in g_spans:
                tp[span[2]] += 1
            else:
                fp[span[2]] += 1
        for span in g_spans:
            if span not in p_spans:
                fn[span[2]] += 1
    
    logger.info(f"\n{'='*70}")
    logger.info("Per-Entity Metrics (Span-level F1)")
    logger.info(f"{'='*70}")
    logger.info(f"{'Entity':<20} {'P':<8} {'R':<8} {'F1':<8}")
    logger.info(f"{'-'*70}")
    
    macro_f1_sum = 0.0
    for lab in sorted(labels):
        p, r, f1 = compute_prf(tp[lab], fp[lab], fn[lab])
        logger.info(f"{lab:<20} {p:.3f}    {r:.3f}    {f1:.3f}")
        macro_f1_sum += f1
    
    macro_f1 = macro_f1_sum / max(1, len(labels))
    logger.info(f"{'-'*70}")
    logger.info(f"{'Macro-F1:':<20} {macro_f1:.3f}")
    logger.info(f"{'='*70}\n")
    
    # Compute PII vs non-PII metrics
    pii_tp = pii_fp = pii_fn = 0
    non_tp = non_fp = non_fn = 0
    
    for uid in gold.keys():
        g_spans = gold.get(uid, [])
        p_spans = pred.get(uid, [])
        
        g_pii = set((s, e, "PII") for s, e, lab in g_spans if label_is_pii(lab))
        g_non = set((s, e, "NON") for s, e, lab in g_spans if not label_is_pii(lab))
        p_pii = set((s, e, "PII") for s, e, lab in p_spans if label_is_pii(lab))
        p_non = set((s, e, "NON") for s, e, lab in p_spans if not label_is_pii(lab))
        
        for span in p_pii:
            if span in g_pii:
                pii_tp += 1
            else:
                pii_fp += 1
        for span in g_pii:
            if span not in p_pii:
                pii_fn += 1
        
        for span in p_non:
            if span in g_non:
                non_tp += 1
            else:
                non_fp += 1
        for span in g_non:
            if span not in p_non:
                non_fn += 1
    
    p_pii, r_pii, f1_pii = compute_prf(pii_tp, pii_fp, pii_fn)
    p_non, r_non, f1_non = compute_prf(non_tp, non_fp, non_fn)
    
    logger.info(f"{'='*70}")
    logger.info("PII Classification Metrics")
    logger.info(f"{'='*70}")
    logger.info(f"PII Entities:     P={p_pii:.3f} R={r_pii:.3f} F1={f1_pii:.3f}")
    logger.info(f"Non-PII Entities: P={p_non:.3f} R={r_non:.3f} F1={f1_non:.3f}")
    logger.info(f"{'='*70}\n")


if __name__ == "__main__":
    main()
