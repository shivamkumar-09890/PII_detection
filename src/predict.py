"""
Final, fully-working inference script for IITB PII-NER assignment
→ Works on CPU and GPU
→ No FP16 on input_ids
→ Correct .jsonl output
→ Properly sorts utt_XXXX IDs
"""

import json
import logging
import os
import re
from tqdm import tqdm
import torch
from transformers import AutoTokenizer

from src.config import ID2LABEL, INFERENCE_CONFIG, label_is_pii
from src.model import load_model_for_inference

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)


def bio_to_spans(text: str, offsets, label_ids):
    spans = []
    current_label = current_start = current_end = None

    for (start, end), label_id in zip(offsets, label_ids):
        if start == 0 and end == 0:
            continue
        label = ID2LABEL.get(int(label_id), "O")

        if label == "O":
            if current_label is not None:
                spans.append((current_start, current_end, current_label))
                current_label = None
            continue

        try:
            prefix, ent_type = label.split("-", 1)
        except ValueError:
            continue

        if prefix == "B":
            if current_label is not None:
                spans.append((current_start, current_end, current_label))
            current_label = ent_type
            current_start = start
            current_end = end
        elif prefix == "I":
            if current_label == ent_type:
                current_end = end
            else:
                if current_label is not None:
                    spans.append((current_start, current_end, current_label))
                current_label = ent_type
                current_start = start
                current_end = end

    if current_label is not None:
        spans.append((current_start, current_end, current_label))

    return spans


def predict_batch(texts, tokenizer, model, max_length=256, device="cpu"):
    enc = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_offsets_mapping=True,
        return_tensors="pt",
    )

    input_ids = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)

    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        pred_ids = outputs.logits.argmax(dim=-1).cpu().tolist()

    predictions = []
    for text, pred_seq, offset_seq in zip(texts, pred_ids, enc["offset_mapping"]):
        spans = bio_to_spans(text, offset_seq.tolist(), pred_seq)
        entities = [
            {"start": int(s), "end": int(e), "label": lbl, "pii": bool(label_is_pii(lbl))}
            for s, e, lbl in spans
        ]
        predictions.append(entities)
    return predictions


def main():
    import argparse
    parser = argparse.ArgumentParser(description="PII NER Inference")
    parser.add_argument("--model_dir", default="out", help="Model directory")
    parser.add_argument("--model_name", default=None)
    parser.add_argument("--input", default="data/test.jsonl", help="Input file")
    parser.add_argument("--output", default="predictions.jsonl", help="Output file")
    parser.add_argument("--batch_size", type=int, default=INFERENCE_CONFIG.get("batch_size", 32))
    parser.add_argument("--max_length", type=int, default=INFERENCE_CONFIG.get("max_length", 256))
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    args = parser.parse_args()

    logger.info("="*60)
    logger.info("PII NER Inference - FINAL VERSION")
    logger.info("="*60)
    logger.info(f"Device : {args.device.upper()}")
    logger.info(f"Model  : {args.model_dir}")
    logger.info(f"Input  : {args.input} → Output : {args.output}")

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_dir if args.model_name is None else args.model_name
    )
    model = load_model_for_inference(
        args.model_dir,
        device=args.device,
        use_half_precision=(args.device == "cuda")  # only use FP16 on GPU
    )

    # Load all lines
    with open(args.input, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]

    results = {}
    batch_texts = []
    batch_ids = []

    logger.info("Running inference...")
    for line in tqdm(lines, desc="Processing"):
        obj = json.loads(line)
        batch_texts.append(obj["text"])
        batch_ids.append(obj["id"])

        if len(batch_texts) >= args.batch_size or line == lines[-1]:
            preds = predict_batch(batch_texts, tokenizer, model,
                                max_length=args.max_length, device=args.device)
            for uid, entities in zip(batch_ids, preds):
                results[uid] = entities
            batch_texts.clear()
            batch_ids.clear()

    # Create output directory safely
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    # Write predictions in correct order (utt_0001, utt_0002, ...)
    def sort_key(uid):
        match = re.search(r'\d+$', uid)  # extract number at the end
        return int(match.group()) if match else 0

    with open(args.output, "w", encoding="utf-8") as f:
        for uid in sorted(results.keys(), key=sort_key):
            f.write(json.dumps({"id": uid, "predictions": results[uid]}, ensure_ascii=False) + "\n")

    logger.info(f"ALL DONE! Successfully generated {len(results)} predictions → {args.output}")


if __name__ == "__main__":
    main()