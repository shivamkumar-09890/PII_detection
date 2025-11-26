"""
Latency measurement script optimized for fast inference.
Target: p95 latency <= 20ms per utterance (batch size 1).
"""

import json
import time
import logging
import statistics
import torch
from transformers import AutoTokenizer

from src.config import INFERENCE_CONFIG
from src.model import load_model_for_inference

logger = logging.getLogger(__name__)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)


def main():
    import argparse
    
    ap = argparse.ArgumentParser(description="Measure inference latency")
    ap.add_argument("--model_dir", default="out")
    ap.add_argument("--model_name", default=None)
    ap.add_argument("--input", default="data/dev.jsonl")
    ap.add_argument("--max_length", type=int, default=INFERENCE_CONFIG["max_length"])
    ap.add_argument("--runs", type=int, default=50)
    ap.add_argument("--device", default=INFERENCE_CONFIG["device"])
    args = ap.parse_args()
    
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_dir if args.model_name is None else args.model_name
    )
    model = load_model_for_inference(
        args.model_dir,
        device=args.device,
        use_half_precision=INFERENCE_CONFIG["use_half_precision"]
    )
    
    texts = []
    with open(args.input, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            texts.append(obj["text"])
    
    if not texts:
        logger.warning("No texts found in input file.")
        return
    
    logger.info(f"Loaded {len(texts)} texts\n")
    
    times_ms = []
    
    logger.info("Warmup phase...")
    for _ in range(5):
        t = texts[0]
        enc = tokenizer(
            t,
            truncation=True,
            max_length=args.max_length,
            return_tensors="pt",
        )
        with torch.no_grad():
            _ = model(
                input_ids=enc["input_ids"].to(args.device),
                attention_mask=enc["attention_mask"].to(args.device)
            )
    
    logger.info(f"Running {args.runs} inference benchmarks...\n")
    for i in range(args.runs):
        t = texts[i % len(texts)]
        enc = tokenizer(
            t,
            truncation=True,
            max_length=args.max_length,
            return_tensors="pt",
        )
        
        if args.device == "cuda":
            torch.cuda.synchronize()
        
        start = time.perf_counter()
        with torch.no_grad():
            _ = model(
                input_ids=enc["input_ids"].to(args.device),
                attention_mask=enc["attention_mask"].to(args.device)
            )
        
        if args.device == "cuda":
            torch.cuda.synchronize()
        
        end = time.perf_counter()
        times_ms.append((end - start) * 1000.0)
    
    p50 = statistics.median(times_ms)
    times_sorted = sorted(times_ms)
    p95 = times_sorted[int(0.95 * len(times_sorted)) - 1]
    p99 = times_sorted[int(0.99 * len(times_sorted)) - 1]
    
    logger.info(f"{'='*60}")
    logger.info(f"Latency Results (batch_size=1, device={args.device})")
    logger.info(f"{'='*60}")
    logger.info(f"Runs: {args.runs}")
    logger.info(f"p50 (median): {p50:.2f} ms")
    logger.info(f"p95:         {p95:.2f} ms  {'✓ PASS' if p95 <= 20 else '✗ FAIL (target: 20ms)'}")
    logger.info(f"p99:         {p99:.2f} ms")
    logger.info(f"min:         {min(times_ms):.2f} ms")
    logger.info(f"max:         {max(times_ms):.2f} ms")
    logger.info(f"mean:        {statistics.mean(times_ms):.2f} ms")
    logger.info(f"stdev:       {statistics.stdev(times_ms):.2f} ms" if len(times_ms) > 1 else "")
    logger.info(f"{'='*60}\n")


if __name__ == "__main__":
    main()
