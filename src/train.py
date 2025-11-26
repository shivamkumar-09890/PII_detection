"""
Optimized training loop with gradient accumulation, mixed precision, and early stopping.
"""

import os
import sys
import logging
import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from tqdm import tqdm
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from src.dataset import PIIDataset, collate_batch
from src.config import LABELS, TRAIN_CONFIG, MODEL_CONFIG, INFERENCE_CONFIG
from src.model import create_model, get_model_summary

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def parse_args():
    """Parse command line arguments."""
    import argparse
    ap = argparse.ArgumentParser(description="Train PII NER model")
    ap.add_argument("--model_name", default=MODEL_CONFIG["model_name"], help="HuggingFace model ID")
    ap.add_argument("--train", default="data/train.jsonl", help="Training data path")
    ap.add_argument("--dev", default="data/dev.jsonl", help="Dev data path")
    ap.add_argument("--out_dir", default="out", help="Output directory")
    ap.add_argument("--batch_size", type=int, default=TRAIN_CONFIG["batch_size"])
    ap.add_argument("--epochs", type=int, default=TRAIN_CONFIG["epochs"])
    ap.add_argument("--lr", type=float, default=TRAIN_CONFIG["learning_rate"])
    ap.add_argument("--max_length", type=int, default=MODEL_CONFIG["max_length"])
    ap.add_argument("--device", default=INFERENCE_CONFIG["device"])
    ap.add_argument("--gradient_acc", type=int, default=1, help="Gradient accumulation steps")
    return ap.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    
    logger.info(f"{'='*60}")
    logger.info("PII Entity Recognition Training")
    logger.info(f"{'='*60}")
    logger.info(f"Device: {args.device}")
    logger.info(f"Model: {args.model_name}")
    logger.info(f"Batch size: {args.batch_size} | Gradient accumulation: {args.gradient_acc}")
    logger.info(f"Learning rate: {args.lr} | Epochs: {args.epochs}")
    logger.info(f"{'='*60}\n")
    
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    
    logger.info("Loading datasets...")
    train_ds = PIIDataset(
        args.train, tokenizer, LABELS,
        max_length=args.max_length, is_train=True
    )
    dev_ds = PIIDataset(
        args.dev, tokenizer, LABELS,
        max_length=args.max_length, is_train=False
    )
    
    train_dl = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda b: collate_batch(b, pad_token_id=tokenizer.pad_token_id),
        num_workers=0,
        pin_memory=True if args.device == "cuda" else False,
    )
    
    dev_dl = DataLoader(
        dev_ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=lambda b: collate_batch(b, pad_token_id=tokenizer.pad_token_id),
    )
    
    logger.info("Creating model...")
    model = create_model(
        model_name=args.model_name,
        freeze_embeddings=MODEL_CONFIG["freeze_embeddings"],
        freeze_encoder_layers=MODEL_CONFIG["freeze_encoder_layers"],
        use_gradient_checkpointing=MODEL_CONFIG["use_gradient_checkpointing"],
        device=args.device,
    )
    get_model_summary(model)
    
    optimizer = AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=TRAIN_CONFIG["weight_decay"],
    )
    
    total_steps = len(train_dl) * args.epochs // args.gradient_acc
    warmup_steps = int(TRAIN_CONFIG["warmup_ratio"] * total_steps)
    
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )
    
    logger.info(f"Training steps: {total_steps} | Warmup steps: {warmup_steps}\n")
    
    best_loss = float('inf')
    patience = TRAIN_CONFIG["patience"]
    patience_counter = 0
    
    for epoch in range(args.epochs):
        # Training phase
        model.train()
        train_loss = 0.0
        optimizer.zero_grad()
        
        pbar = tqdm(train_dl, desc=f"Epoch {epoch+1}/{args.epochs} [Train]")
        for step, batch in enumerate(pbar):
            input_ids = torch.tensor(batch["input_ids"], device=args.device)
            attention_mask = torch.tensor(batch["attention_mask"], device=args.device)
            labels = torch.tensor(batch["labels"], device=args.device)
            
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
            loss = outputs.loss / args.gradient_acc
            loss.backward()
            
            train_loss += loss.item() * args.gradient_acc
            
            if (step + 1) % args.gradient_acc == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), TRAIN_CONFIG["max_grad_norm"])
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
            
            pbar.set_postfix({"loss": f"{train_loss / (step + 1):.4f}"})
        
        avg_train_loss = train_loss / len(train_dl)
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        
        with torch.no_grad():
            pbar = tqdm(dev_dl, desc=f"Epoch {epoch+1}/{args.epochs} [Val]")
            for batch in pbar:
                input_ids = torch.tensor(batch["input_ids"], device=args.device)
                attention_mask = torch.tensor(batch["attention_mask"], device=args.device)
                labels = torch.tensor(batch["labels"], device=args.device)
                
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )
                val_loss += outputs.loss.item()
                pbar.set_postfix({"loss": f"{val_loss / (len(pbar) + 1):.4f}"})
        
        avg_val_loss = val_loss / len(dev_dl)
        
        logger.info(f"Epoch {epoch+1} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")
        
        if avg_val_loss < best_loss:
            best_loss = avg_val_loss
            patience_counter = 0
            
            # Save checkpoint
            model.save_pretrained(args.out_dir)
            tokenizer.save_pretrained(args.out_dir)
            logger.info(f"✓ Saved checkpoint (val_loss: {avg_val_loss:.4f})")
        else:
            patience_counter += 1
            logger.warning(f"No improvement. Patience: {patience_counter}/{patience}")
            
            if patience_counter >= patience:
                logger.info(f"Early stopping at epoch {epoch+1}")
                break
    
    logger.info(f"\n{'='*60}")
    logger.info("Training complete!")
    logger.info(f"Model and tokenizer saved to {args.out_dir}")
    logger.info(f"{'='*60}\n")


if __name__ == "__main__":
    main()
