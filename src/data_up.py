"""
Augment dev.jsonl with more samples from train.jsonl or synthetic examples.
This addresses the assignment requirement: "You will need to add more data in your dev.jsonl"
"""
import json
import random
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def augment_dev_from_train(
    train_file: str = "data/train.jsonl",
    dev_file: str = "data/dev.jsonl",
    additional_samples: int = 150,  # Add 150 more samples (10 -> 160)
    random_seed: int = 42
):
    """
    Add additional samples from train.jsonl to dev.jsonl to improve validation.
    
    Args:
        train_file: Path to train.jsonl
        dev_file: Path to dev.jsonl
        additional_samples: Number of samples to add (recommend 150-200)
        random_seed: For reproducibility
    """
    random.seed(random_seed)
    
    # Read existing dev samples
    existing_dev_ids = set()
    dev_samples = []
    
    if Path(dev_file).exists():
        with open(dev_file, 'r') as f:
            for line in f:
                sample = json.loads(line)
                dev_samples.append(sample)
                existing_dev_ids.add(sample.get('id'))
        logger.info(f"Loaded {len(dev_samples)} existing dev samples")
    
    # Read train samples
    train_samples = []
    with open(train_file, 'r') as f:
        for line in f:
            sample = json.loads(line)
            if sample.get('id') not in existing_dev_ids:
                train_samples.append(sample)
    
    logger.info(f"Loaded {len(train_samples)} train samples (excluding existing dev)")
    
    # Sample additional training examples for dev set
    if len(train_samples) < additional_samples:
        logger.warning(f"Only {len(train_samples)} available, requested {additional_samples}")
        additional_samples = len(train_samples)
    
    new_samples = random.sample(train_samples, additional_samples)
    
    # Rename IDs to avoid conflicts (train -> dev)
    for i, sample in enumerate(new_samples, start=len(dev_samples)):
        sample['id'] = f"dev_{i:04d}"
    
    # Combine and save
    all_dev_samples = dev_samples + new_samples
    
    with open(dev_file, 'w') as f:
        for sample in all_dev_samples:
            f.write(json.dumps(sample) + '\n')
    
    logger.info(f"\n{'='*60}")
    logger.info(f"Dev set augmentation complete!")
    logger.info(f"{'='*60}")
    logger.info(f"Original dev samples: {len(dev_samples)}")
    logger.info(f"Added new samples: {len(new_samples)}")
    logger.info(f"Total dev samples: {len(all_dev_samples)}")
    logger.info(f"{'='*60}")
    
    # Calculate entity statistics
    total_entities = sum(len(s.get('entities', [])) for s in all_dev_samples)
    avg_entities = total_entities / len(all_dev_samples) if all_dev_samples else 0
    logger.info(f"Total entities in dev: {total_entities}")
    logger.info(f"Avg entities per sample: {avg_entities:.2f}")
    logger.info(f"{'='*60}\n")

if __name__ == "__main__":
    augment_dev_from_train(
        train_file="data/train.jsonl",
        dev_file="data/dev.jsonl",
        additional_samples=150,  # Increase from 10 to ~160 samples
        random_seed=42
    )
