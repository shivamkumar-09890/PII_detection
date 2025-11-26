"""
Centralized configuration for PII entity recognition model.
Optimized for latency, precision, and memory efficiency.
"""

import torch
from typing import Dict, List

# Model Configuration
MODEL_CONFIG = {
    # Base model - choose based on latency/accuracy tradeoff
    "model_name": "distilbert-base-uncased",
    # Alternative fast models:
    # "microsoft/DistilBERT-small" - fastest but lower quality
    # "roberta-base" - slower but higher quality
    # "albert-base-v2" - very small, good for production
    
    "max_length": 256,
    "num_labels": 15,  # Total BIO labels
    
    # Optimization flags
    "use_gradient_checkpointing": True,  # Reduce memory, slower training
    "use_mixed_precision": True,  # FP16 for faster inference
    "freeze_embeddings": False,  # Freeze BERT embeddings to save params
    "freeze_encoder_layers": 0,  # Freeze first N layers (0 = none)
}

# Training Configuration - Optimized for small dataset (850 samples)
TRAIN_CONFIG = {
    "batch_size": 16,  # Larger batch for better gradient estimates
    "epochs": 5,  # More epochs for small dataset
    "learning_rate": 3e-5,  # Lower LR for fine-tuning
    "weight_decay": 0.01,  # L2 regularization
    "warmup_ratio": 0.1,  # Warmup 10% of steps
    "max_grad_norm": 1.0,  # Gradient clipping
    "patience": 3,  # Early stopping patience
    
    # Data augmentation (optional)
    "use_augmentation": False,
    "augmentation_prob": 0.3,
}

# Inference Configuration - Optimized for latency
INFERENCE_CONFIG = {
    "batch_size": 1,
    "max_length": 256,
    "use_half_precision": True,  # Use FP16 for faster inference
    "device": "cuda" if torch.cuda.is_available() else "cpu",
}

# Entity Labels with BIO tagging
LABELS = [
    "O",
    "B-CREDIT_CARD", "I-CREDIT_CARD",
    "B-PHONE", "I-PHONE",
    "B-EMAIL", "I-EMAIL",
    "B-PERSON_NAME", "I-PERSON_NAME",
    "B-DATE", "I-DATE",
    "B-CITY", "I-CITY",
    "B-LOCATION", "I-LOCATION",
]

# Label mappings
LABEL2ID: Dict[str, int] = {label: i for i, label in enumerate(LABELS)}
ID2LABEL: Dict[int, str] = {i: label for label, i in LABEL2ID.items()}

# PII Classification
PII_LABELS = {
    "CREDIT_CARD",  # High precision required
    "PHONE",        # High precision required
    "EMAIL",        # High precision required
    "PERSON_NAME",  # High precision required
    "DATE",         # Medium precision
}

NON_PII_LABELS = {
    "CITY",
    "LOCATION",
}


def label_is_pii(label: str) -> bool:
    """Check if a label represents PII."""
    return label in PII_LABELS


def get_label_name(label: str) -> str:
    """Extract entity type from BIO label."""
    if label == "O":
        return "O"
    return label.split("-", 1)[1]
