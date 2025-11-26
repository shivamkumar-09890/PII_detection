"""
Optimized token classification model creation and management.
Features: gradient checkpointing, layer freezing, mixed precision.
"""

import torch
import logging
from typing import Optional
from transformers import AutoModelForTokenClassification, AutoConfig
from src.config import MODEL_CONFIG, LABEL2ID, ID2LABEL, TRAIN_CONFIG

logger = logging.getLogger(__name__)


def create_model(
    model_name: Optional[str] = None,
    freeze_embeddings: bool = False,
    freeze_encoder_layers: int = 0,
    use_gradient_checkpointing: bool = True,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
):
    """
    Create and optimize a token classification model.
    
    Args:
        model_name: HuggingFace model ID. Uses config default if None.
        freeze_embeddings: Freeze embedding layer to reduce params
        freeze_encoder_layers: Freeze first N encoder layers
        use_gradient_checkpointing: Enable gradient checkpointing for memory
        device: Device to move model to
    
    Returns:
        Optimized model ready for training/inference
    """
    model_name = model_name or MODEL_CONFIG["model_name"]
    
    try:
        # Load config and model with label mappings
        config = AutoConfig.from_pretrained(model_name)
        config.num_labels = MODEL_CONFIG["num_labels"]
        config.id2label = ID2LABEL
        config.label2id = LABEL2ID
        
        # Load model with new config (fresh classifier layer for 15 labels)
        model = AutoModelForTokenClassification.from_pretrained(
            model_name,
            config=config
        )
        
        logger.info(f"✓ Loaded model: {model_name} with {MODEL_CONFIG['num_labels']} labels")
        
    except Exception as e:
        logger.error(f"Failed to load model {model_name}: {e}")
        raise
    
    if use_gradient_checkpointing:
        model.gradient_checkpointing_enable()
        logger.info("✓ Gradient checkpointing enabled")
    
    if freeze_embeddings:
        for param in model.bert.embeddings.parameters():
            param.requires_grad = False
        logger.info("✓ Embeddings frozen")
    
    if freeze_encoder_layers > 0:
        for layer in model.bert.encoder.layer[:freeze_encoder_layers]:
            for param in layer.parameters():
                param.requires_grad = False
        logger.info(f"✓ Froze first {freeze_encoder_layers} encoder layers")
    
    model.to(device)
    
    # Log model size
    param_count = sum(p.numel() for p in model.parameters())
    trainable_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Model size: {param_count:,} params ({trainable_count:,} trainable)")
    
    return model


def load_model_for_inference(
    model_dir: str,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    use_half_precision: bool = True,
):
    """
    Load model optimized for inference.
    
    Args:
        model_dir: Directory containing saved model
        device: Device to load model on
        use_half_precision: Convert to FP16 for faster inference
    
    Returns:
        Model in eval mode, optimized for inference
    """
    try:
        model = AutoModelForTokenClassification.from_pretrained(model_dir)
        model.to(device)
        model.eval()
        
        if use_half_precision and device == "cuda":
            model.half()
            logger.info("✓ Model converted to FP16")
        
        logger.info(f"✓ Loaded model from {model_dir}")
        return model
        
    except Exception as e:
        logger.error(f"Failed to load model from {model_dir}: {e}")
        raise


def get_model_summary(model):
    """Log model architecture summary."""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    logger.info(f"\n{'='*50}")
    logger.info(f"Model Summary")
    logger.info(f"{'='*50}")
    logger.info(f"Total parameters: {total_params:,}")
    logger.info(f"Trainable parameters: {trainable_params:,}")
    logger.info(f"Frozen parameters: {total_params - trainable_params:,}")
    logger.info(f"{'='*50}\n")
