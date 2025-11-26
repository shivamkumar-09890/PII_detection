"""
Optimized dataset loading with better error handling and validation.
Includes data quality checks and entity overlap detection.
"""

import json
import logging
from typing import List, Dict, Any
from torch.utils.data import Dataset
from src.config import LABEL2ID

logger = logging.getLogger(__name__)


class PIIDataset(Dataset):
    """Token classification dataset for PII entity recognition."""
    
    def __init__(
        self,
        path: str,
        tokenizer,
        label_list: List[str],
        max_length: int = 256,
        is_train: bool = True,
    ):
        self.items = []
        self.tokenizer = tokenizer
        self.label_list = label_list
        self.label2id = {l: i for i, l in enumerate(label_list)}
        self.max_length = max_length
        self.is_train = is_train
        
        # Statistics
        self.stats = {
            "total_lines": 0,
            "valid_samples": 0,
            "skipped_samples": 0,
            "entity_count": 0,
            "label_dist": {l: 0 for l in label_list},
        }
        
        self._load_data(path)
        self._log_stats()
    
    def _load_data(self, path: str):
        """Load and process JSONL data."""
        with open(path, "r", encoding="utf-8") as f:
            for line_num, line in enumerate(f, 1):
                self.stats["total_lines"] += 1
                line = line.strip()
                
                if not line:
                    continue
                
                try:
                    obj = json.loads(line)
                    self._process_sample(obj)
                except (json.JSONDecodeError, ValueError) as e:
                    logger.warning(f"Line {line_num}: {e}")
                    self.stats["skipped_samples"] += 1
    
    def _process_sample(self, obj: Dict[str, Any]):
        """Process a single sample and create token labels."""
        text = obj.get("text", "").strip()
        
        if not text:
            self.stats["skipped_samples"] += 1
            return
        
        entities = obj.get("entities", [])
        
        char_tags = ["O"] * len(text)
        
        for e in entities:
            try:
                s, e_idx, lab = e["start"], e["end"], e["label"]
                
                # Validate entity boundaries
                if not (0 <= s < e_idx <= len(text)):
                    logger.warning(f"Invalid entity span [{s}:{e_idx}] in '{text[:50]}'")
                    continue
                
                # Check for overlapping entities
                if any(char_tags[i] != "O" for i in range(s, e_idx)):
                    logger.warning(f"Overlapping entity at [{s}:{e_idx}] in '{text[:50]}'")
                    continue
                
                # Apply BIO tags
                char_tags[s] = f"B-{lab}"
                for i in range(s + 1, e_idx):
                    char_tags[i] = f"I-{lab}"
                
                self.stats["entity_count"] += 1
                self.stats["label_dist"][lab] = self.stats["label_dist"].get(lab, 0) + 1
                
            except (KeyError, IndexError, TypeError) as e:
                logger.warning(f"Invalid entity format: {e}")
                continue
        
        try:
            enc = self.tokenizer(
                text,
                return_offsets_mapping=True,
                truncation=True,
                max_length=self.max_length,
                add_special_tokens=True,
            )
            
            input_ids = enc["input_ids"]
            attention_mask = enc["attention_mask"]
            offsets = enc["offset_mapping"]
            
            bio_tags = []
            for start, end in offsets:
                if start == end:  # Special tokens
                    bio_tags.append("O")
                elif start < len(char_tags):
                    bio_tags.append(char_tags[start])
                else:
                    bio_tags.append("O")
            
            if len(bio_tags) != len(input_ids):
                logger.warning(f"Tag mismatch: {len(bio_tags)} tags vs {len(input_ids)} tokens")
                bio_tags = ["O"] * len(input_ids)
            
            label_ids = [self.label2id.get(t, self.label2id["O"]) for t in bio_tags]
            
            self.items.append({
                "id": obj.get("id", f"sample_{len(self.items)}"),
                "text": text,
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "labels": label_ids,
                "offset_mapping": offsets,
            })
            
            self.stats["valid_samples"] += 1
            
        except Exception as e:
            logger.warning(f"Failed to tokenize: {e}")
            self.stats["skipped_samples"] += 1
    
    def _log_stats(self):
        """Log dataset statistics."""
        logger.info(f"\n{'='*50}")
        logger.info(f"Dataset Statistics ({self.tokenizer.model_max_length} max length)")
        logger.info(f"{'='*50}")
        logger.info(f"Total lines read: {self.stats['total_lines']}")
        logger.info(f"Valid samples: {self.stats['valid_samples']}")
        logger.info(f"Skipped samples: {self.stats['skipped_samples']}")
        logger.info(f"Total entities: {self.stats['entity_count']}")
        logger.info(f"{'='*50}\n")
    
    def __len__(self) -> int:
        return len(self.items)
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.items[idx]


def collate_batch(batch, pad_token_id: int, label_pad_id: int = -100):
    """
    Collate batch with dynamic padding.
    
    Args:
        batch: List of samples
        pad_token_id: Token ID for padding
        label_pad_id: Label ID for padding (typically -100 to ignore in loss)
    
    Returns:
        Padded batch as dictionary
    """
    input_ids_list = [x["input_ids"] for x in batch]
    attention_list = [x["attention_mask"] for x in batch]
    labels_list = [x["labels"] for x in batch]
    
    max_len = max(len(ids) for ids in input_ids_list)
    
    def pad(seq, pad_value, max_len):
        return seq + [pad_value] * (max_len - len(seq))
    
    input_ids = [pad(ids, pad_token_id, max_len) for ids in input_ids_list]
    attention_mask = [pad(am, 0, max_len) for am in attention_list]
    labels = [pad(lab, label_pad_id, max_len) for lab in labels_list]
    
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "ids": [x["id"] for x in batch],
        "texts": [x["text"] for x in batch],
        "offset_mapping": [x["offset_mapping"] for x in batch],
    }
