import pickle
import os
from typing import Optional
from app.config import get_settings
from app.ml.models import BigramModel, TrigramModel

settings = get_settings()


class ModelLoader:
    """Singleton class to load and cache models"""
    _instance = None
    _bigram_model = None
    _trigram_model = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(ModelLoader, cls).__new__(cls)
        return cls._instance
    
    def load_bigram_model(self):
        """Load bigram model from disk"""
        if self._bigram_model is None:
            model_path = settings.BIGRAM_MODEL_PATH
            if not os.path.exists(model_path):
                raise FileNotFoundError(f"Bigram model not found at {model_path}")
            
            with open(model_path, 'rb') as f:
                model_data = pickle.load(f)
            
            # Wrap dictionary in model class
            self._bigram_model = BigramModel(model_data)
            print(f"✓ Bigram model loaded from {model_path}")
        
        return self._bigram_model
    
    def load_trigram_model(self):
        """Load trigram model from disk"""
        if self._trigram_model is None:
            model_path = settings.TRIGRAM_MODEL_PATH
            if not os.path.exists(model_path):
                raise FileNotFoundError(f"Trigram model not found at {model_path}")
            
            with open(model_path, 'rb') as f:
                model_data = pickle.load(f)
            
            # Wrap dictionary in model class
            self._trigram_model = TrigramModel(model_data)
            print(f"✓ Trigram model loaded from {model_path}")
        
        return self._trigram_model
    
    def get_model(self, model_type: str):
        """Get model by type"""
        if model_type == "bigram":
            return self.load_bigram_model()
        elif model_type == "trigram":
            return self.load_trigram_model()
        else:
            raise ValueError(f"Invalid model type: {model_type}")
    
    def models_loaded(self) -> bool:
        """Check if models are loaded"""
        try:
            self.load_bigram_model()
            self.load_trigram_model()
            return True
        except Exception:
            return False


# Global model loader instance
model_loader = ModelLoader()

"""Save/load helpers for Khmer LSTM LM."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple, Optional

import torch
import sentencepiece as spm

from models import LSTMLM


@dataclass
class CheckpointMeta:
    vocab_size: int
    pad_id: int
    emb_dim: int
    hid_dim: int
    layers: int


def save_checkpoint(
    model: LSTMLM,
    path: str,
    meta: CheckpointMeta,
) -> None:
    """Save model weights + architecture metadata."""
    torch.save(
        {
            "model_state": model.state_dict(),
            "vocab_size": meta.vocab_size,
            "pad_id": meta.pad_id,
            "emb_dim": meta.emb_dim,
            "hid_dim": meta.hid_dim,
            "layers": meta.layers,
        },
        path,
    )


def load_checkpoint(path: str, device: str = "cpu") -> Tuple[LSTMLM, CheckpointMeta]:
    """Load model + metadata from a .pt file."""
    ckpt = torch.load(path, map_location=device)

    meta = CheckpointMeta(
        vocab_size=int(ckpt["vocab_size"]),
        pad_id=int(ckpt["pad_id"]),
        emb_dim=int(ckpt.get("emb_dim", 256)),
        hid_dim=int(ckpt.get("hid_dim", 512)),
        layers=int(ckpt.get("layers", 2)),
    )

    model = LSTMLM(
        vocab_size=meta.vocab_size,
        emb_dim=meta.emb_dim,
        hid_dim=meta.hid_dim,
        layers=meta.layers,
        pad_id=meta.pad_id,
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, meta


def load_sentencepiece(model_file: str) -> spm.SentencePieceProcessor:
    return spm.SentencePieceProcessor(model_file=model_file)
