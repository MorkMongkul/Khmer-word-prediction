import re
from typing import List
from khmernltk import word_tokenize


def clean_khmer_text(text: str) -> str:
    """
    Clean Khmer text by keeping only Khmer characters and basic punctuation
    Unicode range for Khmer: U+1780 to U+17FF
    """
    # Keep Khmer characters, spaces, and basic punctuation
    pattern = r'[^\u1780-\u17FF\s។៕៘?!]'
    cleaned = re.sub(pattern, '', text)
    
    # Remove extra whitespace
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()
    
    return cleaned


def tokenize_khmer(text: str) -> List[str]:
    """
    Tokenize Khmer text into words using khmernltk
    """
    if not text:
        return []
    
    cleaned_text = clean_khmer_text(text)
    if not cleaned_text:
        return []
    
    try:
        tokens = word_tokenize(cleaned_text)
        return [token for token in tokens if token.strip()]
    except Exception as e:
        # Fallback: split by spaces if tokenization fails
        return cleaned_text.split()


def extract_context(tokens: List[str], n: int = 1) -> List[str]:
    """
    Extract last n words as context for prediction
    n=1 for bigram, n=2 for trigram
    """
    if not tokens:
        return []
    
    return tokens[-n:] if len(tokens) >= n else tokens


def prepare_prediction_context(text: str, model_type: str = "bigram") -> List[str]:
    """
    Prepare context for prediction based on model type
    """
    tokens = tokenize_khmer(text)
    
    if model_type == "bigram":
        return extract_context(tokens, n=1)
    elif model_type == "trigram":
        return extract_context(tokens, n=2)
    else:
        return extract_context(tokens, n=1)

"""Preprocessing utilities for Khmer LSTM language model.

This file contains:
- train/valid split helper
- SentencePiece training + loading
- Dataset + collate function for LM training
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import List, Tuple, Optional

import torch
from torch.utils.data import Dataset
import sentencepiece as spm


def make_split(
    in_path: str,
    train_out: str = "train.txt",
    valid_out: str = "valid.txt",
    valid_ratio: float = 0.05,
    seed: int = 42,
) -> Tuple[str, str]:
    """Shuffle lines from in_path and write train/valid text files."""
    random.seed(seed)

    text = Path(in_path).read_text(encoding="utf-8", errors="ignore")
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    random.shuffle(lines)

    n_valid = int(len(lines) * valid_ratio)
    valid_lines = lines[:n_valid]
    train_lines = lines[n_valid:]

    Path(train_out).write_text("\n".join(train_lines), encoding="utf-8")
    Path(valid_out).write_text("\n".join(valid_lines), encoding="utf-8")
    return train_out, valid_out


def train_sentencepiece(
    input_txt: str,
    model_prefix: str = "kh_spm",
    vocab_size: int = 8000,
    model_type: str = "bpe",
    character_coverage: float = 0.9995,
    pad_id: int = 0,
    unk_id: int = 1,
    bos_id: int = 2,
    eos_id: int = 3,
) -> str:
    """Train a SentencePiece model and return the .model file path."""
    spm.SentencePieceTrainer.train(
        input=input_txt,
        model_prefix=model_prefix,
        vocab_size=vocab_size,
        model_type=model_type,
        character_coverage=character_coverage,
        pad_id=pad_id,
        unk_id=unk_id,
        bos_id=bos_id,
        eos_id=eos_id,
    )
    return f"{model_prefix}.model"


def load_sentencepiece(model_file: str) -> spm.SentencePieceProcessor:
    """Load a SentencePieceProcessor from a .model file."""
    return spm.SentencePieceProcessor(model_file=model_file)


class LMDataset(Dataset):
    """Language modeling dataset producing (x, y) where y is next-token labels."""

    def __init__(
        self,
        path: str,
        sp: spm.SentencePieceProcessor,
        block_size: int = 128,
        step: Optional[int] = None,
    ) -> None:
        self.samples: List[List[int]] = []
        step = step or block_size // 2

        for line in Path(path).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            ids = [sp.bos_id()] + sp.encode(line, out_type=int) + [sp.eos_id()]
            for i in range(0, len(ids) - 1, step):
                chunk = ids[i : i + block_size + 1]  # +1 because we need targets shifted by 1
                if len(chunk) >= 2:
                    self.samples.append(chunk)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        seq = self.samples[idx]
        return (
            torch.tensor(seq[:-1], dtype=torch.long),
            torch.tensor(seq[1:], dtype=torch.long),
        )


def collate_pad(batch: List[Tuple[torch.Tensor, torch.Tensor]], pad_id: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pad a batch of variable-length sequences."""
    xs, ys = zip(*batch)
    max_len = max(x.size(0) for x in xs)

    x_pad = torch.full((len(xs), max_len), pad_id, dtype=torch.long)
    y_pad = torch.full((len(xs), max_len), pad_id, dtype=torch.long)

    for i, (x, y) in enumerate(zip(xs, ys)):
        x_pad[i, : x.size(0)] = x
        y_pad[i, : y.size(0)] = y

    return x_pad, y_pad
