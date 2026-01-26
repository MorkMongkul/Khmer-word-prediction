"""
Model classes for Bigram and Trigram prediction
These classes wrap the saved model dictionaries and provide predict methods
"""
from typing import List, Tuple, Dict
from collections import defaultdict
import math
from __future__ import annotations
import torch
import torch.nn as nn

class BigramModel:
    """Bigram language model with Add-k smoothing"""
    
    def __init__(self, model_data: dict):
        """Initialize from saved model dictionary"""
        self.bigram_counts = model_data.get('bigram_counts', {})
        self.bigram_probs = model_data.get('bigram_probs', {})
        self.vocabulary = model_data.get('vocabulary', set())
        self.unigram_counts = model_data.get('unigram_counts', {})
    
    def predict(self, word: str, top_n: int = 5) -> List[Tuple[str, float]]:
        """
        Predict next word given previous word
        
        Args:
            word: Previous word
            top_n: Number of top predictions to return
            
        Returns:
            List of (word, probability) tuples
        """
        predictions = []
        
        # Try to get predictions from bigram_probs
        if self.bigram_probs:
            for bigram, prob in self.bigram_probs.items():
                # bigram could be a tuple (w1, w2) or a string
                if isinstance(bigram, tuple) and len(bigram) == 2:
                    if bigram[0] == word:
                        predictions.append((bigram[1], prob))
                elif isinstance(bigram, str) and ' ' in bigram:
                    # If bigram is stored as "w1 w2"
                    w1, w2 = bigram.split(' ', 1)
                    if w1 == word:
                        predictions.append((w2, prob))
        
        # If no predictions from probs, try bigram_counts
        if not predictions and self.bigram_counts:
            word_predictions = {}
            for bigram, count in self.bigram_counts.items():
                if isinstance(bigram, tuple) and len(bigram) == 2:
                    if bigram[0] == word:
                        word_predictions[bigram[1]] = count
                elif isinstance(bigram, str) and ' ' in bigram:
                    w1, w2 = bigram.split(' ', 1)
                    if w1 == word:
                        word_predictions[w2] = count
            
            # Convert counts to probabilities
            if word_predictions:
                total = sum(word_predictions.values())
                predictions = [(w, count / total) for w, count in word_predictions.items()]
        
        # Sort by probability and return top_n
        predictions.sort(key=lambda x: x[1], reverse=True)
        return predictions[:top_n]


class TrigramModel:
    """Trigram language model with Linear Interpolation smoothing"""
    
    def __init__(self, model_data: dict):
        """Initialize from saved model dictionary"""
        self.trigram_counts = model_data.get('trigram_counts', {})
        self.trigram_probs = model_data.get('trigram_probs', {})
        self.vocabulary = model_data.get('vocabulary', set())
        self.bigram_context_counts = model_data.get('bigram_context_counts', {})
    
    def predict(self, word1: str, word2: str, top_n: int = 5) -> List[Tuple[str, float]]:
        """
        Predict next word given previous two words
        
        Args:
            word1: First previous word
            word2: Second previous word (most recent)
            top_n: Number of top predictions to return
            
        Returns:
            List of (word, probability) tuples
        """
        predictions = []
        
        # Try to get predictions from trigram_probs
        if self.trigram_probs:
            for trigram, prob in self.trigram_probs.items():
                # trigram could be a tuple (w1, w2, w3) or a string
                if isinstance(trigram, tuple) and len(trigram) == 3:
                    if trigram[0] == word1 and trigram[1] == word2:
                        predictions.append((trigram[2], prob))
                elif isinstance(trigram, str):
                    # If trigram is stored as "w1 w2 w3"
                    parts = trigram.split(' ', 2)
                    if len(parts) == 3 and parts[0] == word1 and parts[1] == word2:
                        predictions.append((parts[2], prob))
        
        # If no predictions from probs, try trigram_counts
        if not predictions and self.trigram_counts:
            word_predictions = {}
            for trigram, count in self.trigram_counts.items():
                if isinstance(trigram, tuple) and len(trigram) == 3:
                    if trigram[0] == word1 and trigram[1] == word2:
                        word_predictions[trigram[2]] = count
                elif isinstance(trigram, str):
                    parts = trigram.split(' ', 2)
                    if len(parts) == 3 and parts[0] == word1 and parts[1] == word2:
                        word_predictions[parts[2]] = count
            
            # Convert counts to probabilities
            if word_predictions:
                total = sum(word_predictions.values())
                predictions = [(w, count / total) for w, count in word_predictions.items()]
        
        # Sort by probability and return top_n
        predictions.sort(key=lambda x: x[1], reverse=True)
        return predictions[:top_n]

"""Model definitions for Khmer LSTM language model."""


class LSTMLM(nn.Module):
    def __init__(self, vocab_size: int, emb_dim: int = 256, hid_dim: int = 512, layers: int = 2, pad_id: int = 0):
        super().__init__()
        self.vocab_size = vocab_size
        self.emb_dim = emb_dim
        self.hid_dim = hid_dim
        self.layers = layers
        self.pad_id = pad_id

        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_id)
        self.lstm = nn.LSTM(
            emb_dim,
            hid_dim,
            layers,
            batch_first=True,
            dropout=0.2 if layers > 1 else 0.0,
        )
        self.fc = nn.Linear(hid_dim, vocab_size)

    def forward(self, x: torch.Tensor, h=None):
        # x: [B, T]
        x = self.emb(x)          # [B, T, E]
        x, h = self.lstm(x, h)   # [B, T, H]
        logits = self.fc(x)      # [B, T, V]
        return logits, h

    @torch.no_grad()
    def step(self, token_id: int, h=None, device: str = "cpu"):
        """One-step forward: returns logits for next token + updated hidden state."""
        x = torch.tensor([[token_id]], device=device, dtype=torch.long)
        logits, h = self.forward(x, h)
        return logits[0, -1], h
