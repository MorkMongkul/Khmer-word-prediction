from typing import List, Tuple
from app.ml.model_loader import model_loader
from app.ml.preprocessing import prepare_prediction_context, tokenize_khmer


class PredictionEngine:
    """Engine for word prediction using loaded models"""
    
    def __init__(self):
        self.model_loader = model_loader
    
    def predict_next_word(
        self, 
        text: str, 
        model_type: str = "bigram", 
        top_n: int = 5
    ) -> List[Tuple[str, float]]:
        """
        Predict next word given input text
        
        Args:
            text: Input Khmer text
            model_type: 'bigram' or 'trigram'
            top_n: Number of predictions to return
            
        Returns:
            List of (word, probability) tuples
        """
        # Get model
        model = self.model_loader.get_model(model_type)
        
        # Prepare context
        context_tokens = prepare_prediction_context(text, model_type)
        
        if not context_tokens:
            return []
        
        # Get predictions based on model type
        if model_type == "bigram":
            if len(context_tokens) < 1:
                return []
            predictions = model.predict(context_tokens[-1], top_n=top_n)
        
        elif model_type == "trigram":
            if len(context_tokens) < 2:
                # Fallback to bigram if not enough context
                bigram_model = self.model_loader.get_model("bigram")
                predictions = bigram_model.predict(context_tokens[-1], top_n=top_n)
            else:
                predictions = model.predict(context_tokens[-2], context_tokens[-1], top_n=top_n)
        
        else:
            raise ValueError(f"Invalid model type: {model_type}")
        
        return predictions
    
    def get_model_info(self, model_type: str) -> dict:
        """Get information about the loaded model"""
        model = self.model_loader.get_model(model_type)
        
        info = {
            "model_type": model_type,
            "vocabulary_size": len(model.vocabulary) if hasattr(model, 'vocabulary') else 0,
            "total_ngrams": 0
        }
        
        if model_type == "bigram":
            if hasattr(model, 'bigram_counts'):
                info["total_ngrams"] = len(model.bigram_counts)
            elif hasattr(model, 'bigram_probs'):
                info["total_ngrams"] = len(model.bigram_probs)
        elif model_type == "trigram":
            if hasattr(model, 'trigram_counts'):
                info["total_ngrams"] = len(model.trigram_counts)
            elif hasattr(model, 'trigram_probs'):
                info["total_ngrams"] = len(model.trigram_probs)
        
        return info


# Global prediction engine instance
prediction_engine = PredictionEngine()

"""Inference utilities + CLI for Khmer LSTM LM.

Example:
  python inference.py --ckpt khmer_lstm_lm.pt --spm kh_spm.model --prompt "ខ្ញុំចង់" --max_new_tokens 30
"""

from __future__ import annotations

import argparse
import torch

from model_loader import load_checkpoint, load_sentencepiece


@torch.no_grad()
def generate_text(model, sp, text: str, max_new_tokens: int = 20, device: str = "cpu") -> str:
    """Greedy decoding (argmax) like your notebook."""
    model.eval()

    ids = [sp.bos_id()] + sp.encode(text, out_type=int)
    x = torch.tensor(ids, device=device, dtype=torch.long).unsqueeze(0)

    h = None
    for _ in range(max_new_tokens):
        logits, h = model(x[:, -1:], h)  # feed only last token (like your notebook)
        next_id = torch.argmax(logits[0, -1], dim=-1)
        x = torch.cat([x, next_id.view(1, 1)], dim=1)
        if next_id.item() == sp.eos_id():
            break

    return sp.decode(x[0].tolist())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True, help="Path to .pt checkpoint (torch.save dict)")
    p.add_argument("--spm", required=True, help="Path to SentencePiece .model")
    p.add_argument("--prompt", required=True, help="Prompt text (Khmer)")
    p.add_argument("--max_new_tokens", type=int, default=20)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _ = load_checkpoint(args.ckpt, device=device)
    sp = load_sentencepiece(args.spm)

    out = generate_text(model, sp, args.prompt, max_new_tokens=args.max_new_tokens, device=device)
    print(out)


if __name__ == "__main__":
    main()
