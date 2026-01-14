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

