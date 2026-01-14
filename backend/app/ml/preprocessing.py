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

