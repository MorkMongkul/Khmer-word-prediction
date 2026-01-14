from pydantic import BaseModel, Field
from typing import List, Optional
from datetime import datetime


class PredictionRequest(BaseModel):
    """Request schema for word prediction"""
    context: str = Field(..., description="Input text context in Khmer")
    top_n: int = Field(default=5, ge=1, le=10, description="Number of predictions to return")
    model_type: str = Field(default="bigram", pattern="^(bigram|trigram)$", description="Model type to use")


class WordPrediction(BaseModel):
    """Single word prediction with probability"""
    word: str
    probability: float


class PredictionResponse(BaseModel):
    """Response schema for predictions"""
    context: str
    predictions: List[WordPrediction]
    model_type: str
    processing_time_ms: float


class HealthResponse(BaseModel):
    """Health check response"""
    status: str
    app_name: str
    version: str
    models_loaded: bool


class ModelInfo(BaseModel):
    """Model information response"""
    model_type: str
    vocabulary_size: int
    total_ngrams: int
    perplexity: Optional[float] = None


class PredictionHistoryResponse(BaseModel):
    """Prediction history entry"""
    id: int
    context: str
    predicted_word: str
    probability: float
    model_type: str
    created_at: datetime
    
    class Config:
        from_attributes = True

