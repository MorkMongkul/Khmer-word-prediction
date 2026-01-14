from fastapi import APIRouter, HTTPException, Depends
from sqlalchemy.orm import Session
import time
from typing import List

from app.models.schemas import (
    PredictionRequest,
    PredictionResponse,
    WordPrediction,
    ModelInfo
)
from app.models.database_models import PredictionHistory
from app.ml.inference import prediction_engine
from app.database import get_db

router = APIRouter()


@router.post("/predict", response_model=PredictionResponse)
async def predict_next_word(
    request: PredictionRequest,
    db: Session = Depends(get_db)
):
    """
    Predict next word given Khmer text context
    
    - **context**: Input Khmer text
    - **top_n**: Number of predictions (1-10)
    - **model_type**: 'bigram' or 'trigram'
    """
    start_time = time.time()
    
    try:
        # Get predictions
        predictions = prediction_engine.predict_next_word(
            text=request.context,
            model_type=request.model_type,
            top_n=request.top_n
        )
        
        # Convert to response format
        word_predictions = [
            WordPrediction(word=word, probability=prob)
            for word, prob in predictions
        ]
        
        # Save to database (async in background would be better for production)
        if word_predictions:
            history_entry = PredictionHistory(
                context=request.context,
                predicted_word=word_predictions[0].word,
                probability=word_predictions[0].probability,
                model_type=request.model_type
            )
            db.add(history_entry)
            db.commit()
        
        processing_time = (time.time() - start_time) * 1000
        
        return PredictionResponse(
            context=request.context,
            predictions=word_predictions,
            model_type=request.model_type,
            processing_time_ms=round(processing_time, 2)
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/models/{model_type}", response_model=ModelInfo)
async def get_model_info(model_type: str):
    """
    Get information about a specific model
    
    - **model_type**: 'bigram' or 'trigram'
    """
    if model_type not in ["bigram", "trigram"]:
        raise HTTPException(status_code=400, detail="Invalid model type")
    
    try:
        info = prediction_engine.get_model_info(model_type)
        return ModelInfo(**info)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/history")
async def get_prediction_history(
    limit: int = 50,
    db: Session = Depends(get_db)
):
    """Get recent prediction history"""
    history = db.query(PredictionHistory)\
        .order_by(PredictionHistory.created_at.desc())\
        .limit(limit)\
        .all()
    
    return history

