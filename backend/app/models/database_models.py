from sqlalchemy import Column, Integer, String, DateTime, Text, Float
from sqlalchemy.sql import func
from app.database import Base


class PredictionHistory(Base):
    """Store prediction history for analytics"""
    __tablename__ = "prediction_history"
    
    id = Column(Integer, primary_key=True, index=True)
    context = Column(Text, nullable=False)
    predicted_word = Column(String(100), nullable=False)
    probability = Column(Float, nullable=False)
    model_type = Column(String(20), nullable=False)  # 'bigram' or 'trigram'
    created_at = Column(DateTime(timezone=True), server_default=func.now())


class ModelMetrics(Base):
    """Store model performance metrics"""
    __tablename__ = "model_metrics"
    
    id = Column(Integer, primary_key=True, index=True)
    model_type = Column(String(20), nullable=False)
    perplexity = Column(Float, nullable=False)
    vocabulary_size = Column(Integer, nullable=False)
    total_ngrams = Column(Integer, nullable=False)
    updated_at = Column(DateTime(timezone=True), server_default=func.now())

