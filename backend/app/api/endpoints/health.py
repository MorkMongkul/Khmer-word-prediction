from fastapi import APIRouter
from app.models.schemas import HealthResponse
from app.config import get_settings
from app.ml.model_loader import model_loader

router = APIRouter()
settings = get_settings()


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    return HealthResponse(
        status="healthy",
        app_name=settings.APP_NAME,
        version=settings.APP_VERSION,
        models_loaded=model_loader.models_loaded()
    )


@router.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "Khmer Word Prediction API",
        "version": settings.APP_VERSION,
        "docs": "/docs"
    }

