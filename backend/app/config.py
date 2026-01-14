from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    # App settings
    APP_NAME: str = "Khmer Word Prediction API"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = False
    
    # Database settings
    DATABASE_URL: str
    POSTGRES_USER: str
    POSTGRES_PASSWORD: str
    POSTGRES_DB: str
    
    # Model settings
    BIGRAM_MODEL_PATH: str = "models/bigram_model.pkl"
    TRIGRAM_MODEL_PATH: str = "models/trigram_model.pkl"
    
    # API settings
    MAX_PREDICTIONS: int = 10
    DEFAULT_PREDICTIONS: int = 5
    
    # CORS settings (comma-separated string from .env)
    CORS_ORIGINS_STR: str = "http://localhost:3000,http://localhost:8000,http://frontend:3000"
    CORS_ORIGINS: str = "http://localhost:3000,http://localhost:8000,http://frontend:3000"

    @property
    def CORS_ORIGINS(self) -> list:
        """Parse CORS_ORIGINS_STR into a list"""
        return [origin.strip() for origin in self.CORS_ORIGINS_STR.split(",") if origin.strip()]
    
    class Config:
        env_file = ".env"
        case_sensitive = True


@lru_cache()
def get_settings():
    return Settings()

