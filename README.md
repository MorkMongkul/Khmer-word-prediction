# Khmer Word Prediction API

Web application for Khmer word prediction using N-gram language models (Bigram and Trigram).

## Features

- **Word Prediction**: Predict next Khmer words using statistical language models
- **Dual Models**: Bigram (429.72 perplexity) and Trigram (129.39 perplexity)
- **REST API**: FastAPI-based backend with automatic documentation
- **Database**: PostgreSQL for storing prediction history and metrics
- **Docker**: Fully containerized with Docker Compose

## Model Performance

- **Bigram Model**: 
  - Perplexity: 429.72
  - Vocabulary: 128,549 words
  - N-grams: 1,259,777

- **Trigram Model**:
  - Perplexity: 129.39
  - Vocabulary: 128,549 words
  - N-grams: 3,139,795

## Quick Start

### Prerequisites

- Docker & Docker Compose
- Trained model files (`.pkl`)

### 1. Copy trained models

```bash
# Copy your trained models to backend/models/
cp khmer_bigram_model.pkl backend/models/
cp khmer_trigram_model.pkl backend/models/
```

### 2. Start services

```bash
docker-compose up -d
```

### 3. Access the API

- API Docs: http://localhost:8000/docs
- API: http://localhost:8000
- Frontend: http://localhost:3000

## API Endpoints

### Predict Next Word

```bash
curl -X POST "http://localhost:8000/api/v1/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "context": "ក្នុង",
    "top_n": 5,
    "model_type": "bigram"
  }'
```

### Get Model Info

```bash
curl "http://localhost:8000/api/v1/models/bigram"
```

### Health Check

```bash
curl "http://localhost:8000/health"
```

## Project Structure

```
Khmer_Words_Chars_Prediction/
├── backend/                 # FastAPI application
│   ├── app/
│   │   ├── api/            # API endpoints
│   │   ├── ml/             # Model loading & inference
│   │   ├── models/         # Database & API schemas
│   │   └── main.py         # Application entry point
│   ├── models/             # Trained model files (.pkl)
│   ├── Dockerfile
│   └── requirements.txt
├── frontend/               # React frontend (optional)
├── database/              # PostgreSQL initialization
├── docker-compose.yml     # Service orchestration
└── README.md
```

## Development

### Run locally without Docker

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # or `venv\Scripts\activate` on Windows

# Install dependencies
cd backend
pip install -r requirements.txt

# Run server
uvicorn app.main:app --reload
```

### Run tests

```bash
cd backend
pytest tests/
```

## Configuration

The application uses environment variables defined in the `.env` file. Copy `.env.example` to `.env` and customize as needed:

```bash
cp .env.example .env
```

### Environment Variables

- **Database Configuration**:
  - `POSTGRES_USER`: PostgreSQL username (default: khmer_user)
  - `POSTGRES_PASSWORD`: PostgreSQL password (default: khmer_password)
  - `POSTGRES_DB`: Database name (default: khmer_prediction)
  - `DATABASE_URL`: Full PostgreSQL connection string

- **Model Configuration**:
  - `BIGRAM_MODEL_PATH`: Path to bigram model file
  - `TRIGRAM_MODEL_PATH`: Path to trigram model file

- **API Configuration**:
  - `DEBUG`: Enable debug mode (default: True)
  - `MAX_PREDICTIONS`: Maximum predictions to return (default: 10)
  - `DEFAULT_PREDICTIONS`: Default number of predictions (default: 5)
  - `CORS_ORIGINS`: Comma-separated list of allowed CORS origins

**Security Note**: Never commit your `.env` file to GitHub. It contains sensitive database credentials.

## License

MIT License

## Author

Khmer NLP Research Project

