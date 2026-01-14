-- Initialize database for Khmer Word Prediction

-- Create prediction history table
CREATE TABLE IF NOT EXISTS prediction_history (
    id SERIAL PRIMARY KEY,
    context TEXT NOT NULL,
    predicted_word VARCHAR(100) NOT NULL,
    probability FLOAT NOT NULL,
    model_type VARCHAR(20) NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- Create model metrics table
CREATE TABLE IF NOT EXISTS model_metrics (
    id SERIAL PRIMARY KEY,
    model_type VARCHAR(20) NOT NULL,
    perplexity FLOAT NOT NULL,
    vocabulary_size INTEGER NOT NULL,
    total_ngrams INTEGER NOT NULL,
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- Create indexes
CREATE INDEX idx_prediction_history_created_at ON prediction_history(created_at DESC);
CREATE INDEX idx_prediction_history_model_type ON prediction_history(model_type);
CREATE INDEX idx_model_metrics_model_type ON model_metrics(model_type);

-- Insert initial model metrics (update these with your actual values)
INSERT INTO model_metrics (model_type, perplexity, vocabulary_size, total_ngrams)
VALUES 
    ('bigram', 429.72, 128549, 1259777),
    ('trigram', 129.39, 128549, 3139795)
ON CONFLICT DO NOTHING;

