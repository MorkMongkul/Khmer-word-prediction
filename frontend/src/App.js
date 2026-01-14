import React, { useState, useEffect, useRef } from 'react';
import './App.css';

const API_URL = process.env.REACT_APP_API_URL || 'http://localhost:8000/api/v1';

function App() {
  const [currentModel, setCurrentModel] = useState('bigram');
  const [message, setMessage] = useState('');
  const [predictions, setPredictions] = useState([]);
  const [showMenu, setShowMenu] = useState(false);
  const [stats, setStats] = useState({ chars: 0, words: 0 });
  const textareaRef = useRef(null);
  const predictionAreaRef = useRef(null);

  const modelNames = {
    'bigram': 'Bigram Model',
    'trigram': 'Trigram Model'
  };

  useEffect(() => {
    if (message.trim()) {
      const debounce = setTimeout(() => {
        fetchPredictions(message, currentModel);
      }, 300);
      return () => clearTimeout(debounce);
    } else {
      setPredictions([]);
    }
  }, [message, currentModel]);

  useEffect(() => {
    const charCount = message.length;
    const wordCount = message.trim().split(/\s+/).filter(w => w.length > 0).length;
    setStats({ chars: charCount, words: wordCount });
  }, [message]);

  const fetchPredictions = async (text, model) => {
    try {
      const response = await fetch(`${API_URL}/predict`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          context: text,
          top_n: 5,
          model_type: model
        })
      });

      if (!response.ok) {
        throw new Error('API request failed');
      }

      const data = await response.json();
      setPredictions(data.predictions || []);
    } catch (error) {
      console.error('Prediction error:', error);
      setPredictions([]);
    }
  };

  const handleInput = (e) => {
    setMessage(e.target.value);
    if (textareaRef.current) {
      textareaRef.current.style.height = 'auto';
      textareaRef.current.style.height = textareaRef.current.scrollHeight + 'px';
    }
  };

  const handleKeyDown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSend();
    }
  };

  const handleSend = () => {
    if (!message.trim()) return;
    setMessage('');
    setPredictions([]);
    if (textareaRef.current) {
      textareaRef.current.style.height = 'auto';
    }
  };

  const insertPrediction = (word) => {
    // Append the predicted word to the current message
    const newMessage = message.trim() + ' ' + word + ' ';
    setMessage(newMessage);
    
    // Focus back to textarea and move cursor to end
    if (textareaRef.current) {
      textareaRef.current.focus();
      setTimeout(() => {
        const length = textareaRef.current.value.length;
        textareaRef.current.setSelectionRange(length, length);
      }, 0);
    }
  };

  const getRandomPosition = (index, total) => {
    if (!predictionAreaRef.current) return { x: 0, y: 0 };
    
    const areaWidth = predictionAreaRef.current.offsetWidth;
    const areaHeight = predictionAreaRef.current.offsetHeight;
    const bubbleWidth = 120;
    const bubbleHeight = 50;
    
    const angle = (index / total) * Math.PI * 2;
    const radius = 80 + Math.random() * 60;
    
    const centerX = areaWidth / 2;
    const centerY = areaHeight / 2;
    
    let x = centerX + Math.cos(angle) * radius - bubbleWidth / 2;
    let y = centerY + Math.sin(angle) * radius - bubbleHeight / 2;
    
    x += (Math.random() - 0.5) * 60;
    y += (Math.random() - 0.5) * 60;
    
    x = Math.max(20, Math.min(x, areaWidth - bubbleWidth - 20));
    y = Math.max(60, Math.min(y, areaHeight - bubbleHeight - 20));
    
    return { x, y };
  };

  const lastWord = message.trim().split(/\s+/).pop() || '...';

  return (
    <div className="app">
      <div className="phone-container">
        <div className="phone-header">
          <div className="status-bar">
            <span>{new Date().toLocaleTimeString('en-US', { hour: '2-digit', minute: '2-digit', hour12: false })}</span>
            <span>
              <svg width="16" height="12" viewBox="0 0 24 20" fill="none" stroke="currentColor" strokeWidth="2">
                <path d="M1 9l2 2c4.97-4.97 13.03-4.97 18 0l2-2C14.36 2.36 5.64 2.36 1 9z" />
                <path d="M5 13l2 2c2.76-2.76 7.24-2.76 10 0l2-2C14.14 8.14 9.86 8.14 5 13z" />
                <circle cx="12" cy="17" r="1" />
              </svg>
            </span>
          </div>
          <div className="app-info">
            <div className="app-icon">
              <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <path d="M8 12h.01M12 12h.01M16 12h.01M21 12c0 4.418-4.03 8-9 8a9.863 9.863 0 01-4.255-.949L3 20l1.395-3.72C3.512 15.042 3 13.574 3 12c0-4.418 4.03-8 9-8s9 3.582 9 8z" />
              </svg>
            </div>
            <div className="app-details">
              <h1>Word Prediction</h1>
              <span className="model-badge">{modelNames[currentModel]}</span>
            </div>
          </div>
        </div>

        <div className="prediction-area" ref={predictionAreaRef}>
          {message.trim() && (
            <div className="current-word-display active">
              Predicting: <span className="word">{lastWord}</span>
            </div>
          )}
          
          {predictions.length === 0 && !message.trim() && (
            <div className="empty-state">
              <div className="empty-state-icon">
                <svg width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" opacity="0.5">
                  <path d="M15 11.25l-3-3m0 0l-3 3m3-3v7.5M21 12a9 9 0 11-18 0 9 9 0 0118 0z" />
                  <path d="M9.75 9.75l4.5 4.5M10.5 12.75l3-3" />
                </svg>
              </div>
              <div>Start typing and watch predictions<br />float into view</div>
            </div>
          )}

          {predictions.map((pred, index) => {
            const pos = getRandomPosition(index, predictions.length);
            return (
              <div
                key={index}
                className="floating-bubble bubble-appear"
                style={{
                  left: `${pos.x}px`,
                  top: `${pos.y}px`,
                  animationDelay: `${index * 0.1}s`
                }}
                onClick={() => insertPrediction(pred.word)}
              >
                {pred.word}
              </div>
            );
          })}
        </div>

        <div className="input-container">
          {showMenu && (
            <div className="model-menu active">
              <div
                className={`model-option ${currentModel === 'bigram' ? 'active' : ''}`}
                onClick={() => {
                  setCurrentModel('bigram');
                  setShowMenu(false);
                }}
              >
                <div className="model-icon"></div>
                <div>Bigram Model</div>
              </div>
              <div
                className={`model-option ${currentModel === 'trigram' ? 'active' : ''}`}
                onClick={() => {
                  setCurrentModel('trigram');
                  setShowMenu(false);
                }}
              >
                <div className="model-icon"></div>
                <div>Trigram Model</div>
              </div>
            </div>
          )}

          <div className="input-wrapper">
            <button
              className="model-switch"
              onClick={() => setShowMenu(!showMenu)}
              title="Switch Model"
            >
              <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <circle cx="12" cy="12" r="3" />
                <path d="M19.4 15a1.65 1.65 0 00.33 1.82l.06.06a2 2 0 010 2.83 2 2 0 01-2.83 0l-.06-.06a1.65 1.65 0 00-1.82-.33 1.65 1.65 0 00-1 1.51V21a2 2 0 01-2 2 2 2 0 01-2-2v-.09A1.65 1.65 0 009 19.4a1.65 1.65 0 00-1.82.33l-.06.06a2 2 0 01-2.83 0 2 2 0 010-2.83l.06-.06a1.65 1.65 0 00.33-1.82 1.65 1.65 0 00-1.51-1H3a2 2 0 01-2-2 2 2 0 012-2h.09A1.65 1.65 0 004.6 9a1.65 1.65 0 00-.33-1.82l-.06-.06a2 2 0 010-2.83 2 2 0 012.83 0l.06.06a1.65 1.65 0 001.82.33H9a1.65 1.65 0 001 1.51V3a2 2 0 012-2 2 2 0 012 2v.09a1.65 1.65 0 001 1.51 1.65 1.65 0 001.82-.33l.06-.06a2 2 0 012.83 0 2 2 0 010 2.83l-.06.06a1.65 1.65 0 00-.33 1.82V9a1.65 1.65 0 001.51 1H21a2 2 0 012 2 2 2 0 01-2 2h-.09a1.65 1.65 0 00-1.51 1z" />
              </svg>
            </button>
            <textarea
              ref={textareaRef}
              placeholder="Type a message..."
              rows="1"
              value={message}
              onChange={handleInput}
              onKeyDown={handleKeyDown}
            />
            <button
              className="send-button"
              onClick={handleSend}
              disabled={!message.trim()}
            >
              <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <path d="M22 2L11 13M22 2l-7 20-4-9-9-4 20-7z" />
              </svg>
            </button>
          </div>
        </div>

        <div className="stats-footer">
          <span>{stats.chars} characters · {stats.words} words</span>
          <span>
            <span className="prediction-count">{predictions.length}</span> predictions
          </span>
        </div>
      </div>
    </div>
  );
}

export default App;
