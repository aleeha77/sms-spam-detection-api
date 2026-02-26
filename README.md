# SMS Spam Detection API (FastAPI)

## Overview

This project provides a production ready REST API for serving an SMS Spam Detection machine learning model.
The API allows real-time classification of SMS messages and returns both predicted label and probability scores.

## Tech Stack

- Python
- Scikit-learn
- FastAPI
- Uvicorn
- Joblib

## Project Structure

```
app/
  ├── main.py                # FastAPI application
  ├── schema.py              # Request/response validation
data/
  ├── SMSSpamCollection      # Dataset (auto-downloaded)
models/
  ├── sms_spam_model.joblib  # Trained ML model
scripts/
  ├── train.py               # Model training script
.dockerignore
.gitignore
Dockerfile
pyproject.toml
README.md
requirements.txt
```

## Endpoints

### Health Check

**GET** `/health`

Returns API status.

### Predict

**POST** `/predict`

**Request:**
```json
{
  "text": "Call now to claim your prize"
}
```

**Response:**
```json
{
  "label": "spam",
  "spam_probability": 0.87,
  "ham_probability": 0.12
}
```

## How to Run Locally

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Access API at: http://127.0.0.1:8000/docs

## Model Details

- Text vectorization using TF-IDF
- Classification using Logistic Regression
- Model saved using joblib

## Deployment Ready

The application includes a Dockerfile for containerized deployment.
