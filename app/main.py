from __future__ import annotations

from pathlib import Path

import joblib
from fastapi import FastAPI, HTTPException

from app.schema import PredictRequest, PredictResponse

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "sms_spam_model.joblib"

# Common spam keywords not well-represented in the 2012 dataset
SPAM_KEYWORDS = {
    "iphone", "android", "gift card", "bitcoin", "crypto", "click here",
    "act now", "limited time", "congratulations", "you won", "winner",
    "free money", "no cost", "risk free", "subscribe", "unsubscribe",
    "for free", "free!!!", "visit now", "buy now", "order now",
}


def has_spam_signals(text: str) -> bool:
    """Check if text contains modern spam keywords or patterns."""
    text_lower = text.lower()
    # Check keywords
    if any(kw in text_lower for kw in SPAM_KEYWORDS):
        return True
    # Check for excessive exclamation marks (common spam pattern)
    if text.count("!") >= 3:
        return True
    # Check for ALL CAPS words (3+ chars)
    words = text.split()
    caps_words = sum(1 for w in words if w.isupper() and len(w) >= 3)
    if caps_words >= 2:
        return True
    return False


app = FastAPI(title="SMS Spam Classifier", version="1.0.0")

# Global model variable
model = None


@app.on_event("startup")
def load_model() -> None:
    global model
    if not MODEL_PATH.exists():
        raise RuntimeError(
            f"Model file not found at {MODEL_PATH}. Run scripts/train.py first."
        )
    model = joblib.load(MODEL_PATH)


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest) -> PredictResponse:
    global model
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded")

    # Pass raw text directly to the pipeline (it handles vectorization internally)
    probs = model.predict_proba([payload.text])[0]
    
    # Get class indices
    classes = list(model.classes_)
    spam_idx = classes.index("spam") if "spam" in classes else 1
    ham_idx = classes.index("ham") if "ham" in classes else 0
    
    # Boost spam probability if modern spam signals detected
    if has_spam_signals(payload.text):
        # Boost spam prob by 0.3, cap at 0.95
        probs[spam_idx] = min(0.95, probs[spam_idx] + 0.3)
        probs[ham_idx] = 1.0 - probs[spam_idx]
    
    spam_prob = float(probs[spam_idx])
    ham_prob = float(probs[ham_idx])
    
    # Threshold logic: spam if probability > 0.6
    label = "spam" if spam_prob > 0.6 else "ham"
    
    return PredictResponse(
        label=label,
        spam_probability=spam_prob,
        ham_probability=ham_prob,
    )


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}
