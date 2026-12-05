"""FastAPI inference service for the College Query NLP Chatbot."""

from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

_SRC_DIR = Path(__file__).resolve().parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from college_chatbot.model import DEFAULT_CONFIDENCE_THRESHOLD, IntentClassifier

BASE_DIR = Path(__file__).resolve().parent
INTENTS_PATH = BASE_DIR / "intents.json"
MODEL_PATH = BASE_DIR / "model.pkl"
VECTORIZER_PATH = BASE_DIR / "vectorizer.pkl"
METRICS_PATH = BASE_DIR / "artifacts" / "metrics.json"


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500, description="User query text")
    top_k: int = Field(default=3, ge=1, le=10, description="Number of top intents to return")


class IntentScoreSchema(BaseModel):
    intent: str
    confidence: float


class ChatResponse(BaseModel):
    query: str
    preprocessed_query: str
    intent: str
    confidence: float
    response: str
    top_intents: list[IntentScoreSchema]
    is_fallback: bool
    latency_ms: float


@lru_cache(maxsize=1)
def get_classifier() -> IntentClassifier:
    """Load and cache the trained TF-IDF + MultinomialNB classifier."""
    return IntentClassifier.from_artifacts(
        intents_path=INTENTS_PATH,
        model_path=MODEL_PATH,
        vectorizer_path=VECTORIZER_PATH,
        confidence_threshold=DEFAULT_CONFIDENCE_THRESHOLD,
        download_nltk=False,
    )


app = FastAPI(
    title="College Query NLP Chatbot API",
    description=(
        "Intent classification API powered by NLTK preprocessing, "
        "TF-IDF vectorization, and Multinomial Naive Bayes."
    ),
    version="1.0.0",
)


@app.get("/health")
def health_check() -> dict[str, Any]:
    """Return service health and loaded model metadata."""
    clf = get_classifier()
    return {
        "status": "ok",
        "model": type(clf.model).__name__,
        "vectorizer": type(clf.vectorizer).__name__,
        "num_intents": len(clf.dataset.intents),
        "vocab_size": len(clf.vectorizer.vocabulary_),
    }


@app.get("/intents")
def list_intents() -> dict[str, Any]:
    """List supported college query intents and pattern counts."""
    clf = get_classifier()
    return {
        "intents": [
            {"tag": record.tag, "num_patterns": len(record.patterns)}
            for record in clf.dataset.intents
        ]
    }


@app.get("/metrics")
def get_metrics() -> dict[str, Any]:
    """Return latest training and evaluation metrics."""
    if not METRICS_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="Metrics file not found. Run `python train.py` first.",
        )
    with METRICS_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


@app.post("/chat", response_model=ChatResponse)
def chat(payload: ChatRequest) -> dict[str, Any]:
    """Classify a college query and return the predicted intent and response."""
    clf = get_classifier()
    result = clf.predict(payload.query, top_k=payload.top_k)
    return result.to_dict()
