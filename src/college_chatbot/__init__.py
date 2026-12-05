"""College Query Intent Classification Chatbot package."""

from .data import IntentDataset, load_intents
from .model import IntentClassifier, PredictionResult, train_and_evaluate
from .preprocessing import TextPreprocessor, ensure_nltk_resources

__all__ = [
    "IntentClassifier",
    "IntentDataset",
    "PredictionResult",
    "TextPreprocessor",
    "ensure_nltk_resources",
    "load_intents",
    "train_and_evaluate",
]
