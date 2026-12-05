"""NLTK-based text preprocessing utilities for intent classification."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Iterable

import nltk
from nltk.stem import WordNetLemmatizer

logger = logging.getLogger(__name__)

_PROJECT_NLTK_DIR = Path(__file__).resolve().parents[2] / ".nltk_data"
if _PROJECT_NLTK_DIR.exists() and str(_PROJECT_NLTK_DIR) not in nltk.data.path:
    nltk.data.path.insert(0, str(_PROJECT_NLTK_DIR))

REQUIRED_NLTK_RESOURCES: tuple[tuple[str, str], ...] = (
    ("punkt", "tokenizers/punkt"),
    ("punkt_tab", "tokenizers/punkt_tab"),
    ("wordnet", "corpora/wordnet"),
    ("omw-1.4", "corpora/omw-1.4"),
)

_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]+")
_MULTI_SPACE_RE = re.compile(r"\s+")


def ensure_nltk_resources(download_if_missing: bool = True) -> dict[str, bool]:
    """Ensure required NLTK corpora/tokenizers are available locally.

    Returns a mapping from resource name to availability boolean without
    forcing redundant downloads when already cached.
    """
    status: dict[str, bool] = {}
    for name, resource_path in REQUIRED_NLTK_RESOURCES:
        try:
            nltk.data.find(resource_path)
            status[name] = True
        except (LookupError, PermissionError, OSError):
            if not download_if_missing:
                status[name] = False
                continue
            try:
                _PROJECT_NLTK_DIR.mkdir(parents=True, exist_ok=True)
                nltk.download(name, download_dir=str(_PROJECT_NLTK_DIR), quiet=True)
                if str(_PROJECT_NLTK_DIR) not in nltk.data.path:
                    nltk.data.path.insert(0, str(_PROJECT_NLTK_DIR))
                nltk.data.find(resource_path)
                status[name] = True
            except Exception as exc:  # pragma: no cover - network/offline fallback
                logger.warning("Could not download NLTK resource '%s': %s", name, exc)
                status[name] = False
    return status


class TextPreprocessor:
    """Normalizes, tokenizes, and lemmatizes user queries via NLTK."""

    def __init__(self, download_if_missing: bool = False) -> None:
        self._resource_status = ensure_nltk_resources(
            download_if_missing=download_if_missing
        )
        self._lemmatizer = WordNetLemmatizer()
        self._wordnet_available = self._resource_status.get("wordnet", False)
        self._punkt_available = self._resource_status.get(
            "punkt_tab", False
        ) or self._resource_status.get("punkt", False)

    def normalize(self, text: str) -> str:
        """Lowercase and strip punctuation while keeping alphanumeric tokens."""
        cleaned = _NON_ALNUM_RE.sub(" ", text.lower())
        return _MULTI_SPACE_RE.sub(" ", cleaned).strip()

    def tokenize(self, text: str) -> list[str]:
        """Tokenize normalized text using NLTK Punkt with safe regex fallback."""
        normalized = self.normalize(text)
        if not normalized:
            return []
        if self._punkt_available:
            try:
                return nltk.word_tokenize(normalized)
            except (LookupError, PermissionError, OSError):
                pass
        return normalized.split()

    def lemmatize_tokens(self, tokens: Iterable[str]) -> list[str]:
        """Lemmatize tokens with WordNet when available."""
        if not self._wordnet_available:
            return list(tokens)
        try:
            return [self._lemmatizer.lemmatize(tok) for tok in tokens]
        except (LookupError, PermissionError, OSError):
            return list(tokens)

    def preprocess(self, text: str) -> str:
        """Run full normalization -> tokenization -> lemmatization pipeline."""
        tokens = self.tokenize(text)
        lemmas = self.lemmatize_tokens(tokens)
        return " ".join(lemmas)

    def preprocess_batch(self, texts: Iterable[str]) -> list[str]:
        """Preprocess an iterable of text strings."""
        return [self.preprocess(t) for t in texts]
