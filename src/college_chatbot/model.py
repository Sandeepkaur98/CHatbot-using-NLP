"""TF-IDF + Multinomial Naive Bayes intent classification model and evaluation."""

from __future__ import annotations

import json
import pickle
import random
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB

from .data import IntentDataset, load_intents
from .preprocessing import TextPreprocessor

DEFAULT_CONFIDENCE_THRESHOLD = 0.22

FALLBACK_RESPONSE = (
    "I'm not fully sure I understood that query. I can help with college "
    "admissions, fees, scholarships, courses, exams, library, hostel, "
    "placements, campus timings, and contact details. Could you rephrase?"
)


@dataclass(frozen=True)
class IntentScore:
    """Single candidate intent and its predicted probability."""

    intent: str
    confidence: float


@dataclass(frozen=True)
class PredictionResult:
    """Structured prediction output returned by IntentClassifier."""

    query: str
    preprocessed_query: str
    intent: str
    confidence: float
    response: str
    top_intents: tuple[IntentScore, ...]
    is_fallback: bool
    latency_ms: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize prediction result into a JSON-compatible dictionary."""
        return {
            "query": self.query,
            "preprocessed_query": self.preprocessed_query,
            "intent": self.intent,
            "confidence": round(self.confidence, 4),
            "response": self.response,
            "top_intents": [
                {"intent": item.intent, "confidence": round(item.confidence, 4)}
                for item in self.top_intents
            ],
            "is_fallback": self.is_fallback,
            "latency_ms": round(self.latency_ms, 3),
        }


@dataclass(frozen=True)
class TrainingSummary:
    """Summary of model training, cross-validation, and holdout evaluation."""

    trained_at_utc: str
    num_intents: int
    num_patterns: int
    vocab_size: int
    best_params: dict[str, Any]
    cv_folds: int
    cv_accuracy_mean: float
    cv_accuracy_std: float
    cv_macro_f1_mean: float
    holdout_accuracy: float
    holdout_macro_f1: float
    holdout_weighted_f1: float
    classification_report: dict[str, Any]
    model_path: str
    vectorizer_path: str
    metrics_path: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize training summary to dictionary."""
        return asdict(self)


def _select_best_hyperparams(
    texts: list[str],
    labels: list[str],
    cv_splitter: StratifiedKFold,
    tune: bool,
) -> tuple[tuple[int, int], float]:
    """Select optimal (ngram_range, alpha) using stratified cross-validation."""
    if not tune:
        return (1, 2), 0.5

    candidate_ngrams: tuple[tuple[int, int], ...] = ((1, 1), (1, 2))
    candidate_alphas: tuple[float, ...] = (0.1, 0.25, 0.5, 1.0)

    best_score = -1.0
    best_params: tuple[tuple[int, int], float] = ((1, 2), 0.5)

    y_arr = np.asarray(labels)
    for ngram_range in candidate_ngrams:
        for alpha in candidate_alphas:
            fold_f1s: list[float] = []
            for train_idx, val_idx in cv_splitter.split(texts, y_arr):
                x_tr = [texts[i] for i in train_idx]
                y_tr = y_arr[train_idx]
                x_va = [texts[i] for i in val_idx]
                y_va = y_arr[val_idx]

                vec = TfidfVectorizer(
                    ngram_range=ngram_range,
                    sublinear_tf=True,
                    min_df=1,
                )
                x_tr_vec = vec.fit_transform(x_tr)
                x_va_vec = vec.transform(x_va)

                clf = MultinomialNB(alpha=alpha)
                clf.fit(x_tr_vec, y_tr)
                preds = clf.predict(x_va_vec)
                fold_f1s.append(f1_score(y_va, preds, average="macro", zero_division=0))

            mean_f1 = float(np.mean(fold_f1s))
            if mean_f1 > best_score:
                best_score = mean_f1
                best_params = (ngram_range, alpha)

    return best_params


def train_and_evaluate(
    intents_path: str | Path = "intents.json",
    model_path: str | Path = "model.pkl",
    vectorizer_path: str | Path = "vectorizer.pkl",
    metrics_path: str | Path = "artifacts/metrics.json",
    test_size: float = 0.2,
    tune: bool = True,
    random_state: int = 42,
    download_nltk: bool = True,
) -> TrainingSummary:
    """Train TF-IDF + MultinomialNB classifier, evaluate it, and save artifacts."""
    dataset = load_intents(intents_path)
    raw_texts, labels = dataset.training_pairs

    preprocessor = TextPreprocessor(download_if_missing=download_nltk)
    processed_texts = preprocessor.preprocess_batch(raw_texts)

    # Determine safe stratified CV fold count based on smallest class size
    _, counts = np.unique(labels, return_counts=True)
    min_class_count = int(counts.min())
    cv_folds = max(2, min(5, min_class_count))
    cv_splitter = StratifiedKFold(
        n_splits=cv_folds, shuffle=True, random_state=random_state
    )

    ngram_range, alpha = _select_best_hyperparams(
        processed_texts, labels, cv_splitter, tune=tune
    )

    # Cross-validation evaluation on chosen configuration
    cv_vectorizer = TfidfVectorizer(
        ngram_range=ngram_range,
        sublinear_tf=True,
        min_df=1,
    )
    x_all_cv = cv_vectorizer.fit_transform(processed_texts)
    cv_clf = MultinomialNB(alpha=alpha)
    cv_acc_scores = cross_val_score(
        cv_clf, x_all_cv, labels, cv=cv_splitter, scoring="accuracy"
    )
    cv_f1_scores = cross_val_score(
        cv_clf, x_all_cv, labels, cv=cv_splitter, scoring="f1_macro"
    )

    # Stratified holdout evaluation
    x_train, x_test, y_train, y_test = train_test_split(
        processed_texts,
        labels,
        test_size=test_size,
        random_state=random_state,
        stratify=labels if min_class_count >= 2 else None,
    )
    holdout_vectorizer = TfidfVectorizer(
        ngram_range=ngram_range,
        sublinear_tf=True,
        min_df=1,
    )
    x_train_vec = holdout_vectorizer.fit_transform(x_train)
    x_test_vec = holdout_vectorizer.transform(x_test)

    holdout_model = MultinomialNB(alpha=alpha)
    holdout_model.fit(x_train_vec, y_train)
    y_pred = holdout_model.predict(x_test_vec)

    holdout_acc = float(accuracy_score(y_test, y_pred))
    holdout_macro_f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
    holdout_weighted_f1 = float(
        f1_score(y_test, y_pred, average="weighted", zero_division=0)
    )
    report_dict = classification_report(
        y_test, y_pred, output_dict=True, zero_division=0
    )

    # Final model fit on full dataset for production deployment
    final_vectorizer = TfidfVectorizer(
        ngram_range=ngram_range,
        sublinear_tf=True,
        min_df=1,
    )
    x_full = final_vectorizer.fit_transform(processed_texts)
    final_model = MultinomialNB(alpha=alpha)
    final_model.fit(x_full, labels)

    model_out = Path(model_path)
    vectorizer_out = Path(vectorizer_path)
    metrics_out = Path(metrics_path)
    model_out.parent.mkdir(parents=True, exist_ok=True)
    vectorizer_out.parent.mkdir(parents=True, exist_ok=True)
    metrics_out.parent.mkdir(parents=True, exist_ok=True)

    with model_out.open("wb") as f:
        pickle.dump(final_model, f)
    with vectorizer_out.open("wb") as f:
        pickle.dump(final_vectorizer, f)

    summary = TrainingSummary(
        trained_at_utc=datetime.now(timezone.utc).isoformat(),
        num_intents=len(dataset.intents),
        num_patterns=len(raw_texts),
        vocab_size=len(final_vectorizer.vocabulary_),
        best_params={
            "ngram_range": list(ngram_range),
            "alpha": alpha,
            "sublinear_tf": True,
        },
        cv_folds=cv_folds,
        cv_accuracy_mean=float(np.mean(cv_acc_scores)),
        cv_accuracy_std=float(np.std(cv_acc_scores)),
        cv_macro_f1_mean=float(np.mean(cv_f1_scores)),
        holdout_accuracy=holdout_acc,
        holdout_macro_f1=holdout_macro_f1,
        holdout_weighted_f1=holdout_weighted_f1,
        classification_report=report_dict,
        model_path=str(model_out),
        vectorizer_path=str(vectorizer_out),
        metrics_path=str(metrics_out),
    )

    with metrics_out.open("w", encoding="utf-8") as f:
        json.dump(summary.to_dict(), f, indent=2)

    return summary


class IntentClassifier:
    """Inference wrapper for TF-IDF + Multinomial Naive Bayes intent classification."""

    def __init__(
        self,
        model: MultinomialNB,
        vectorizer: TfidfVectorizer,
        dataset: IntentDataset,
        preprocessor: TextPreprocessor | None = None,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        rng: random.Random | None = None,
    ) -> None:
        self.model = model
        self.vectorizer = vectorizer
        self.dataset = dataset
        self.preprocessor = preprocessor or TextPreprocessor(download_if_missing=False)
        self.confidence_threshold = confidence_threshold
        self._rng = rng or random.Random()

    @classmethod
    def from_artifacts(
        cls,
        intents_path: str | Path = "intents.json",
        model_path: str | Path = "model.pkl",
        vectorizer_path: str | Path = "vectorizer.pkl",
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        download_nltk: bool = False,
    ) -> "IntentClassifier":
        """Load trained model, TF-IDF vectorizer, and intents dataset from disk."""
        with Path(model_path).open("rb") as f:
            model = pickle.load(f)
        with Path(vectorizer_path).open("rb") as f:
            vectorizer = pickle.load(f)
        dataset = load_intents(intents_path)
        preprocessor = TextPreprocessor(download_if_missing=download_nltk)
        return cls(
            model=model,
            vectorizer=vectorizer,
            dataset=dataset,
            preprocessor=preprocessor,
            confidence_threshold=confidence_threshold,
        )

    def predict(self, query: str, top_k: int = 3) -> PredictionResult:
        """Classify a user query into an intent and select an appropriate response."""
        start = time.perf_counter()
        cleaned_query = query.strip()
        preprocessed = self.preprocessor.preprocess(cleaned_query)

        if not preprocessed:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return PredictionResult(
                query=query,
                preprocessed_query=preprocessed,
                intent="fallback",
                confidence=0.0,
                response=FALLBACK_RESPONSE,
                top_intents=(),
                is_fallback=True,
                latency_ms=elapsed_ms,
            )

        vector = self.vectorizer.transform([preprocessed])
        if vector.nnz == 0:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return PredictionResult(
                query=query,
                preprocessed_query=preprocessed,
                intent="fallback",
                confidence=0.0,
                response=FALLBACK_RESPONSE,
                top_intents=(),
                is_fallback=True,
                latency_ms=elapsed_ms,
            )

        probabilities = self.model.predict_proba(vector)[0]
        classes = self.model.classes_
        ranked_indices = np.argsort(probabilities)[::-1]

        top_scores = tuple(
            IntentScore(
                intent=str(classes[idx]),
                confidence=float(probabilities[idx]),
            )
            for idx in ranked_indices[: max(1, top_k)]
        )

        best = top_scores[0]
        is_fallback = best.confidence < self.confidence_threshold
        if is_fallback:
            response = FALLBACK_RESPONSE
            predicted_intent = "fallback"
        else:
            candidates = self.dataset.responses_by_tag.get(best.intent)
            response = (
                self._rng.choice(candidates)
                if candidates
                else FALLBACK_RESPONSE
            )
            predicted_intent = best.intent

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return PredictionResult(
            query=query,
            preprocessed_query=preprocessed,
            intent=predicted_intent,
            confidence=best.confidence,
            response=response,
            top_intents=top_scores,
            is_fallback=is_fallback,
            latency_ms=elapsed_ms,
        )
