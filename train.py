"""CLI entry point to train and evaluate the TF-IDF + MultinomialNB chatbot model."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running directly via `python train.py` without editable install
_SRC_DIR = Path(__file__).resolve().parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from college_chatbot.model import train_and_evaluate


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate the College Query Intent Classifier."
    )
    parser.add_argument(
        "--data",
        default="intents.json",
        help="Path to the intents JSON dataset (default: intents.json).",
    )
    parser.add_argument(
        "--model-out",
        default="model.pkl",
        help="Output path for trained MultinomialNB model (default: model.pkl).",
    )
    parser.add_argument(
        "--vectorizer-out",
        default="vectorizer.pkl",
        help="Output path for fitted TfidfVectorizer (default: vectorizer.pkl).",
    )
    parser.add_argument(
        "--metrics-out",
        default="artifacts/metrics.json",
        help="Output path for evaluation metrics JSON (default: artifacts/metrics.json).",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Holdout test fraction for evaluation (default: 0.2).",
    )
    parser.add_argument(
        "--no-tune",
        action="store_true",
        help="Skip CV hyperparameter tuning and use default (ngram=(1,2), alpha=0.5).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    summary = train_and_evaluate(
        intents_path=args.data,
        model_path=args.model_out,
        vectorizer_path=args.vectorizer_out,
        metrics_path=args.metrics_out,
        test_size=args.test_size,
        tune=not args.no_tune,
        download_nltk=True,
    )

    print("Model trained and evaluated successfully!")
    print(f"Intents:          {summary.num_intents}")
    print(f"Training samples: {summary.num_patterns}")
    print(f"TF-IDF vocab:     {summary.vocab_size} features")
    print(f"Best params:      {summary.best_params}")
    print(
        f"{summary.cv_folds}-Fold CV Acc:   "
        f"{summary.cv_accuracy_mean:.4f} +/- {summary.cv_accuracy_std:.4f}"
    )
    print(f"{summary.cv_folds}-Fold CV F1:    {summary.cv_macro_f1_mean:.4f}")
    print(f"Holdout Accuracy: {summary.holdout_accuracy:.4f}")
    print(f"Holdout Macro F1: {summary.holdout_macro_f1:.4f}")
    print(f"Saved artifacts:  {summary.model_path}, {summary.vectorizer_path}, {summary.metrics_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
