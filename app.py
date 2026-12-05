"""Streamlit UI for the College Query NLP Chatbot (NLTK + TF-IDF + MultinomialNB)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st

_SRC_DIR = Path(__file__).resolve().parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from college_chatbot.model import (
    DEFAULT_CONFIDENCE_THRESHOLD,
    IntentClassifier,
    train_and_evaluate,
)

BASE_DIR = Path(__file__).resolve().parent
INTENTS_PATH = BASE_DIR / "intents.json"
MODEL_PATH = BASE_DIR / "model.pkl"
VECTORIZER_PATH = BASE_DIR / "vectorizer.pkl"
METRICS_PATH = BASE_DIR / "artifacts" / "metrics.json"

SAMPLE_QUERIES = [
    "How do I apply for admission?",
    "What is the annual tuition fee?",
    "Are merit scholarships available?",
    "When do semester exams start?",
    "Tell me about hostel facilities",
    "Which companies visit for placements?",
    "What are the library timings?",
]


@st.cache_resource
def load_classifier() -> IntentClassifier:
    """Load trained artifacts, or train automatically on first run if missing."""
    if not MODEL_PATH.exists() or not VECTORIZER_PATH.exists():
        train_and_evaluate(
            intents_path=INTENTS_PATH,
            model_path=MODEL_PATH,
            vectorizer_path=VECTORIZER_PATH,
            metrics_path=METRICS_PATH,
            download_nltk=True,
        )
    return IntentClassifier.from_artifacts(
        intents_path=INTENTS_PATH,
        model_path=MODEL_PATH,
        vectorizer_path=VECTORIZER_PATH,
        confidence_threshold=DEFAULT_CONFIDENCE_THRESHOLD,
        download_nltk=False,
    )


def load_metrics() -> dict | None:
    """Load evaluation metrics JSON if available."""
    if not METRICS_PATH.exists():
        return None
    with METRICS_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    st.set_page_config(
        page_title="College Query NLP Chatbot",
        page_icon="🎓",
        layout="centered",
    )

    classifier = load_classifier()
    metrics = load_metrics()

    st.title("🎓 College Query NLP Chatbot")
    st.caption(
        "Automated college helpdesk powered by **NLTK** preprocessing, "
        "**TF-IDF Vectorization**, and **Multinomial Naive Bayes**."
    )

    with st.sidebar:
        st.header("Model Configuration")
        threshold = st.slider(
            "Confidence Threshold",
            min_value=0.05,
            max_value=0.80,
            value=DEFAULT_CONFIDENCE_THRESHOLD,
            step=0.01,
            help="Queries below this probability trigger a safe fallback response.",
        )
        classifier.confidence_threshold = threshold

        if metrics:
            st.subheader("Evaluation Summary")
            col1, col2 = st.columns(2)
            col1.metric("CV Accuracy", f"{metrics['cv_accuracy_mean']:.1%}")
            col2.metric("Holdout Acc", f"{metrics['holdout_accuracy']:.1%}")
            st.caption(
                f"{metrics['num_intents']} intents · {metrics['num_patterns']} patterns · "
                f"{metrics['vocab_size']} TF-IDF features"
            )

        st.subheader("Try Sample Queries")
        for sample in SAMPLE_QUERIES:
            if st.button(sample, use_container_width=True):
                st.session_state["pending_query"] = sample

        if st.button("Clear Conversation", use_container_width=True):
            st.session_state["messages"] = []
            st.rerun()

    if "messages" not in st.session_state:
        st.session_state["messages"] = [
            {
                "role": "assistant",
                "content": (
                    "Hello! Ask me about admissions, fees, scholarships, courses, "
                    "exams, library, hostel, placements, campus timings, or contact info."
                ),
                "meta": None,
            }
        ]

    for msg in st.session_state["messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("meta"):
                meta = msg["meta"]
                with st.expander(
                    f"NLP Diagnostics · Intent: `{meta['intent']}` "
                    f"({meta['confidence']:.1%}) · {meta['latency_ms']:.1f} ms"
                ):
                    st.write(f"**Preprocessed tokens:** `{meta['preprocessed_query']}`")
                    if meta["top_intents"]:
                        st.write("**Top Candidate Intents:**")
                        for item in meta["top_intents"]:
                            st.progress(
                                min(1.0, max(0.0, item["confidence"])),
                                text=f"{item['intent']}: {item['confidence']:.1%}",
                            )

    user_query = st.chat_input("Ask a college query (e.g., What is the fee structure?)")
    if "pending_query" in st.session_state:
        user_query = st.session_state.pop("pending_query")

    if user_query:
        st.session_state["messages"].append(
            {"role": "user", "content": user_query, "meta": None}
        )
        result = classifier.predict(user_query, top_k=3)
        st.session_state["messages"].append(
            {
                "role": "assistant",
                "content": result.response,
                "meta": result.to_dict(),
            }
        )
        st.rerun()


if __name__ == "__main__":
    main()
