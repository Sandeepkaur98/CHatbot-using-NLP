# College Query NLP Chatbot

An end-to-end, production-structured **College Query Intent Classification Chatbot** built with **NLTK**, **TF-IDF Vectorization**, and **Multinomial Naive Bayes**, served through both a **Streamlit** interactive UI and a **FastAPI** REST API.

## Architecture

```mermaid
flowchart LR
    U[User Query] --> P[NLTK TextPreprocessor<br/>Normalize · Tokenize · WordNet Lemmatize]
    P --> V[TfidfVectorizer<br/>Sublinear TF-IDF Features]
    V --> M[MultinomialNB Classifier<br/>Intent & Class Probabilities]
    M --> T{Confidence >= 0.16<br/>& Non-Zero Vector?}
    T -- Yes --> R[Matched Intent Response]
    T -- No --> F[Safe Fallback Response]
```

## Key Features

- **Real ML Pipeline End-to-End**: Both training (`train.py`) and live inference (`app.py`, `api.py`) share the exact same `TextPreprocessor` + `TfidfVectorizer` + `MultinomialNB` pipeline (`src/college_chatbot/`).
- **NLTK Text Preprocessing**: Lowercasing, punctuation normalization, Punkt word tokenization, and WordNet lemmatization with safe offline/fallback handling.
- **TF-IDF & Multinomial Naive Bayes**: Uses `TfidfVectorizer` (`sublinear_tf=True`) and `MultinomialNB` with stratified k-fold cross-validation hyperparameter tuning (`ngram_range`, `alpha`).
- **Confidence Calibration & OOV Guard**: Zero-vector detection for out-of-vocabulary inputs and a configurable probability threshold (`0.16` default) prevent forced misclassifications on unrelated queries.
- **Dual Delivery Interfaces**:
  - **Streamlit Chat App** (`app.py`): Interactive chat UI with live confidence breakdown, preprocessed token inspection, and sample query triggers.
  - **FastAPI Microservice** (`api.py`): Typed REST endpoints (`/health`, `/intents`, `/metrics`, `/chat`) with Pydantic request/response validation.
- **Reproducible Evaluation & Tests**: Stratified CV + holdout evaluation saved to `artifacts/metrics.json` and automated `unittest` coverage (`tests/test_chatbot.py`).

## Project Structure

```text
CHatbot-using-NLP/
├── api.py                        # FastAPI inference server
├── app.py                        # Streamlit interactive chat UI
├── train.py                      # CLI training & evaluation script
├── intents.json                  # 14 college-domain intents (203 patterns)
├── model.pkl                     # Trained MultinomialNB model
├── vectorizer.pkl                # Fitted TfidfVectorizer
├── artifacts/
│   └── metrics.json              # CV & holdout evaluation report
├── src/college_chatbot/
│   ├── __init__.py
│   ├── data.py                   # Intent dataset loader & schema validator
│   ├── model.py                  # Training, tuning, evaluation & IntentClassifier
│   └── preprocessing.py          # NLTK tokenization & WordNet lemmatization
└── tests/
    ├── __init__.py
    └── test_chatbot.py           # Dataset, NLP pipeline, model & API tests
```

## Quickstart

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Train & Evaluate the Model

```bash
python train.py
```

Latest evaluation results on the 14-intent college dataset (`203` patterns, `279` TF-IDF features):

| Metric | Score |
| :--- | :--- |
| 5-Fold Stratified CV Accuracy | `86.27%` (+/- `8.76%`) |
| 5-Fold Stratified CV Macro F1 | `0.8579` |
| Holdout Test Accuracy (20% split) | `82.93%` |
| Holdout Test Macro F1 | `0.8253` |

### 3. Run the Streamlit Chatbot UI

```bash
streamlit run app.py
```

### 4. Run the FastAPI Service

```bash
uvicorn api:app --reload
```

Example request:

```bash
curl -X POST "http://127.0.0.1:8000/chat" ^
  -H "Content-Type: application/json" ^
  -d "{\"query\": \"What is the annual tuition fee?\"}"
```

### 5. Run Automated Tests

```bash
python -m unittest discover -s tests -v
```

## License

This project is licensed under the [MIT License](LICENSE).
