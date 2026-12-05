"""Automated test suite for the College Query NLP Chatbot."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from api import app as fastapi_app
from college_chatbot.data import load_intents
from college_chatbot.model import DEFAULT_CONFIDENCE_THRESHOLD, IntentClassifier, train_and_evaluate
from college_chatbot.preprocessing import TextPreprocessor


class TestDatasetAndPreprocessing(unittest.TestCase):
    def test_intents_json_valid_and_rich(self) -> None:
        dataset = load_intents(ROOT_DIR / "intents.json")
        self.assertGreaterEqual(len(dataset.intents), 10)
        for record in dataset.intents:
            self.assertGreaterEqual(len(record.patterns), 5)
            self.assertGreaterEqual(len(record.responses), 1)

    def test_invalid_duplicate_tag_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_path = Path(tmp) / "bad_intents.json"
            bad_path.write_text(
                json.dumps(
                    {
                        "intents": [
                            {"tag": "dup", "patterns": ["hi"], "responses": ["hello"]},
                            {"tag": "dup", "patterns": ["hey"], "responses": ["yo"]},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_intents(bad_path)

    def test_text_preprocessor_normalizes_punctuation_and_case(self) -> None:
        preprocessor = TextPreprocessor(download_if_missing=False)
        result = preprocessor.preprocess("  What's the FEE structure???  ")
        self.assertEqual(result, result.lower())
        self.assertNotIn("?", result)
        self.assertIn("fee", result)
        self.assertIn("structure", result)


class TestTrainingAndInference(unittest.TestCase):
    def test_train_and_predict_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            model_path = tmp_dir / "model.pkl"
            vec_path = tmp_dir / "vectorizer.pkl"
            metrics_path = tmp_dir / "metrics.json"

            summary = train_and_evaluate(
                intents_path=ROOT_DIR / "intents.json",
                model_path=model_path,
                vectorizer_path=vec_path,
                metrics_path=metrics_path,
                tune=False,
                download_nltk=False,
            )

            self.assertTrue(model_path.exists())
            self.assertTrue(vec_path.exists())
            self.assertTrue(metrics_path.exists())
            self.assertGreater(summary.cv_accuracy_mean, 0.70)

            classifier = IntentClassifier.from_artifacts(
                intents_path=ROOT_DIR / "intents.json",
                model_path=model_path,
                vectorizer_path=vec_path,
                download_nltk=False,
            )

            fees_pred = classifier.predict("How much is the annual tuition fee?")
            self.assertEqual(fees_pred.intent, "fees")
            self.assertFalse(fees_pred.is_fallback)
            self.assertGreater(fees_pred.confidence, DEFAULT_CONFIDENCE_THRESHOLD)

            admission_pred = classifier.predict("What is the admission procedure?")
            self.assertEqual(admission_pred.intent, "admission")
            self.assertFalse(admission_pred.is_fallback)

            oov_pred = classifier.predict("xyzzyx qwertyuiop asdfghjkl")
            self.assertTrue(oov_pred.is_fallback)
            self.assertEqual(oov_pred.intent, "fallback")
            self.assertEqual(oov_pred.confidence, 0.0)

            empty_pred = classifier.predict("   ???   ")
            self.assertTrue(empty_pred.is_fallback)
            self.assertEqual(empty_pred.intent, "fallback")


class TestFastAPIEndpoints(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(fastapi_app)

    def test_health_endpoint(self) -> None:
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["status"], "ok")
        self.assertEqual(body["model"], "MultinomialNB")
        self.assertEqual(body["vectorizer"], "TfidfVectorizer")

    def test_intents_endpoint(self) -> None:
        resp = self.client.get("/intents")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertGreaterEqual(len(body["intents"]), 10)

    def test_chat_endpoint_in_domain_and_fallback(self) -> None:
        resp = self.client.post("/chat", json={"query": "When are the semester exams?"})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["intent"], "exams")
        self.assertFalse(body["is_fallback"])
        self.assertGreater(len(body["top_intents"]), 0)

        fallback_resp = self.client.post("/chat", json={"query": "zzzzqqqqwwww"})
        self.assertEqual(fallback_resp.status_code, 200)
        fallback_body = fallback_resp.json()
        self.assertTrue(fallback_body["is_fallback"])
        self.assertEqual(fallback_body["intent"], "fallback")


if __name__ == "__main__":
    unittest.main(verbosity=2)
