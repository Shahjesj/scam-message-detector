"""API + predictor tests using a tiny randomly-initialised DistilBERT.

The real fine-tuned model is large; for fast CI-style tests we build a
miniature model with the same architecture/config shape and save it to a
temp dir. Prediction *shape* and API behaviour are what is tested here;
accuracy is proven by the real training run (docs/metrics.json).
"""

import pytest
from fastapi.testclient import TestClient

from scam_detector import app as app_module
from scam_detector.model import ScamDetector


@pytest.fixture(scope="module")
def tiny_model_dir(tmp_path_factory):
    from transformers import (
        AutoTokenizer,
        DistilBertConfig,
        DistilBertForSequenceClassification,
    )

    out = tmp_path_factory.mktemp("tiny-model")
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    config = DistilBertConfig(
        vocab_size=tokenizer.vocab_size,
        n_layers=1,
        dim=32,
        hidden_dim=64,
        n_heads=2,
        num_labels=2,
        id2label={0: "legitimate", 1: "scam"},
        label2id={"legitimate": 0, "scam": 1},
    )
    model = DistilBertForSequenceClassification(config)
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    return out


@pytest.fixture(scope="module")
def detector(tiny_model_dir):
    return ScamDetector(tiny_model_dir)


def test_predict_shape(detector):
    result = detector.predict("Your account will be blocked, verify now at bit.ly/x")
    assert result["label"] in {"scam", "legitimate"}
    assert 0.0 <= result["confidence"] <= 1.0
    assert 0.0 <= result["scam_probability"] <= 1.0
    assert isinstance(result["signals"], list)
    assert result["explanation"]


def test_predict_empty_raises(detector):
    with pytest.raises(ValueError):
        detector.predict("   ")


def test_missing_model_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        ScamDetector(tmp_path / "nope")


@pytest.fixture()
def client(detector, monkeypatch):
    monkeypatch.setattr(app_module, "get_detector", lambda: detector)
    return TestClient(app_module.app)


def test_health_endpoint(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["model_loaded"] is True


def test_predict_endpoint(client):
    resp = client.post("/predict", json={"text": "You won a lottery prize, claim now!"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["label"] in {"scam", "legitimate"}
    assert 0.0 <= body["scam_probability"] <= 1.0
    assert "explanation" in body


def test_predict_endpoint_rejects_empty(client):
    assert client.post("/predict", json={"text": ""}).status_code == 422
    assert client.post("/predict", json={}).status_code == 422


def test_index_serves_ui(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert "Scam Message Detector" in resp.text
