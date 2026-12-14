"""Load the fine-tuned model and predict scam vs legitimate."""

from __future__ import annotations

import os
from pathlib import Path

from .data import LABEL_NAMES, normalize
from .explain import extract_signals, verdict_text

DEFAULT_MODEL_DIR = Path(__file__).resolve().parents[2] / "models" / "scam-detector"
MAX_LENGTH = 96


class ScamDetector:
    """Wraps the fine-tuned small pretrained BERT classifier.

    ``model_dir`` must contain the fine-tuned weights + tokenizer saved by
    scripts/train.py. Raises FileNotFoundError with instructions if the
    model has not been trained yet.
    """

    def __init__(self, model_dir: str | Path | None = None):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._torch = torch
        path = Path(model_dir or os.environ.get("SCAM_MODEL_DIR", DEFAULT_MODEL_DIR))
        if not (path / "config.json").exists():
            raise FileNotFoundError(
                f"No fine-tuned model found at {path}. Train it first: "
                "python scripts/train.py"
            )
        self.model_dir = path
        self.tokenizer = AutoTokenizer.from_pretrained(str(path))
        self.model = AutoModelForSequenceClassification.from_pretrained(str(path))
        self.model.eval()

    def predict(self, text: str) -> dict:
        text = normalize(text)
        if not text:
            raise ValueError("Message text is empty")
        torch = self._torch
        inputs = self.tokenizer(
            text, return_tensors="pt", truncation=True, max_length=MAX_LENGTH
        )
        with torch.no_grad():
            logits = self.model(**inputs).logits
        probs = torch.softmax(logits, dim=-1)[0]
        label_id = int(probs.argmax().item())
        label = LABEL_NAMES[label_id]
        confidence = float(probs[label_id].item())
        signals = extract_signals(text)
        return {
            "label": label,
            "confidence": round(confidence, 4),
            "scam_probability": round(float(probs[1].item()), 4),
            "signals": signals,
            "explanation": verdict_text(label, confidence, signals),
        }

    def predict_batch(self, texts: list[str]) -> list[dict]:
        return [self.predict(t) for t in texts]
