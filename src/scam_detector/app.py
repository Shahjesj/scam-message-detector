"""FastAPI serving app: POST /predict + a simple web UI at /."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from .model import ScamDetector

app = FastAPI(
    title="Scam Message Detector",
    description="Fine-tuned small pretrained BERT that flags scam/phishing messages.",
    version="1.0.0",
)


@lru_cache(maxsize=1)
def get_detector() -> ScamDetector:
    return ScamDetector()


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000,
                      description="The SMS/message text to check")


class PredictResponse(BaseModel):
    label: str
    confidence: float
    scam_probability: float
    signals: list[str]
    explanation: str


@app.get("/health")
def health() -> dict:
    try:
        get_detector()
        return {"status": "ok", "model_loaded": True}
    except FileNotFoundError:
        return {"status": "degraded", "model_loaded": False,
                "detail": "Train the model first: python scripts/train.py"}


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> dict:
    try:
        detector = get_detector()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    try:
        return detector.predict(request.text)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


_UI = (Path(__file__).parent / "static" / "index.html").read_text(encoding="utf-8")


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return _UI
