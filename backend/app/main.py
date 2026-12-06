"""AI Handwritten Digit Recognizer — FastAPI backend.

Draw a digit (0-9) on the canvas in the frontend, the browser downscales
it to 8x8, and a trained Support Vector Classifier predicts the digit.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .model import classifier
from .schemas import ModelInfoResponse, PredictRequest, PredictResponse

FRONTEND_DIR = Path(__file__).resolve().parents[2] / "frontend"

app = FastAPI(
    title="AI Handwritten Digit Recognizer",
    description="Draw a digit 0-9 and a trained ML model predicts it, with confidence.",
    version="1.0.0",
)


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": True}


@app.get("/api/model-info", response_model=ModelInfoResponse)
def model_info() -> dict:
    return classifier.info()


@app.post("/api/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> dict:
    try:
        pixels = req.validated_pixels()
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return classifier.predict(pixels)


@app.get("/api/example/{digit}")
def example(digit: int) -> dict:
    """Return a real example image of `digit` from the test set."""
    if digit not in classifier.examples:
        raise HTTPException(status_code=404, detail=f"No example for digit {digit}")
    return {"digit": digit, "pixels": classifier.examples[digit]}


# Frontend (plain HTML/CSS/JS, no build step).
app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(FRONTEND_DIR / "index.html")
