"""API tests: endpoints, validation, and end-to-end prediction."""

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.main import app
from app.model import classifier

client = TestClient(app)


def test_health():
    res = client.get("/api/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"


def test_model_info_reports_real_accuracy():
    res = client.get("/api/model-info")
    assert res.status_code == 200
    info = res.json()
    assert info["test_accuracy"] >= 0.95
    assert info["classes"] == list(range(10))


def test_predict_sample_digit_3():
    res = client.post("/api/predict", json={"pixels": classifier.examples[3]})
    assert res.status_code == 200
    data = res.json()
    assert data["digit"] == 3
    assert data["confidence"] > 0.5


def test_predict_rejects_wrong_length():
    res = client.post("/api/predict", json={"pixels": [0.0] * 10})
    assert res.status_code == 422


def test_predict_rejects_out_of_range_pixel():
    pixels = [0.0] * 64
    pixels[0] = 99.0
    res = client.post("/api/predict", json={"pixels": pixels})
    assert res.status_code == 422


def test_example_endpoint_returns_real_pixels():
    res = client.get("/api/example/7")
    assert res.status_code == 200
    data = res.json()
    assert data["digit"] == 7
    assert len(data["pixels"]) == 64
    # The example must predict as its own digit.
    pred = client.post("/api/predict", json={"pixels": data["pixels"]})
    assert pred.json()["digit"] == 7


def test_example_endpoint_404_for_bad_digit():
    assert client.get("/api/example/10").status_code == 404


def test_homepage_serves_frontend():
    res = client.get("/")
    assert res.status_code == 200
    assert "Digit Recognizer" in res.text
