"""Model tests: training works and predictions are accurate."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.model import classifier


def test_model_trained_with_high_accuracy():
    # A well-trained SVC on this dataset scores ~98% on held-out data.
    assert classifier.test_accuracy >= 0.95
    assert classifier.train_size == 1437
    assert classifier.test_size == 360


def test_predict_returns_valid_digit_and_probabilities():
    pixels = classifier.examples[3]
    result = classifier.predict(pixels)
    assert result["digit"] == 3
    assert 0.0 <= result["confidence"] <= 1.0
    probs = result["probabilities"]
    assert set(probs.keys()) == {str(i) for i in range(10)}
    assert abs(sum(probs.values()) - 1.0) < 0.01


def test_every_example_digit_is_predicted_correctly():
    # Each stored example comes from the test set; the model should
    # get at least 9 of the 10 right (they are real handwritten digits).
    correct = sum(
        1 for digit, pixels in classifier.examples.items()
        if classifier.predict(pixels)["digit"] == digit
    )
    assert correct >= 9


def test_blank_image_still_returns_a_digit():
    result = classifier.predict([0.0] * 64)
    assert result["digit"] in range(10)
