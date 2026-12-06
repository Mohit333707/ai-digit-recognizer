"""Digit classifier: trains a real ML model on the classic sklearn
handwritten-digits dataset (1,797 8x8 greyscale images of digits 0-9).

Model: Support Vector Classifier with an RBF kernel — the textbook
choice for this dataset, typically ~98% test accuracy.
Training happens at import time (takes ~1 second, no download needed:
the dataset ships inside scikit-learn).
"""

from __future__ import annotations

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.datasets import load_digits
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

N_PIXELS = 64          # 8 x 8 image, flattened
GRID = 8               # image is 8 rows x 8 columns
MAX_VALUE = 16.0       # pixel values in the dataset range 0..16
CLASSES = list(range(10))


class DigitClassifier:
    """Wraps training + prediction for handwritten digits."""

    def __init__(self) -> None:
        digits = load_digits()
        x_train, x_test, y_train, y_test = train_test_split(
            digits.data, digits.target, test_size=0.2, random_state=42, stratify=digits.target
        )
        # SVC gives the decision boundary; calibration (sigmoid, 3-fold CV)
        # turns its scores into honest probabilities for the confidence display.
        self.model = CalibratedClassifierCV(SVC(C=10, gamma=0.001), method="sigmoid", cv=3)
        self.model.fit(x_train, y_train)

        self.train_size = int(len(x_train))
        self.test_size = int(len(x_test))
        self.test_accuracy = float(accuracy_score(y_test, self.model.predict(x_test)))
        self.train_accuracy = float(accuracy_score(y_train, self.model.predict(x_train)))
        # One real example per digit, taken from the test set, for demos/tests.
        self.examples: dict[int, list[float]] = {}
        for pixels, label in zip(x_test, y_test):
            label = int(label)
            if label not in self.examples:
                self.examples[label] = [float(v) for v in pixels]

    def predict(self, pixels: list[float]) -> dict:
        """Predict the digit for one 8x8 image (64 values, each 0..16).

        Returns the predicted digit, its confidence, and the full
        probability distribution over digits 0-9.
        """
        arr = np.asarray(pixels, dtype=float).reshape(1, -1)
        probs = self.model.predict_proba(arr)[0]
        digit = int(np.argmax(probs))
        return {
            "digit": digit,
            "confidence": round(float(probs[digit]), 4),
            "probabilities": {str(i): round(float(p), 4) for i, p in enumerate(probs)},
        }

    def info(self) -> dict:
        return {
            "model": "Support Vector Classifier (RBF kernel, C=10, gamma=0.001) with sigmoid calibration",
            "dataset": "sklearn handwritten digits — 1,797 8x8 greyscale images",
            "classes": CLASSES,
            "train_size": self.train_size,
            "test_size": self.test_size,
            "train_accuracy": round(self.train_accuracy, 4),
            "test_accuracy": round(self.test_accuracy, 4),
        }


# Trained once when the app starts; reused for every request.
classifier = DigitClassifier()
