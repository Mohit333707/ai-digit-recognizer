"""Request/response schemas for the digit recognizer API."""

from __future__ import annotations

from pydantic import BaseModel, Field

from .model import MAX_VALUE, N_PIXELS


class PredictRequest(BaseModel):
    """One 8x8 greyscale image, flattened row by row.

    Pixel values match the sklearn digits dataset: 0 = black background,
    16 = brightest stroke. The frontend canvas is downscaled to 8x8
    and mapped into this range before sending.
    """

    pixels: list[float] = Field(
        ...,
        min_length=N_PIXELS,
        max_length=N_PIXELS,
        description=f"Exactly {N_PIXELS} pixel values, each 0..{MAX_VALUE}, row-major.",
    )

    def validated_pixels(self) -> list[float]:
        bad = [v for v in self.pixels if v < 0 or v > MAX_VALUE]
        if bad:
            raise ValueError(f"Pixel values must be between 0 and {MAX_VALUE}; got {bad[:3]}")
        return self.pixels


class PredictResponse(BaseModel):
    digit: int
    confidence: float
    probabilities: dict[str, float]


class ModelInfoResponse(BaseModel):
    model: str
    dataset: str
    classes: list[int]
    train_size: int
    test_size: int
    train_accuracy: float
    test_accuracy: float
