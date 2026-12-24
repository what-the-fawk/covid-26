"""Classify one upload and retain only the result."""

from time import perf_counter

from .db import Prediction, PredictionRepository
from .inference import LABELS, MODEL_NAME, RadiographClassifier


def classify(
    image: bytes,
    classifier: RadiographClassifier,
    prediction_repository: PredictionRepository,
    started_at: float,
) -> Prediction:
    scores = classifier.predict(image)
    probabilities = dict(zip(LABELS, scores, strict=True))
    label = max(probabilities, key=probabilities.__getitem__)
    return prediction_repository.add(
        model_name=MODEL_NAME,
        label=label,
        probabilities=probabilities,
        duration_ms=(perf_counter() - started_at) * 1000,
    )
