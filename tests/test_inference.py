from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image

from radiography import inference

WEIGHTS = Path(__file__).resolve().parents[1] / "models/total_runs/tune_orig_3.pt"


@pytest.fixture(scope="module")
def classifier() -> inference.RadiographClassifier:
    return inference.RadiographClassifier(WEIGHTS)


def _gradient(fmt: str) -> bytes:
    buffer = BytesIO()
    Image.linear_gradient("L").resize((299, 299)).save(buffer, format=fmt)
    return buffer.getvalue()


def test_notebook_predictions(classifier: inference.RadiographClassifier) -> None:
    # Reference output of the notebook's full-image CPU pipeline on this gradient.
    expected = (0.99676549, 0.00261468, 0.00056698, 0.00005278)
    assert inference.LABELS == ("COVID", "Lung_Opacity", "Normal", "Viral Pneumonia")
    assert classifier.predict(_gradient("PNG")) == pytest.approx(expected, abs=1e-5)


def test_jpeg_probabilities(classifier: inference.RadiographClassifier) -> None:
    scores = classifier.predict(_gradient("JPEG"))
    assert len(scores) == len(inference.LABELS)
    assert all(0 <= score <= 1 for score in scores)
    assert sum(scores) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "image",
    [b"", b"invalid", _gradient("GIF"), _gradient("PNG")[:-20], _gradient("JPEG")[:-20]],
    ids=["empty", "garbage", "gif", "truncated-png", "truncated-jpeg"],
)
def test_bad_input(classifier: inference.RadiographClassifier, image: bytes) -> None:
    with pytest.raises(inference.InvalidImageError):
        classifier.predict(image)


def test_pixel_limit(
    classifier: inference.RadiographClassifier, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(inference, "MAX_IMAGE_PIXELS", 299 * 299 - 1)
    with pytest.raises(inference.InvalidImageError, match="megapixels"):
        classifier.predict(_gradient("PNG"))
