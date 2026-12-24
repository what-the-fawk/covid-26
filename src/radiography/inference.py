"""CPU inference for the full-image ResNet-18 from baselineResNet18.ipynb."""

from enum import StrEnum
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision.models import resnet18  # type: ignore[import-untyped]

MAX_IMAGE_PIXELS = 16_000_000

_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


class Label(StrEnum):
    COVID = "COVID"
    LUNG_OPACITY = "Lung_Opacity"
    NORMAL = "Normal"
    VIRAL_PNEUMONIA = "Viral Pneumonia"


LABELS = tuple(label.value for label in Label)


class InvalidImageError(ValueError):
    """The upload cannot be decoded as a supported radiograph image."""


def _preprocess(image: bytes) -> torch.Tensor:
    try:
        with Image.open(BytesIO(image), formats=("PNG", "JPEG")) as header:
            if header.width * header.height > MAX_IMAGE_PIXELS:
                raise InvalidImageError("Image exceeds 16 megapixels")
            if header.format == "PNG":
                header.verify()
            else:
                header.load()
        gray = cv2.imdecode(np.frombuffer(image, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    except InvalidImageError:
        raise
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError, cv2.error) as exc:
        raise InvalidImageError("Expected a valid PNG or JPEG image") from exc
    if gray is None:
        raise InvalidImageError("Cannot decode image")

    resized = cv2.resize(gray, (224, 224), interpolation=cv2.INTER_AREA)
    pixels = torch.from_numpy(resized).float().div(255)
    return ((pixels - _MEAN) / _STD).unsqueeze(0)


class RadiographClassifier:
    def __init__(self, weights: Path) -> None:
        self.model_name = f"ResNet-18/{weights.stem}"
        self._model: torch.nn.Module = resnet18(weights=None, num_classes=len(LABELS))
        state = torch.load(weights, map_location="cpu", weights_only=True)
        self._model.load_state_dict(state)
        self._model.eval()

    def predict(self, image: bytes) -> tuple[float, ...]:
        """Return softmax probabilities in LABELS order."""
        with torch.inference_mode():
            logits: torch.Tensor = self._model(_preprocess(image))
            return tuple(logits.softmax(dim=1)[0].tolist())
