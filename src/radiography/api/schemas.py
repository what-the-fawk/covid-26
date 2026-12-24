from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from ..inference import Label


class Info(BaseModel):
    model_name: str
    description: str
    labels: list[Label]


class Health(BaseModel):
    status: Literal["ok"] = "ok"


class Token(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in: int = Field(description="Token lifetime in seconds")


class Prediction(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    created_at: datetime
    model_name: str
    label: Label
    probabilities: dict[Label, float]
    duration_ms: float = Field(
        description="Time in milliseconds from request arrival until the prediction is ready"
    )


class PredictionStats(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    total: int = Field(description="Number of successful predictions")
    by_label: dict[Label, int]
    p50_ms: float | None
    p95_ms: float | None
    p99_ms: float | None


class Deletion(BaseModel):
    deleted: int = Field(description="Number of deleted predictions")


class Error(BaseModel):
    detail: str
