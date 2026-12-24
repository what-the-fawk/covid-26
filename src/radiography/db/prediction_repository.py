from dataclasses import dataclass

from sqlalchemy import ColumnElement, CursorResult, delete, func, select, true
from sqlalchemy.orm import Session
from sqlalchemy.sql import Subquery

from .models import Prediction


@dataclass(frozen=True)
class PredictionStats:
    total: int
    by_label: dict[str, int]
    p50_ms: float | None
    p95_ms: float | None
    p99_ms: float | None


def _latency_quantiles() -> Subquery:
    """Compute linearly interpolated quantiles in one sort on PostgreSQL and SQLite."""
    ranked = select(
        Prediction.duration_ms,
        (func.row_number().over(order_by=Prediction.duration_ms) - 1).label("idx"),
        (func.count().over() - 1).label("last_idx"),
    ).subquery()

    def quantile(p: float) -> ColumnElement[float]:
        # Only the two neighbours of p * (n - 1) contribute, with weights summing to one.
        distance = func.abs(ranked.c.idx - p * ranked.c.last_idx)
        return func.sum(ranked.c.duration_ms * (1 - distance)).filter(distance < 1)

    return select(
        quantile(0.50).label("p50_ms"),
        quantile(0.95).label("p95_ms"),
        quantile(0.99).label("p99_ms"),
    ).subquery()


class PredictionRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def check_ready(self) -> None:
        # Check that all mapped columns exist without fetching prediction data.
        self.session.execute(select(Prediction).limit(0))

    def add(
        self,
        *,
        model_name: str,
        label: str,
        probabilities: dict[str, float],
        duration_ms: float,
    ) -> Prediction:
        prediction = Prediction(
            model_name=model_name, label=label, probabilities=probabilities, duration_ms=duration_ms
        )
        self.session.add(prediction)
        self.session.commit()
        return prediction

    def get(self, prediction_id: int) -> Prediction | None:
        return self.session.get(Prediction, prediction_id)

    def list_recent(self, *, limit: int, offset: int, label: str | None) -> list[Prediction]:
        query = select(Prediction).order_by(Prediction.id.desc()).limit(limit).offset(offset)
        if label is not None:
            query = query.where(Prediction.label == label)
        return list(self.session.scalars(query))

    def clear(self) -> int:
        result = self.session.execute(delete(Prediction))
        assert isinstance(result, CursorResult)
        self.session.commit()
        return result.rowcount

    def statistics(self) -> PredictionStats:
        counts = (
            select(Prediction.label, func.count().label("calls"))
            .group_by(Prediction.label)
            .subquery()
        )
        # Read both aggregates from one snapshot, including during concurrent deletion.
        latencies = _latency_quantiles()
        query = select(counts, latencies).join_from(counts, latencies, true())
        rows = self.session.execute(query).all()
        if not rows:
            return PredictionStats(0, {}, None, None, None)

        by_label = {row.label: row.calls for row in rows}
        stats = rows[0]
        return PredictionStats(
            sum(by_label.values()), by_label, stats.p50_ms, stats.p95_ms, stats.p99_ms
        )
