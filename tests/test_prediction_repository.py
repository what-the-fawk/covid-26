from datetime import UTC

import pytest
from sqlalchemy.orm import Session

from radiography.db import PredictionRepository, PredictionStats, make_engine


def test_history_survives_new_session(database_url: str) -> None:
    engine = make_engine(database_url)
    try:
        with Session(engine) as session:
            prediction_repository = PredictionRepository(session)
            for label, ms in [("A", 40), ("B", 20), ("B", 10), ("A", 30)]:
                prediction_repository.add(
                    model_name="test", label=label, probabilities={label: 1.0}, duration_ms=ms
                )

        with Session(engine) as session:
            prediction_repository = PredictionRepository(session)
            history = prediction_repository.list_recent(limit=1, offset=1, label="A")
            assert len(history) == 1
            assert history[0].duration_ms == 40
            assert history[0].created_at.tzinfo == UTC
            assert history[0].probabilities == {"A": 1.0}

            stats = prediction_repository.statistics()
            assert stats.total == 4
            assert stats.by_label == {"A": 2, "B": 2}
            assert stats.p50_ms == pytest.approx(25)
            assert stats.p95_ms == pytest.approx(38.5)
            assert stats.p99_ms == pytest.approx(39.7)
            assert prediction_repository.clear() == 4
            assert prediction_repository.statistics() == PredictionStats(0, {}, None, None, None)
    finally:
        engine.dispose()
