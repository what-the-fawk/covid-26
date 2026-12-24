from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from io import BytesIO
from pathlib import Path
from secrets import token_hex

import jwt
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from pydantic import SecretStr

from radiography.api import routes
from radiography.config import Settings
from radiography.inference import LABELS, MODEL_NAME
from radiography.main import create_app


@pytest.fixture
def settings(database_url: str) -> Settings:
    return Settings(
        database_url=database_url,
        weights_path=Path(__file__).resolve().parents[1] / "models/total_runs/tune_orig_3.pt",
        admin_username="operator",
        admin_password=SecretStr(token_hex(16)),
        jwt_secret=SecretStr(token_hex(32)),
        token_ttl_minutes=5,
    )


@pytest.fixture
def client(settings: Settings) -> Iterator[TestClient]:
    with TestClient(create_app(settings)) as client:
        yield client


@pytest.fixture
def authorization(client: TestClient, settings: Settings) -> dict[str, str]:
    response = client.post(
        "/token",
        data={
            "username": settings.admin_username,
            "password": settings.admin_password.get_secret_value(),
        },
    )
    assert response.status_code == 200
    token = response.json()
    assert token["token_type"] == "bearer"
    assert token["expires_in"] == 300
    return {"Authorization": f"Bearer {token['access_token']}"}


def test_info_and_health(client: TestClient) -> None:
    response = client.get("/info")
    assert response.status_code == 200
    assert response.json()["model_name"] == MODEL_NAME
    assert response.json()["labels"] == list(LABELS)
    assert client.get("/health").json() == {"status": "ok"}


def test_database_without_tables_is_not_ready(settings: Settings, tmp_path: Path) -> None:
    settings.database_url = f"sqlite:///{tmp_path / 'empty.sqlite'}"
    with TestClient(create_app(settings)) as client:
        assert client.get("/health").status_code == 503


def test_openapi_contract(client: TestClient) -> None:
    assert client.get("/docs").status_code == 200
    paths = client.get("/openapi.json").json()["paths"]
    assert "multipart/form-data" in paths["/forward"]["post"]["requestBody"]["content"]
    assert paths["/history"]["delete"]["security"] == [{"OAuth2PasswordBearer": []}]


def test_invalid_requests_do_not_enter_history(
    client: TestClient, authorization: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    assert client.post("/forward").status_code == 422
    assert (
        client.post("/forward", files={"file": ("x.png", b"bad", "image/png")}).status_code == 400
    )
    too_large = b"x" * (routes.MAX_UPLOAD_BYTES + 65 * 1024)
    assert client.post("/forward", files={"file": ("x.png", too_large)}).status_code == 413
    monkeypatch.setattr(routes, "MAX_UPLOAD_BYTES", 8)
    assert client.post("/forward", files={"file": ("x.png", b"a" * 9)}).status_code == 413
    for query in ("limit=0", "offset=-1", "label=unknown"):
        assert client.get(f"/history?{query}", headers=authorization).status_code == 422
    assert client.get("/stats").json()["total"] == 0


def test_credentials_and_missing_token(client: TestClient) -> None:
    response = client.post("/token", data={"username": "operator", "password": "wrong"})
    assert response.status_code == 401
    assert client.get("/history").status_code == 401
    assert client.get("/history/1").status_code == 401
    assert client.delete("/history").status_code == 401
    assert client.delete("/history", headers={"Authorization": "Bearer bad"}).status_code == 401


def test_expired_and_unauthorized_tokens(client: TestClient, settings: Settings) -> None:
    now = datetime.now(UTC)
    for subject, minutes, expected in [("operator", -1, 401), ("guest", 5, 403)]:
        token = jwt.encode(
            {
                "sub": subject,
                "iat": now - timedelta(minutes=2),
                "exp": now + timedelta(minutes=minutes),
            },
            settings.jwt_secret.get_secret_value(),
            algorithm="HS256",
        )
        response = client.delete("/history", headers={"Authorization": f"Bearer {token}"})
        assert response.status_code == expected


def test_prediction_history_stats_and_clear(
    client: TestClient, authorization: dict[str, str]
) -> None:
    image = BytesIO()
    Image.linear_gradient("L").save(image, format="PNG")
    upload = {"file": ("private-name.png", image.getvalue(), "image/png")}
    response = client.post("/forward", files=upload)
    assert response.status_code == 201
    result = response.json()
    assert "private-name" not in response.text
    assert set(result["probabilities"]) == set(LABELS)
    assert sum(result["probabilities"].values()) == pytest.approx(1.0)
    assert result["label"] == max(result["probabilities"], key=result["probabilities"].get)
    assert result["duration_ms"] > 0

    path = f"/history/{result['id']}"
    assert client.get(path, headers=authorization).json() == result
    assert client.get("/history", headers=authorization).json() == [result]
    assert client.get("/history?offset=1", headers=authorization).json() == []
    stats = client.get("/stats").json()
    assert stats["total"] == 1
    assert stats["by_label"] == {result["label"]: 1}
    for key in ("p50_ms", "p95_ms", "p99_ms"):
        assert stats[key] == pytest.approx(result["duration_ms"])

    assert client.delete("/history").status_code == 401
    assert client.delete("/history", headers=authorization).json() == {"deleted": 1}
    assert client.get(path, headers=authorization).status_code == 404
    assert client.get("/history", headers=authorization).json() == []
    assert client.get("/stats").json() == {
        "total": 0,
        "by_label": {},
        "p50_ms": None,
        "p95_ms": None,
        "p99_ms": None,
    }
