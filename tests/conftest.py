from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config


@pytest.fixture
def migrated_db(tmp_path: Path) -> Config:
    config = Config(str(Path(__file__).resolve().parents[1] / "alembic.ini"))
    config.attributes["database_url"] = f"sqlite:///{tmp_path / 'history.sqlite'}"
    command.upgrade(config, "head")
    return config


@pytest.fixture
def database_url(migrated_db: Config) -> str:
    return str(migrated_db.attributes["database_url"])
