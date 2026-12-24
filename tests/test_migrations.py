from alembic import command
from alembic.config import Config
from sqlalchemy import inspect

from radiography.db import make_engine


def test_revision_roundtrip(migrated_db: Config) -> None:
    command.check(migrated_db)
    command.downgrade(migrated_db, "base")
    engine = make_engine(migrated_db.attributes["database_url"])
    try:
        assert not inspect(engine).has_table("predictions")
        command.upgrade(migrated_db, "head")
        assert inspect(engine).has_table("predictions")
    finally:
        engine.dispose()
