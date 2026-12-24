"""Create missing tables for a local SQLite installation."""

from radiography.config import DatabaseSettings
from radiography.db import Base, make_engine


def main() -> None:
    engine = make_engine(DatabaseSettings().database_url)
    try:
        if engine.dialect.name != "sqlite":
            raise SystemExit("Local initialization requires a SQLite database.")
        Base.metadata.create_all(engine)
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
