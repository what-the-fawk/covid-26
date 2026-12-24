from alembic import context

from radiography.config import DatabaseSettings
from radiography.db import Base, make_engine

url: str = context.config.attributes.get("database_url") or DatabaseSettings().database_url


def run_migrations() -> None:
    with context.begin_transaction():
        context.run_migrations()


if context.is_offline_mode():
    context.configure(url=url, target_metadata=Base.metadata, literal_binds=True)
    run_migrations()
else:
    engine = make_engine(url)
    try:
        with engine.connect() as connection:
            context.configure(connection=connection, target_metadata=Base.metadata)
            run_migrations()
    finally:
        engine.dispose()
