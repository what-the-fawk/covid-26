from sqlalchemy import Engine, create_engine, make_url
from sqlalchemy.pool import StaticPool


def make_engine(url: str) -> Engine:
    target = make_url(url)
    if target.get_backend_name() == "sqlite" and target.database in (None, "", ":memory:"):
        return create_engine(
            target, poolclass=StaticPool, connect_args={"check_same_thread": False}
        )
    return create_engine(target, pool_pre_ping=True)
