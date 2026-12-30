"""Database connection."""

from sqlalchemy import Engine, create_engine, event


def make_engine(database_url: str) -> Engine:
    engine = create_engine(database_url)
    if engine.dialect.name == "sqlite":
        event.listen(engine, "connect", _enable_foreign_keys)
    return engine


def _enable_foreign_keys(connection, _record) -> None:
    # SQLite ignores foreign keys unless asked, separately for each connection.
    connection.execute("PRAGMA foreign_keys=ON")
