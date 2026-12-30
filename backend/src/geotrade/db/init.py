"""Create any missing tables: python -m geotrade.db.init"""

from geotrade.config import Settings
from geotrade.db.engine import make_engine
from geotrade.db.tables import Base


def main() -> None:
    engine = make_engine(Settings().database_url)
    Base.metadata.create_all(engine)
    print(f"Database ready at {engine.url.render_as_string(hide_password=True)}")
    print("Tables: " + ", ".join(sorted(Base.metadata.tables)))


if __name__ == "__main__":
    main()
