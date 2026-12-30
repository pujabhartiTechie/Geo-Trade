from datetime import UTC, date, datetime, timedelta

from sqlalchemy.orm import sessionmaker

from geotrade.db.engine import make_engine
from geotrade.db.repositories import SqlAlchemyStore
from geotrade.db.tables import Base
from geotrade.domain import JobStatus, MarketObservation
from geotrade.ingestion.adapters import ProviderRequestError
from geotrade.ingestion.ports import MarketBar, NewsPage
from geotrade.ingestion.settings import MarketIngestionSettings, NewsIngestionSettings
from geotrade.ingestion.stages import MarketIngestionStage, NewsIngestionStage
from geotrade.pipeline import PipelineCoordinator

NOW = datetime(2026, 1, 5, 12, tzinfo=UTC)


class FixedClock:
    def __call__(self) -> datetime:
        return NOW


class DemoNewsAdapter:
    def fetch_since(self, since, until, *, timeout, cursor=None) -> NewsPage:
        return NewsPage(
            (
                {
                    "title": "Demo provider headline",
                    "summary": "Only a test record.",
                    "url": "https://example.test/demo-ingestion",
                    "published_at": NOW - timedelta(hours=1),
                    "language": "en",
                },
            )
        )


class InterruptedNewsAdapter:
    def fetch_since(self, since, until, *, timeout, cursor=None) -> NewsPage:
        if cursor is None:
            return NewsPage((), "page-2")
        raise ProviderRequestError("provider interrupted")


class DemoMarketAdapter:
    def fetch_history(self, symbol, start, end, *, timeout) -> list[MarketBar]:
        assert symbol == "DEMO_SYMBOL"
        return [
            MarketBar(
                trading_date=date(2026, 1, 4),
                open=1,
                high=1,
                low=1,
                close=1,
            )
        ]


class MemoryCache:
    def __init__(self) -> None:
        self.snapshot = None

    def get_snapshot(self):
        return self.snapshot

    def replace_snapshot(self, snapshot) -> None:
        self.snapshot = snapshot


def test_dev2_ingestion_stages_commit_with_job_and_refresh_cache(tmp_path, monkeypatch):
    from geotrade.ingestion.settings import INSTRUMENT_SYMBOLS

    monkeypatch.setitem(INSTRUMENT_SYMBOLS, "demo_asset", "DEMO_SYMBOL")
    engine = make_engine(f"sqlite:///{tmp_path / 'integration.db'}")
    Base.metadata.create_all(engine)
    store = SqlAlchemyStore(sessionmaker(engine, expire_on_commit=False))
    cache = MemoryCache()
    news_stage = NewsIngestionStage(
        store,
        NewsIngestionSettings(provider="demo", source="demo", retries=0),
        DemoNewsAdapter(),
        FixedClock(),
    )
    market_stage = MarketIngestionStage(
        store,
        "demo_asset",
        DemoMarketAdapter(),
        MarketIngestionSettings(refresh_lookback_days=2, backfill_context_days=0, retries=0),
        FixedClock(),
        sleep=lambda _delay: None,
    )

    job = PipelineCoordinator(store, cache, FixedClock()).run((news_stage, market_stage))

    assert job.status is JobStatus.SUCCEEDED
    assert store.find_by_url("https://example.test/demo-ingestion") is not None
    assert store.find_market_observation(
        "demo_asset", datetime(2026, 1, 4, tzinfo=UTC)
    ) == MarketObservation(
        instrument="demo_asset",
        timestamp=datetime(2026, 1, 4, tzinfo=UTC),
        open=1,
        high=1,
        low=1,
        close=1,
    )
    assert store.get_last_success("demo") == NOW
    assert cache.snapshot is not None
    assert cache.snapshot.market_observations[0].instrument == "demo_asset"
    engine.dispose()


def test_partial_ingestion_commits_resumable_cursor_with_terminal_job(tmp_path):
    engine = make_engine(f"sqlite:///{tmp_path / 'cursor.db'}")
    Base.metadata.create_all(engine)
    store = SqlAlchemyStore(sessionmaker(engine, expire_on_commit=False))
    stage = NewsIngestionStage(
        store,
        NewsIngestionSettings(provider="demo", source="demo", retries=0),
        InterruptedNewsAdapter(),
        FixedClock(),
    )

    job = PipelineCoordinator(store, MemoryCache(), FixedClock()).run((stage,))

    checkpoint = store.get_checkpoint("demo")
    assert job.status is JobStatus.PARTIAL
    assert checkpoint is not None
    assert checkpoint.last_success_at is None
    assert checkpoint.window_start == NOW - timedelta(hours=24)
    assert checkpoint.window_end == NOW
    assert checkpoint.cursor == "page-2"
    engine.dispose()
