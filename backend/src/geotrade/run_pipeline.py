"""Explicit local ingestion and analysis command for the dashboard database."""

from __future__ import annotations

import os
from typing import Literal, cast

from sqlalchemy.orm import sessionmaker

from geotrade.cache import DisabledDashboardCache
from geotrade.config import Settings
from geotrade.db.engine import make_engine
from geotrade.db.repositories import SqlAlchemyStore
from geotrade.db.tables import Base
from geotrade.domain import JobStatus
from geotrade.ingestion.adapters import YFinanceAdapter
from geotrade.ingestion.analysis import ArticleAnalysisStage
from geotrade.ingestion.settings import (
    INSTRUMENT_SYMBOLS,
    MarketIngestionSettings,
    NewsIngestionSettings,
)
from geotrade.ingestion.stages import MarketIngestionStage, NewsIngestionStage
from geotrade.pipeline import PipelineCoordinator


def main() -> int:
    settings = Settings()
    engine = make_engine(settings.database_url)
    try:
        Base.metadata.create_all(engine)
        store = SqlAlchemyStore(sessionmaker(engine, expire_on_commit=False))
        provider_value = os.getenv("GEOTRADE_NEWS_PROVIDER", "gdelt")
        if provider_value not in ("gdelt", "rss"):
            raise ValueError("GEOTRADE_NEWS_PROVIDER must be 'gdelt' or 'rss'")
        news_settings = NewsIngestionSettings(
            provider=cast(Literal["gdelt", "rss"], provider_value),
            source=os.getenv("GEOTRADE_NEWS_SOURCE", provider_value),
            source_weight=float(os.getenv("GEOTRADE_NEWS_SOURCE_WEIGHT", "0.5")),
            rss_url=os.getenv("GEOTRADE_NEWS_RSS_URL"),
            page_size=100,
            resume_incomplete_windows=False,
            lookback_hours=6,
        )

        ingest_job = PipelineCoordinator(store, DisabledDashboardCache()).run(
            (NewsIngestionStage(store, news_settings),), job_name="geotrade-news-refresh"
        )
        analysis_job = PipelineCoordinator(store, DisabledDashboardCache()).run(
            (ArticleAnalysisStage(store),), job_name="geotrade-article-analysis"
        )
        print(
            "News refresh: "
            f"{ingest_job.status} ({ingest_job.records_processed} records, "
            f"{ingest_job.error_count} errors)"
        )
        print(
            "Article analysis: "
            f"{analysis_job.status} ({analysis_job.records_processed} records, "
            f"{analysis_job.error_count} errors)"
        )
        print(
            "GTI calculation: NOT RUN (approved formula settings and complete source coverage "
            "are not configured)."
        )
        print("Prediction inference: NOT RUN (no trained model artifact is configured).")

        configured_instruments = os.getenv("GEOTRADE_MARKET_INSTRUMENTS")
        instruments = (
            tuple(item.strip() for item in configured_instruments.split(",") if item.strip())
            if configured_instruments
            else tuple(INSTRUMENT_SYMBOLS)
        )
        unknown = sorted(set(instruments) - set(INSTRUMENT_SYMBOLS))
        if unknown:
            raise ValueError(f"unsupported market instruments: {', '.join(unknown)}")

        market_results = []
        market_adapter = YFinanceAdapter()
        market_settings = MarketIngestionSettings()
        for instrument in instruments:
            job = PipelineCoordinator(store, DisabledDashboardCache()).run(
                (
                    MarketIngestionStage(
                        store,
                        instrument,
                        market_adapter,
                        market_settings,
                    ),
                ),
                job_name=f"geotrade-market-refresh:{instrument}",
            )
            market_results.append(job)
            print(
                f"Market refresh ({instrument}): "
                f"{job.status} ({job.records_processed} records, {job.error_count} errors)"
            )

        return int(
            any(
                job.status is JobStatus.FAILED
                for job in (ingest_job, analysis_job, *market_results)
            )
        )
    finally:
        engine.dispose()


if __name__ == "__main__":
    raise SystemExit(main())
