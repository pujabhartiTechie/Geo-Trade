"""Storage and provider contracts used by ingestion."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime
from typing import Protocol

from geotrade.domain import (
    Article,
    IngestionProgress,
    MarketObservation,
    ProviderCheckpoint,
)
from geotrade.preprocessing.normalizer import QuarantinedArticle


@dataclass(frozen=True)
class NewsPage:
    records: tuple[Mapping[str, object], ...]
    next_cursor: str | None = None
    warning: str | None = None
    complete: bool = True


class NewsSourceAdapter(Protocol):
    def fetch_since(
        self,
        since: datetime,
        until: datetime,
        *,
        timeout: float,
        cursor: str | None = None,
    ) -> NewsPage: ...

    def health_check(self, *, timeout: float) -> bool: ...


class NewsRepository(Protocol):
    def find_by_url(self, url: str) -> Article | None: ...

    def find_by_source_provider_id(
        self, source: str, provider_article_id: str
    ) -> Article | None: ...

    def find_by_content_hash(
        self, content_hash: str, since: datetime, until: datetime
    ) -> list[Article]: ...

    def add_article(self, article: Article) -> None: ...

    def quarantine(self, record: QuarantinedArticle) -> None: ...

    def get_progress(
        self, provider: str, start_day: date, end_day: date
    ) -> IngestionProgress | None: ...

    def save_progress(self, progress: IngestionProgress) -> None: ...

    def get_last_success(self, provider: str) -> datetime | None: ...

    def save_last_success(self, provider: str, until: datetime) -> None: ...

    def get_checkpoint(self, provider: str) -> ProviderCheckpoint | None: ...

    def save_checkpoint(self, checkpoint: ProviderCheckpoint) -> None: ...


@dataclass(frozen=True)
class MarketBar:
    trading_date: date
    open: float | None
    high: float | None
    low: float | None
    close: float


class MarketDataAdapter(Protocol):
    def fetch_history(
        self, symbol: str, start: date, end: date, *, timeout: float
    ) -> list[MarketBar]: ...


class MarketDataProviderError(RuntimeError):
    """A retryable error returned by a market-data provider."""


class MarketRepository(Protocol):
    def find(self, instrument: str, timestamp: datetime) -> MarketObservation | None: ...

    def add_observation(self, observation: MarketObservation) -> None: ...
