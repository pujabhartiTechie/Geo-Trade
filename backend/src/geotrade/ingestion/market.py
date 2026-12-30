"""Daily refresh and historical market-data ingestion."""

from __future__ import annotations

import math
import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from datetime import time as datetime_time

import httpx

from geotrade.domain import JobStatus, MarketObservation
from geotrade.ingestion.ports import (
    MarketBar,
    MarketDataAdapter,
    MarketDataProviderError,
    MarketRepository,
)
from geotrade.ingestion.settings import INSTRUMENT_SYMBOLS, MarketIngestionSettings


@dataclass(frozen=True)
class MarketIngestionResult:
    accepted: int = 0
    duplicate: int = 0
    rejected: int = 0
    status: JobStatus = JobStatus.SUCCEEDED
    error_summary: str | None = None
    warnings: tuple[str, ...] = ()


class MarketDataService:
    def __init__(
        self,
        adapter: MarketDataAdapter,
        repository: MarketRepository,
        settings: MarketIngestionSettings | None = None,
        *,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.adapter = adapter
        self.repository = repository
        self.settings = settings or MarketIngestionSettings()
        self.now = now
        self.sleep = sleep

    def _ingest(self, instrument: str, start_day: date, end_day: date) -> MarketIngestionResult:
        symbol = INSTRUMENT_SYMBOLS.get(instrument)
        if symbol is None:
            return MarketIngestionResult(
                rejected=1,
                status=JobStatus.FAILED,
                error_summary=f"unsupported instrument: {instrument}",
            )
        utc_today = self.now().astimezone(UTC).date()
        fetch_start = start_day - timedelta(days=self.settings.backfill_context_days)
        for attempt in range(self.settings.retries + 1):
            try:
                bars = self.adapter.fetch_history(
                    symbol,
                    fetch_start,
                    end_day + timedelta(days=1),
                    timeout=self.settings.timeout,
                )
                break
            except (MarketDataProviderError, TimeoutError, httpx.TimeoutException) as exc:
                if attempt >= self.settings.retries:
                    return MarketIngestionResult(
                        status=JobStatus.FAILED,
                        error_summary=str(exc),
                    )
                delay = min(
                    self.settings.backoff_seconds * (2**attempt),
                    self.settings.max_backoff_seconds,
                )
                self.sleep(delay)
        if not bars:
            return MarketIngestionResult(
                status=JobStatus.SUCCEEDED,
                warnings=("Provider returned no market rows.",),
            )
        # Keep one provider bar per trading date.
        unique_bars: dict[date, MarketBar] = {}
        rejected = 0
        for bar in sorted(bars, key=lambda item: item.trading_date):
            if bar.trading_date >= utc_today:
                continue
            if not start_day <= bar.trading_date <= end_day:
                if bar.trading_date < start_day:
                    unique_bars.setdefault(bar.trading_date, bar)
                continue
            if bar.trading_date in unique_bars:
                rejected += 1
                continue
            unique_bars[bar.trading_date] = bar

        # Provider context is used only to calculate changes; context bars are never stored.
        ordered = sorted(unique_bars.values(), key=lambda item: item.trading_date)
        previous_close: float | None = None
        returns: list[float | None] = []
        accepted = duplicate = 0
        for bar in ordered:
            period_return = (
                (bar.close - previous_close) / previous_close
                if previous_close is not None and previous_close > 0
                else None
            )
            returns.append(period_return)
            previous_close = bar.close
            if not start_day <= bar.trading_date <= end_day:
                continue
            timestamp = datetime.combine(bar.trading_date, datetime_time.min, tzinfo=UTC)
            if self.repository.find(instrument, timestamp):
                duplicate += 1
                continue
            volatility = None
            if (
                self.settings.volatility_rule == "population_stddev"
                and self.settings.volatility_window is not None
            ):
                rolling_returns = returns[-self.settings.volatility_window :]
                valid_returns = [item for item in rolling_returns if item is not None]
                if (
                    len(rolling_returns) == self.settings.volatility_window
                    and len(valid_returns) == self.settings.volatility_window
                ):
                    volatility = statistics.pstdev(valid_returns)
            try:
                observation = MarketObservation(
                    instrument=instrument,
                    timestamp=timestamp,
                    open=bar.open,
                    high=bar.high,
                    low=bar.low,
                    close=bar.close,
                    period_return=period_return,
                    volatility=volatility
                    if volatility is None or math.isfinite(volatility)
                    else None,
                )
            except ValueError:
                rejected += 1
                continue
            self.repository.add_observation(observation)
            accepted += 1
        status = JobStatus.PARTIAL if rejected else JobStatus.SUCCEEDED
        return MarketIngestionResult(accepted, duplicate, rejected, status)

    def refresh_daily(self, instrument: str) -> MarketIngestionResult:
        utc_today = self.now().astimezone(UTC).date()
        start = utc_today - timedelta(days=self.settings.refresh_lookback_days)
        return self._ingest(instrument, start, utc_today - timedelta(days=1))

    def backfill(self, instrument: str, start_day: date, end_day: date) -> MarketIngestionResult:
        if end_day < start_day:
            raise ValueError("end_day must not be before start_day")
        return self._ingest(instrument, start_day, end_day)
