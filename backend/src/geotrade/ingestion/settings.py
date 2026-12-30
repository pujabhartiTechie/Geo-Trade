"""Typed configuration local to ingestion components."""

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class NewsIngestionSettings:
    provider: Literal["gdelt", "rss"] = "gdelt"
    source: str = "gdelt"
    source_weight: float = 0.5
    language: str = "en"
    timeout: float = 15.0
    retries: int = 3
    backoff_seconds: float = 1.0
    max_backoff_seconds: float = 30.0
    rss_url: str | None = None
    gdelt_base_url: str = "https://api.gdeltproject.org/api/v2/doc/doc"
    page_size: int = 250


@dataclass(frozen=True)
class MarketIngestionSettings:
    timeout: float = 20.0
    refresh_lookback_days: int = 60
    backfill_context_days: int = 90
    trading_timezone: str = "Asia/Kolkata"


INSTRUMENT_SYMBOLS = {
    "crude_oil": "CL=F",
    "gold": "GC=F",
    "vix": "^VIX",
    "sp500": "^GSPC",
    "nifty50": "^NSEI",
    "usd_inr": "INR=X",
    "defence_ita": "ITA",
}
