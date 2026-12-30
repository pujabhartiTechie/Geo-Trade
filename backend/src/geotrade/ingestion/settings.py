"""Typed configuration local to ingestion components."""

from dataclasses import dataclass, field
from typing import Literal

GDELT_DEFAULT_QUERY = (
    '(sanctions OR military OR airstrike OR "trade war" OR tariffs OR ceasefire OR missile) '
    "sourcelang:english"
)


@dataclass(frozen=True)
class NewsIngestionSettings:
    provider: Literal["gdelt", "rss"] = "gdelt"
    source: str = "gdelt"
    source_weight: float = 0.5
    source_weights: dict[str, float] = field(default_factory=dict)
    language: str = "en"
    timeout: float = 15.0
    retries: int = 3
    backoff_seconds: float = 1.0
    max_backoff_seconds: float = 30.0
    rss_url: str | None = None
    gdelt_base_url: str = "https://api.gdeltproject.org/api/v2/doc/doc"
    gdelt_query: str = GDELT_DEFAULT_QUERY
    page_size: int = 100
    resume_incomplete_windows: bool = True
    lookback_hours: int = 24


@dataclass(frozen=True)
class MarketIngestionSettings:
    timeout: float = 20.0
    retries: int = 3
    backoff_seconds: float = 1.0
    max_backoff_seconds: float = 30.0
    refresh_lookback_days: int = 60
    backfill_context_days: int = 90
    volatility_rule: Literal["population_stddev"] | None = None
    volatility_window: int | None = None

    def __post_init__(self) -> None:
        if (self.volatility_rule is None) != (self.volatility_window is None):
            raise ValueError("volatility_rule and volatility_window must be configured together")
        if self.volatility_window is not None and self.volatility_window < 1:
            raise ValueError("volatility_window must be positive")


INSTRUMENT_SYMBOLS = {
    "crude_oil": "CL=F",
    "gold": "GC=F",
    "vix": "^VIX",
    "sp500": "^GSPC",
    "nifty50": "^NSEI",
    "usd_inr": "INR=X",
    "defence_ita": "ITA",
}
