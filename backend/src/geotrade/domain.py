"""Domain records handed from one pipeline component to the next.

Components depend on these types, never on the database tables. Every record is
immutable and validated when it is created. All timestamps are converted to UTC.
"""

from datetime import UTC, date
from enum import StrEnum
from typing import Annotated, Self

from pydantic import AfterValidator, AwareDatetime, BaseModel, ConfigDict, Field, model_validator

# Region code used for the worldwide score. A real value rather than NULL, because
# SQL unique constraints treat NULLs as distinct and would allow duplicate rows.
GLOBAL_REGION = "GLOBAL"

UtcDatetime = Annotated[AwareDatetime, AfterValidator(lambda t: t.astimezone(UTC))]
UnitScore = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
Number = Annotated[float, Field(allow_inf_nan=False)]
Text = Annotated[str, Field(min_length=1)]


class Sentiment(StrEnum):
    POSITIVE = "POSITIVE"
    NEUTRAL = "NEUTRAL"
    NEGATIVE = "NEGATIVE"


class GTIScope(StrEnum):
    REGION = "REGION"
    GLOBAL = "GLOBAL"


class GTIStatus(StrEnum):
    OK = "OK"
    NO_DATA = "NO_DATA"


class Bias(StrEnum):
    BULLISH = "BULLISH"
    BEARISH = "BEARISH"
    NEUTRAL = "NEUTRAL"


class RiskRegime(StrEnum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


class JobStatus(StrEnum):
    SCHEDULED = "SCHEDULED"
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    RETRYING = "RETRYING"
    SUCCEEDED = "SUCCEEDED"
    PARTIAL = "PARTIAL"
    FAILED = "FAILED"


TERMINAL_JOB_STATUSES = frozenset({JobStatus.SUCCEEDED, JobStatus.PARTIAL, JobStatus.FAILED})


class DomainRecord(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)


class Article(DomainRecord):
    """A normalized article: headline, summary and link, never full text."""

    title: Text
    summary: str = ""
    source: Text
    source_weight: UnitScore
    published_at: UtcDatetime
    url: Text | None = None
    provider_article_id: Text | None = None
    language: Text
    content_hash: Text

    @model_validator(mode="after")
    def _has_identity(self) -> Self:
        if self.url is None and self.provider_article_id is None:
            raise ValueError("an article needs a url or a provider_article_id")
        return self


class Event(DomainRecord):
    """A geopolitical event found in an article.

    region is None when the text does not support one; unresolved_reason says why.
    """

    article_id: int
    event_type: Text
    region: Text | None = None
    country_code: Text | None = None
    unresolved_reason: Text | None = None
    entities: tuple[str, ...] = ()
    severity: UnitScore
    confidence: UnitScore

    @model_validator(mode="after")
    def _region_or_reason(self) -> Self:
        if (self.region is None) == (self.unresolved_reason is None):
            raise ValueError("set exactly one of region and unresolved_reason")
        return self


class NLPResult(DomainRecord):
    """Model output for one article. model_versions identifies all models used."""

    article_id: int
    sentiment: Sentiment
    stress_score: UnitScore
    classifier_confidence: UnitScore
    model_versions: Text


class GTIRecord(DomainRecord):
    """Daily tension score, 0-100. NO_DATA has no score, which differs from a score of 0."""

    day: date
    scope: GTIScope
    region: Text
    status: GTIStatus
    score: Annotated[float, Field(ge=0, le=100, allow_inf_nan=False)] | None
    components: dict[str, Number] = {}
    formula_version: Text
    calculated_at: UtcDatetime

    @model_validator(mode="after")
    def _is_consistent(self) -> Self:
        if (self.status is GTIStatus.OK) != (self.score is not None):
            raise ValueError("score is required when status is OK and forbidden when NO_DATA")
        if (self.scope is GTIScope.GLOBAL) != (self.region == GLOBAL_REGION):
            raise ValueError(f"region must be {GLOBAL_REGION} only for global scope")
        return self


class MarketObservation(DomainRecord):
    """One price bar. period_return is a fraction: 0.01 means +1%.

    Prices may be negative: WTI crude futures settled below zero in April 2020.
    """

    instrument: Text
    timestamp: UtcDatetime
    open: Number | None = None
    high: Number | None = None
    low: Number | None = None
    close: Number
    period_return: Number | None = None
    volatility: Annotated[float, Field(ge=0, allow_inf_nan=False)] | None = None

    @model_validator(mode="after")
    def _prices_within_range(self) -> Self:
        prices = [p for p in (self.open, self.close) if p is not None]
        if self.high is not None and self.high < max(prices):
            raise ValueError("high is below open or close")
        if self.low is not None and self.low > min(prices):
            raise ValueError("low is above open or close")
        return self


class Prediction(DomainRecord):
    """A model's risk signal. volatility_risk is the probability of a volatility spike."""

    instrument: Text
    region: Text
    timestamp: UtcDatetime
    horizon: Text
    volatility_risk: UnitScore
    bias: Bias
    risk_regime: RiskRegime
    confidence: UnitScore
    model_version: Text
    feature_version: Text


class JobRun(DomainRecord):
    job_name: Text
    status: JobStatus
    started_at: UtcDatetime | None = None
    finished_at: UtcDatetime | None = None
    records_processed: Annotated[int, Field(ge=0)] = 0
    error_summary: str | None = None

    @model_validator(mode="after")
    def _finish_time_matches_status(self) -> Self:
        if (self.status in TERMINAL_JOB_STATUSES) != (self.finished_at is not None):
            raise ValueError("finished_at is required for, and only for, a finished job")
        if self.started_at and self.finished_at and self.finished_at < self.started_at:
            raise ValueError("finished_at is before started_at")
        return self
