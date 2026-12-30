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


class StageStatus(StrEnum):
    SUCCEEDED = "SUCCEEDED"
    PARTIAL = "PARTIAL"
    FAILED = "FAILED"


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


class RawArticle(DomainRecord):
    """Provider-neutral fetched article; raw content is never exposed by dashboard APIs."""

    source: Text
    provider_article_id: Text | None = None
    url: Text | None = None
    title: str | None = None
    content: str | None = None
    published_at: UtcDatetime | None = None
    fetched_at: UtcDatetime

    @model_validator(mode="after")
    def _has_identity(self) -> Self:
        if self.url is None and self.provider_article_id is None:
            raise ValueError("an article needs a url or a provider_article_id")
        return self


class NormalizedArticle(DomainRecord):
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


# Kept as a source-compatible name for the initial backend scaffold.
Article = NormalizedArticle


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


class ClusterAssignment(DomainRecord):
    article_id: int
    cluster_id: Text
    assigned_at: UtcDatetime
    confidence: UnitScore | None = None


class NarrativeCluster(DomainRecord):
    cluster_id: Text
    title: Text
    summary: str | None = None
    event_type: Text | None = None
    region: Text | None = None
    created_at: UtcDatetime
    updated_at: UtcDatetime
    article_count: Annotated[int, Field(ge=0)]

    @model_validator(mode="after")
    def _updated_after_created(self) -> Self:
        if self.updated_at < self.created_at:
            raise ValueError("updated_at is before created_at")
        return self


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


class FeatureVector(DomainRecord):
    instrument: Text
    region: Text
    computed_at: UtcDatetime
    feature_version: Text
    values: dict[str, Number]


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


class RegionAssetMapping(DomainRecord):
    region: Text
    instrument: Text
    asset_class: Text | None = None
    display_name: Text | None = None


class QuarantinedArticleRecord(DomainRecord):
    title: str
    summary: str
    url: str | None
    provider_article_id: str | None
    published_at: str | None
    reason: Text
    quarantined_at: UtcDatetime


class IngestionProgress(DomainRecord):
    provider: Text
    start_day: date
    end_day: date
    completed_day: date | None = None
    active_day: date | None = None
    cursor: Text | None = None

    @model_validator(mode="after")
    def _progress_within_range(self) -> Self:
        if self.end_day < self.start_day:
            raise ValueError("end_day is before start_day")
        if (
            self.completed_day is not None
            and not self.start_day <= self.completed_day <= self.end_day
        ):
            raise ValueError("completed_day is outside the progress range")
        if self.active_day is not None and not self.start_day <= self.active_day <= self.end_day:
            raise ValueError("active_day is outside the progress range")
        if (
            self.completed_day is not None
            and self.active_day is not None
            and self.active_day <= self.completed_day
        ):
            raise ValueError("active_day must be after completed_day")
        if self.cursor is not None and self.active_day is None:
            raise ValueError("cursor requires an active_day")
        return self


class ProviderCheckpoint(DomainRecord):
    provider: Text
    last_success_at: UtcDatetime | None = None
    window_start: UtcDatetime | None = None
    window_end: UtcDatetime | None = None
    cursor: Text | None = None

    @model_validator(mode="after")
    def _checkpoint_window(self) -> Self:
        if (self.window_start is None) != (self.window_end is None):
            raise ValueError("window_start and window_end must be set together")
        if (
            self.window_start is not None
            and self.window_end is not None
            and self.window_end < self.window_start
        ):
            raise ValueError("window_end is before window_start")
        if self.cursor is not None and self.window_start is None:
            raise ValueError("cursor requires an active window")
        return self


class PipelineWriteBatch(DomainRecord):
    raw_articles: tuple[RawArticle, ...] = ()
    articles: tuple[NormalizedArticle, ...] = ()
    events: tuple[Event, ...] = ()
    nlp_results: tuple[NLPResult, ...] = ()
    clusters: tuple[NarrativeCluster, ...] = ()
    cluster_assignments: tuple[ClusterAssignment, ...] = ()
    gti_records: tuple[GTIRecord, ...] = ()
    market_observations: tuple[MarketObservation, ...] = ()
    feature_vectors: tuple[FeatureVector, ...] = ()
    predictions: tuple[Prediction, ...] = ()
    asset_mappings: tuple[RegionAssetMapping, ...] = ()
    quarantined_articles: tuple[QuarantinedArticleRecord, ...] = ()
    ingestion_progress: tuple[IngestionProgress, ...] = ()
    provider_checkpoints: tuple[ProviderCheckpoint, ...] = ()


class SanitizedError(DomainRecord):
    code: Text
    message: Text


class StageResult(DomainRecord):
    stage_name: Text
    status: StageStatus
    started_at: UtcDatetime
    finished_at: UtcDatetime
    records_processed: Annotated[int, Field(ge=0)] = 0
    error_count: Annotated[int, Field(ge=0)] = 0
    errors: tuple[SanitizedError, ...] = ()

    @model_validator(mode="after")
    def _consistent_result(self) -> Self:
        if self.finished_at < self.started_at:
            raise ValueError("finished_at is before started_at")
        if self.error_count < len(self.errors):
            raise ValueError("error_count cannot be less than the number of error details")
        if self.status is StageStatus.SUCCEEDED and self.error_count:
            raise ValueError("a successful stage cannot contain errors")
        if self.status is StageStatus.PARTIAL and not self.error_count:
            raise ValueError("a partial stage must contain at least one error")
        if self.status is StageStatus.FAILED and not self.error_count:
            raise ValueError("a failed stage must contain at least one error")
        return self


class JobRun(DomainRecord):
    job_name: Text
    status: JobStatus
    started_at: UtcDatetime | None = None
    finished_at: UtcDatetime | None = None
    records_processed: Annotated[int, Field(ge=0)] = 0
    error_count: Annotated[int, Field(ge=0)] = 0
    errors: tuple[SanitizedError, ...] = ()
    error_summary: str | None = None

    @model_validator(mode="after")
    def _consistent_run(self) -> Self:
        if (self.status in TERMINAL_JOB_STATUSES) != (self.finished_at is not None):
            raise ValueError("finished_at is required for, and only for, a finished job")
        if self.started_at and self.finished_at and self.finished_at < self.started_at:
            raise ValueError("finished_at is before started_at")
        if self.error_count < len(self.errors):
            raise ValueError("error_count cannot be less than the number of error details")
        if self.status is JobStatus.SUCCEEDED and self.error_count:
            raise ValueError("a successful job cannot contain errors")
        if self.status is JobStatus.PARTIAL and not self.error_count:
            raise ValueError("a partial job must contain at least one error")
        if self.status is JobStatus.FAILED and not self.error_count:
            raise ValueError("a failed job must contain at least one error")
        return self
