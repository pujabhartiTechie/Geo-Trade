"""Database tables for the seven core records (design document, section 16).

The remaining tables are added in the step that first uses them. Constraints here
are the last line of defence; domain.py gives the readable validation errors.
"""

from datetime import UTC, date, datetime
from enum import StrEnum

from sqlalchemy import (
    JSON,
    CheckConstraint,
    DateTime,
    Enum,
    ForeignKey,
    Index,
    MetaData,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from sqlalchemy.types import TypeDecorator

from geotrade.domain import (
    Bias,
    GTIScope,
    GTIStatus,
    JobStatus,
    RiskRegime,
    Sentiment,
    StageStatus,
)


class UtcDateTime(TypeDecorator):
    """Stores UTC and always returns aware datetimes. SQLite drops time zones by itself."""

    impl = DateTime(timezone=True)
    cache_ok = True

    def process_bind_param(self, value: datetime | None, dialect) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None:
            raise ValueError("timestamps must include a time zone")
        return value.astimezone(UTC)

    def process_result_value(self, value: datetime | None, dialect) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None:
            return value.replace(tzinfo=UTC)
        return value.astimezone(UTC)


def _enum(enum_class: type[StrEnum], name: str) -> Enum:
    """Text column with a check constraint, so SQLite and PostgreSQL behave alike."""
    return Enum(enum_class, name=name, native_enum=False, create_constraint=True, length=20)


def _unit_range(column: str) -> CheckConstraint:
    return CheckConstraint(f"{column} >= 0 AND {column} <= 1", name=f"{column}_range")


class Base(DeclarativeBase):
    metadata = MetaData(
        naming_convention={
            "ix": "ix_%(table_name)s_%(column_0_N_name)s",
            "uq": "uq_%(table_name)s_%(column_0_N_name)s",
            "ck": "ck_%(table_name)s_%(constraint_name)s",
            "fk": "fk_%(table_name)s_%(column_0_name)s",
            "pk": "pk_%(table_name)s",
        }
    )


class RawArticleRow(Base):
    __tablename__ = "raw_articles"

    raw_article_id: Mapped[int] = mapped_column(primary_key=True)
    source: Mapped[str]
    provider_article_id: Mapped[str | None]
    url: Mapped[str | None]
    title: Mapped[str | None]
    content: Mapped[str | None]
    published_at: Mapped[datetime | None] = mapped_column(UtcDateTime)
    fetched_at: Mapped[datetime] = mapped_column(UtcDateTime, index=True)

    __table_args__ = (
        UniqueConstraint("source", "provider_article_id"),
        CheckConstraint("url IS NOT NULL OR provider_article_id IS NOT NULL", name="identity"),
    )


class ArticleRow(Base):
    __tablename__ = "articles"

    article_id: Mapped[int] = mapped_column(primary_key=True)
    title: Mapped[str]
    summary: Mapped[str]
    source: Mapped[str]
    source_weight: Mapped[float]
    published_at: Mapped[datetime] = mapped_column(UtcDateTime, index=True)
    url: Mapped[str | None] = mapped_column(unique=True)
    provider_article_id: Mapped[str | None]
    language: Mapped[str]
    # Secondary duplicate signal, so indexed but deliberately not unique.
    content_hash: Mapped[str] = mapped_column(index=True)

    __table_args__ = (
        UniqueConstraint("source", "provider_article_id"),
        CheckConstraint("url IS NOT NULL OR provider_article_id IS NOT NULL", name="identity"),
        _unit_range("source_weight"),
    )


class EventRow(Base):
    __tablename__ = "events"

    event_id: Mapped[int] = mapped_column(primary_key=True)
    article_id: Mapped[int] = mapped_column(ForeignKey("articles.article_id"), index=True)
    event_type: Mapped[str] = mapped_column(index=True)
    region: Mapped[str | None] = mapped_column(index=True)
    country_code: Mapped[str | None]
    unresolved_reason: Mapped[str | None]
    entities: Mapped[list[str]] = mapped_column(JSON)
    severity: Mapped[float]
    confidence: Mapped[float]

    __table_args__ = (_unit_range("severity"), _unit_range("confidence"))


class NLPResultRow(Base):
    __tablename__ = "nlp_results"

    result_id: Mapped[int] = mapped_column(primary_key=True)
    article_id: Mapped[int] = mapped_column(ForeignKey("articles.article_id"))
    sentiment: Mapped[Sentiment] = mapped_column(_enum(Sentiment, "sentiment"))
    stress_score: Mapped[float]
    classifier_confidence: Mapped[float]
    model_versions: Mapped[str]

    __table_args__ = (
        UniqueConstraint("article_id", "model_versions"),
        _unit_range("stress_score"),
        _unit_range("classifier_confidence"),
    )


class NarrativeClusterRow(Base):
    __tablename__ = "narrative_clusters"

    cluster_id: Mapped[str] = mapped_column(primary_key=True)
    title: Mapped[str]
    summary: Mapped[str | None]
    event_type: Mapped[str | None]
    region: Mapped[str | None] = mapped_column(index=True)
    created_at: Mapped[datetime] = mapped_column(UtcDateTime)
    updated_at: Mapped[datetime] = mapped_column(UtcDateTime)
    article_count: Mapped[int]

    __table_args__ = (
        CheckConstraint("article_count >= 0", name="article_count_range"),
        CheckConstraint("updated_at >= created_at", name="timestamp_order"),
    )


class ClusterAssignmentRow(Base):
    __tablename__ = "cluster_assignments"

    assignment_id: Mapped[int] = mapped_column(primary_key=True)
    article_id: Mapped[int] = mapped_column(ForeignKey("articles.article_id"), index=True)
    cluster_id: Mapped[str] = mapped_column(ForeignKey("narrative_clusters.cluster_id"), index=True)
    assigned_at: Mapped[datetime] = mapped_column(UtcDateTime)
    confidence: Mapped[float | None]

    __table_args__ = (
        UniqueConstraint("article_id", "cluster_id"),
        CheckConstraint(
            "confidence IS NULL OR (confidence >= 0 AND confidence <= 1)",
            name="confidence_range",
        ),
    )


class GTIRecordRow(Base):
    __tablename__ = "gti_records"

    gti_id: Mapped[int] = mapped_column(primary_key=True)
    day: Mapped[date]
    scope: Mapped[GTIScope] = mapped_column(_enum(GTIScope, "scope"))
    region: Mapped[str]
    status: Mapped[GTIStatus] = mapped_column(_enum(GTIStatus, "status"))
    score: Mapped[float | None]
    components: Mapped[dict[str, float]] = mapped_column(JSON)
    formula_version: Mapped[str]
    calculated_at: Mapped[datetime] = mapped_column(UtcDateTime)

    __table_args__ = (
        UniqueConstraint("region", "day", "formula_version"),
        CheckConstraint("score >= 0 AND score <= 100", name="score_range"),
        CheckConstraint("(status = 'OK') = (score IS NOT NULL)", name="score_matches_status"),
    )


class MarketObservationRow(Base):
    __tablename__ = "market_observations"

    observation_id: Mapped[int] = mapped_column(primary_key=True)
    instrument: Mapped[str]
    timestamp: Mapped[datetime] = mapped_column(UtcDateTime)
    open: Mapped[float | None]
    high: Mapped[float | None]
    low: Mapped[float | None]
    close: Mapped[float]
    period_return: Mapped[float | None]
    volatility: Mapped[float | None]

    __table_args__ = (UniqueConstraint("instrument", "timestamp"),)


class FeatureVectorRow(Base):
    __tablename__ = "feature_vectors"

    feature_vector_id: Mapped[int] = mapped_column(primary_key=True)
    instrument: Mapped[str]
    region: Mapped[str]
    computed_at: Mapped[datetime] = mapped_column(UtcDateTime)
    feature_version: Mapped[str]
    values: Mapped[dict[str, float]] = mapped_column(JSON)

    __table_args__ = (UniqueConstraint("instrument", "region", "computed_at", "feature_version"),)


class PredictionRow(Base):
    __tablename__ = "predictions"

    prediction_id: Mapped[int] = mapped_column(primary_key=True)
    instrument: Mapped[str]
    region: Mapped[str]
    timestamp: Mapped[datetime] = mapped_column(UtcDateTime)
    horizon: Mapped[str]
    volatility_risk: Mapped[float]
    bias: Mapped[Bias] = mapped_column(_enum(Bias, "bias"))
    risk_regime: Mapped[RiskRegime] = mapped_column(_enum(RiskRegime, "risk_regime"))
    confidence: Mapped[float]
    model_version: Mapped[str]
    feature_version: Mapped[str]

    __table_args__ = (
        UniqueConstraint(
            "instrument", "timestamp", "region", "horizon", "model_version", "feature_version"
        ),
        _unit_range("volatility_risk"),
        _unit_range("confidence"),
    )


class JobRunRow(Base):
    __tablename__ = "job_runs"

    job_id: Mapped[int] = mapped_column(primary_key=True)
    job_name: Mapped[str]
    status: Mapped[JobStatus] = mapped_column(_enum(JobStatus, "status"))
    started_at: Mapped[datetime | None] = mapped_column(UtcDateTime)
    finished_at: Mapped[datetime | None] = mapped_column(UtcDateTime)
    records_processed: Mapped[int]
    error_count: Mapped[int]
    errors: Mapped[list[dict[str, str]]] = mapped_column(JSON)
    error_summary: Mapped[str | None]

    __table_args__ = (
        Index(None, "job_name", "started_at"),
        CheckConstraint("records_processed >= 0", name="records_processed_range"),
        CheckConstraint("error_count >= 0", name="error_count_range"),
    )


class StageResultRow(Base):
    __tablename__ = "stage_results"

    stage_result_id: Mapped[int] = mapped_column(primary_key=True)
    job_id: Mapped[int] = mapped_column(ForeignKey("job_runs.job_id"), index=True)
    stage_name: Mapped[str]
    status: Mapped[StageStatus] = mapped_column(_enum(StageStatus, "stage_status"))
    started_at: Mapped[datetime] = mapped_column(UtcDateTime)
    finished_at: Mapped[datetime] = mapped_column(UtcDateTime)
    records_processed: Mapped[int]
    error_count: Mapped[int]
    errors: Mapped[list[dict[str, str]]] = mapped_column(JSON)

    __table_args__ = (
        CheckConstraint("records_processed >= 0", name="records_processed_range"),
        CheckConstraint("error_count >= 0", name="error_count_range"),
        CheckConstraint("finished_at >= started_at", name="timestamp_order"),
    )


class AssetMappingRow(Base):
    __tablename__ = "region_asset_mappings"

    mapping_id: Mapped[int] = mapped_column(primary_key=True)
    region: Mapped[str] = mapped_column(index=True)
    instrument: Mapped[str]
    asset_class: Mapped[str | None]
    display_name: Mapped[str | None]

    __table_args__ = (UniqueConstraint("region", "instrument"),)


class QuarantinedArticleRow(Base):
    __tablename__ = "quarantined_articles"

    quarantine_id: Mapped[int] = mapped_column(primary_key=True)
    title: Mapped[str]
    summary: Mapped[str]
    url: Mapped[str | None]
    provider_article_id: Mapped[str | None]
    published_at: Mapped[str | None]
    reason: Mapped[str]
    quarantined_at: Mapped[datetime] = mapped_column(UtcDateTime)


class IngestionProgressRow(Base):
    __tablename__ = "ingestion_progress"

    progress_id: Mapped[int] = mapped_column(primary_key=True)
    provider: Mapped[str]
    start_day: Mapped[date]
    end_day: Mapped[date]
    completed_day: Mapped[date | None]
    active_day: Mapped[date | None]
    cursor: Mapped[str | None]

    __table_args__ = (
        UniqueConstraint("provider", "start_day", "end_day"),
        CheckConstraint("end_day >= start_day", name="range_order"),
        CheckConstraint(
            "completed_day IS NULL OR (completed_day >= start_day AND completed_day <= end_day)",
            name="completed_day_range",
        ),
        CheckConstraint(
            "active_day IS NULL OR (active_day >= start_day AND active_day <= end_day)",
            name="active_day_range",
        ),
        CheckConstraint(
            "cursor IS NULL OR active_day IS NOT NULL",
            name="cursor_requires_active_day",
        ),
        CheckConstraint(
            "active_day IS NULL OR completed_day IS NULL OR active_day > completed_day",
            name="active_day_after_completed_day",
        ),
    )


class ProviderCheckpointRow(Base):
    __tablename__ = "provider_checkpoints"

    provider: Mapped[str] = mapped_column(primary_key=True)
    last_success_at: Mapped[datetime | None] = mapped_column(UtcDateTime, nullable=True)
    window_start: Mapped[datetime | None] = mapped_column(UtcDateTime, nullable=True)
    window_end: Mapped[datetime | None] = mapped_column(UtcDateTime, nullable=True)
    cursor: Mapped[str | None]

    __table_args__ = (
        CheckConstraint(
            "(window_start IS NULL AND window_end IS NULL) OR "
            "(window_start IS NOT NULL AND window_end IS NOT NULL AND window_end >= window_start)",
            name="checkpoint_window_order",
        ),
        CheckConstraint(
            "cursor IS NULL OR window_start IS NOT NULL",
            name="checkpoint_cursor_requires_window",
        ),
    )
