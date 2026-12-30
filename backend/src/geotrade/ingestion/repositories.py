"""Pipeline-buffered adapters for Dev2 ingestion repository ports."""

from collections.abc import Callable
from datetime import UTC, date, datetime

from geotrade.domain import (
    IngestionProgress,
    MarketObservation,
    NormalizedArticle,
    PipelineWriteBatch,
    ProviderCheckpoint,
    QuarantinedArticleRecord,
)
from geotrade.pipeline import PipelineContext
from geotrade.preprocessing.normalizer import QuarantinedArticle
from geotrade.repositories import IngestionReadRepository


class BufferedNewsRepository:
    """Reads committed records and stages all ingestion writes in the run context."""

    def __init__(
        self,
        repository: IngestionReadRepository,
        context: PipelineContext,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._repository = repository
        self._context = context
        self._clock = clock
        self._articles: list[NormalizedArticle] = []
        self._quarantined: list[QuarantinedArticleRecord] = []
        self._progress: dict[tuple[str, date, date], IngestionProgress] = {}
        self._checkpoints: dict[str, ProviderCheckpoint] = {}

    def find_by_url(self, url: str) -> NormalizedArticle | None:
        return next((article for article in self._articles if article.url == url), None) or (
            self._repository.find_by_url(url)
        )

    def find_by_source_provider_id(
        self, source: str, provider_article_id: str
    ) -> NormalizedArticle | None:
        return next(
            (
                article
                for article in self._articles
                if article.source == source and article.provider_article_id == provider_article_id
            ),
            None,
        ) or self._repository.find_by_source_provider_id(source, provider_article_id)

    def find_by_content_hash(
        self, content_hash: str, since: datetime, until: datetime
    ) -> list[NormalizedArticle]:
        existing = self._repository.find_by_content_hash(content_hash, since, until)
        staged = [
            article
            for article in self._articles
            if article.content_hash == content_hash and since <= article.published_at <= until
        ]
        return existing + staged

    def add_article(self, article: NormalizedArticle) -> None:
        self._articles.append(article)

    def quarantine(self, record: QuarantinedArticle) -> None:
        self._quarantined.append(
            QuarantinedArticleRecord(
                title=record.title,
                summary=record.summary,
                url=record.url,
                provider_article_id=record.provider_article_id,
                published_at=record.published_at,
                reason=record.reason,
                quarantined_at=self._clock(),
            )
        )

    def get_progress(
        self, provider: str, start_day: date, end_day: date
    ) -> IngestionProgress | None:
        key = (provider, start_day, end_day)
        staged = self._progress.get(key)
        if staged is not None:
            return staged
        return self._repository.get_progress(provider, start_day, end_day)

    def save_progress(self, progress: IngestionProgress) -> None:
        key = (progress.provider, progress.start_day, progress.end_day)
        self._progress[key] = progress

    def get_last_success(self, provider: str) -> datetime | None:
        checkpoint = self.get_checkpoint(provider)
        return checkpoint.last_success_at if checkpoint is not None else None

    def save_last_success(self, provider: str, until: datetime) -> None:
        self.save_checkpoint(ProviderCheckpoint(provider=provider, last_success_at=until))

    def get_checkpoint(self, provider: str) -> ProviderCheckpoint | None:
        staged = self._checkpoints.get(provider)
        return staged if staged is not None else self._repository.get_checkpoint(provider)

    def save_checkpoint(self, checkpoint: ProviderCheckpoint) -> None:
        self._checkpoints[checkpoint.provider] = checkpoint

    def stage_batch(self) -> None:
        self._context.stage_batch(
            PipelineWriteBatch(
                articles=tuple(self._articles),
                quarantined_articles=tuple(self._quarantined),
                ingestion_progress=tuple(self._progress.values()),
                provider_checkpoints=tuple(self._checkpoints.values()),
            )
        )


class BufferedMarketRepository:
    """Reads committed observations and buffers new bars for the pipeline transaction."""

    def __init__(self, repository: IngestionReadRepository, context: PipelineContext) -> None:
        self._repository = repository
        self._context = context
        self._observations: list[MarketObservation] = []

    def find(self, instrument: str, timestamp: datetime) -> MarketObservation | None:
        staged = next(
            (
                observation
                for observation in self._observations
                if observation.instrument == instrument and observation.timestamp == timestamp
            ),
            None,
        )
        return staged or self._repository.find_market_observation(instrument, timestamp)

    def add_observation(self, observation: MarketObservation) -> None:
        self._observations.append(observation)

    def stage_batch(self) -> None:
        self._context.stage_batch(PipelineWriteBatch(market_observations=tuple(self._observations)))
