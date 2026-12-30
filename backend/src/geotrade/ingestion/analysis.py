"""Rule based analysis stage for articles already committed by ingestion."""

from collections.abc import Callable
from datetime import UTC, datetime

from geotrade.domain import PipelineWriteBatch, StageResult, StageStatus
from geotrade.nlp.analyzer import AnalysisStatus, RuleBasedAnalyzer
from geotrade.pipeline import PipelineContext
from geotrade.repositories import IngestionReadRepository


class ArticleAnalysisStage:
    """Persist transparent, uncalibrated event extraction for new articles."""

    def __init__(
        self,
        repository: IngestionReadRepository,
        *,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._repository = repository
        self._clock = clock
        self._analyzer = RuleBasedAnalyzer(minimum_tokens=3, minimum_confidence=0.0)

    @property
    def name(self) -> str:
        return "article-analysis"

    def run(self, context: PipelineContext) -> StageResult:
        started_at = self._clock()
        events = []
        results = []
        provider_errors = 0
        for article_id, article in self._repository.list_articles_for_analysis():
            outcome = self._analyzer.analyze(article, article_id=article_id)
            if outcome.result is not None:
                results.append(outcome.result)
            events.extend(outcome.events)
            if outcome.status is AnalysisStatus.PROVIDER_UNAVAILABLE:
                provider_errors += 1

        context.stage_batch(PipelineWriteBatch(events=tuple(events), nlp_results=tuple(results)))
        finished_at = max(started_at, self._clock())
        return StageResult(
            stage_name=self.name,
            status=StageStatus.PARTIAL if provider_errors else StageStatus.SUCCEEDED,
            started_at=started_at,
            finished_at=finished_at,
            records_processed=len(results),
            error_count=provider_errors,
        )
