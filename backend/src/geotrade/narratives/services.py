"""Composable narrative embedding, clustering, and growth service interfaces."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import StrEnum

from geotrade.narratives.clustering import (
    ClusterAssignment,
    IncrementalClusterer,
    MembershipResult,
)
from geotrade.narratives.embeddings import (
    EmbeddingService,
    TfidfEmbedding,
)
from geotrade.narratives.evolution import (
    ArticleMembership,
    ClusterGrowth,
    measure_cluster_growth,
)


class ClusterArticleStatus(StrEnum):
    ASSIGNED = "ASSIGNED"
    UNASSIGNED = "UNASSIGNED"
    EMBEDDING_FAILED = "EMBEDDING_FAILED"
    CLUSTERING_FAILED = "CLUSTERING_FAILED"


@dataclass(frozen=True)
class ClusterArticleOutcome:
    article_id: int
    status: ClusterArticleStatus
    embedding: TfidfEmbedding | None
    assignment: ClusterAssignment | None
    error: str | None = None


class NarrativeClusterer:
    """Compose embedding and assignment while isolating per-article failures."""

    def __init__(
        self,
        *,
        embedding_service: EmbeddingService | None = None,
        clusterer: IncrementalClusterer | None = None,
    ) -> None:
        self.embedding_service = (
            embedding_service if embedding_service is not None else EmbeddingService()
        )
        self.clusterer = clusterer if clusterer is not None else IncrementalClusterer()

    def fit_assign(
        self,
        documents: Mapping[int, str] | Iterable[tuple[int, str]],
        *,
        published_at: Mapping[int, datetime],
    ) -> tuple[ClusterArticleOutcome, ...]:
        items = list(documents.items()) if isinstance(documents, Mapping) else list(documents)
        results: list[ClusterArticleOutcome] = []
        for outcome in self.embedding_service.fit_transform(items):
            if not outcome.succeeded:
                results.append(
                    ClusterArticleOutcome(
                        outcome.article_id,
                        ClusterArticleStatus.EMBEDDING_FAILED,
                        None,
                        None,
                        outcome.error,
                    )
                )
                continue
            timestamp = published_at.get(outcome.article_id)
            if timestamp is None:
                results.append(
                    ClusterArticleOutcome(
                        outcome.article_id,
                        ClusterArticleStatus.CLUSTERING_FAILED,
                        outcome.embedding,
                        None,
                        "published_at is required for each article",
                    )
                )
                continue
            try:
                assignment = self.clusterer.assign(
                    outcome.embedding,
                    published_at=timestamp,
                )
            except (TypeError, ValueError) as error:
                results.append(
                    ClusterArticleOutcome(
                        outcome.article_id,
                        ClusterArticleStatus.CLUSTERING_FAILED,
                        outcome.embedding,
                        None,
                        str(error),
                    )
                )
            else:
                results.append(
                    ClusterArticleOutcome(
                        outcome.article_id,
                        (
                            ClusterArticleStatus.UNASSIGNED
                            if assignment.cluster_id is None
                            else ClusterArticleStatus.ASSIGNED
                        ),
                        outcome.embedding,
                        assignment,
                    )
                )
        return tuple(results)

    def memberships(self) -> tuple[MembershipResult, ...]:
        return self.clusterer.membership_results()


class ClusterGrowthService:
    """Expose rolling unique-article cluster growth as a service object."""

    def measure(
        self,
        cluster_id: str,
        memberships: tuple[ArticleMembership, ...] | list[ArticleMembership],
        *,
        as_of: datetime,
        window: timedelta = timedelta(days=7),
    ) -> ClusterGrowth:
        return measure_cluster_growth(
            cluster_id,
            memberships,
            as_of=as_of,
            window=window,
        )
