from datetime import UTC, datetime

import pytest

from geotrade.narratives.clustering import IncrementalClusterer
from geotrade.narratives.embeddings import (
    EmbeddingService,
    TfidfEmbedder,
)
from geotrade.narratives.matching import PriorNarrativeMatcher
from geotrade.narratives.services import (
    ClusterArticleStatus,
    ClusterGrowthService,
    NarrativeClusterer,
)


def test_embedding_service_handles_empty_and_tiny_single_token_datasets():
    service = EmbeddingService()
    assert service.fit_transform([]) == ()
    result = service.fit_transform([(1, "x")])
    assert result[0].succeeded
    assert result[0].embedding is not None


class _FailingEmbedder:
    def fit_transform(self, _documents):
        raise RuntimeError("model unavailable")

    def transform(self, _article_id, _text):
        raise RuntimeError("model unavailable")


def test_embedding_failures_are_reported_per_article_without_aborting_batch():
    service = EmbeddingService(_FailingEmbedder())
    result = service.fit_transform([(1, "first article"), (2, "second article")])
    assert len(result) == 2
    assert all(not item.succeeded for item in result)
    assert all("model unavailable" in (item.error or "") for item in result)

    pipeline = NarrativeClusterer(
        embedding_service=service,
        clusterer=IncrementalClusterer(
            similarity_threshold=0.5,
            outlier_policy="cluster",
        ),
    )
    outcomes = pipeline.fit_assign(
        [(1, "first article"), (2, "second article")],
        published_at={
            1: datetime(2026, 1, 1, tzinfo=UTC),
            2: datetime(2026, 1, 1, tzinfo=UTC),
        },
    )
    assert [item.status for item in outcomes] == [
        ClusterArticleStatus.EMBEDDING_FAILED,
        ClusterArticleStatus.EMBEDDING_FAILED,
    ]


def test_unassigned_noise_and_duplicate_aliases_are_explicit():
    start = datetime(2026, 1, 1, tzinfo=UTC)
    pipeline = NarrativeClusterer(
        clusterer=IncrementalClusterer(
            run_id="test-noise",
            similarity_threshold=0.99,
            outlier_policy="unassigned",
        )
    )
    outcomes = pipeline.fit_assign(
        [
            (1, "sanctions target banks"),
            (2, "sanctions target banks"),
            (3, "volcanic eruption closes airport"),
        ],
        published_at={article_id: start for article_id in (1, 2, 3)},
    )
    assert outcomes[0].status is ClusterArticleStatus.ASSIGNED
    assert outcomes[1].assignment is not None
    assert outcomes[1].assignment.duplicate
    assert outcomes[2].status is ClusterArticleStatus.UNASSIGNED
    assert outcomes[2].assignment is not None
    assert outcomes[2].assignment.cluster_id is None

    aliases = pipeline.memberships()
    assert [membership.article_id for membership in aliases] == [1, 2]
    assert aliases[1].duplicate
    assert aliases[1].alias_of == 1


def test_cluster_ids_are_isolated_by_run_namespace():
    embedding = TfidfEmbedder().fit_transform([(1, "one single article")])[0]
    timestamp = datetime(2026, 1, 1, tzinfo=UTC)
    first = IncrementalClusterer(
        run_id="run-a",
        similarity_threshold=0.5,
        outlier_policy="cluster",
    ).assign(
        embedding,
        published_at=timestamp,
    )
    second_embedding = type(embedding)(
        article_id=2,
        terms=embedding.terms,
        dimension=embedding.dimension,
        model_version=embedding.model_version,
        content_hash="different-content-hash",
    )
    second = IncrementalClusterer(
        run_id="run-b",
        similarity_threshold=0.5,
        outlier_policy="cluster",
    ).assign(
        second_embedding,
        published_at=timestamp,
    )
    assert first.cluster_id != second.cluster_id
    assert first.run_id == "run-a"
    assert second.run_id == "run-b"


def test_prior_narrative_matcher_uses_threshold_and_deterministic_ties():
    first, second = TfidfEmbedder().fit_transform(
        [(1, "trade sanctions announcement"), (2, "trade sanctions announcement")]
    )
    matcher = PriorNarrativeMatcher()
    match = matcher.match(
        first,
        (("narrative-b", second), ("narrative-a", second)),
        similarity_threshold=0.5,
    )
    assert match is not None
    assert match.cluster_id == "narrative-a"
    assert matcher.match(first, (), similarity_threshold=0.5) is None


def test_growth_service_delegates_unique_membership_measurement():
    service = ClusterGrowthService()
    result = service.measure(
        "narrative-test",
        [],
        as_of=datetime(2026, 1, 1, tzinfo=UTC),
    )
    assert result.current_count == 0
    assert result.previous_count == 0


def test_cluster_service_rejects_unknown_outlier_policy():
    with pytest.raises(ValueError, match="outlier_policy"):
        IncrementalClusterer(
            similarity_threshold=0.5,
            outlier_policy="drop",
        )
