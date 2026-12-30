from datetime import UTC, datetime, timedelta

from geotrade.narratives.clustering import IncrementalClusterer
from geotrade.narratives.embeddings import TfidfEmbedder


def test_incremental_assignment_and_duplicate_handling():
    embedder = TfidfEmbedder()
    embeddings = embedder.fit_transform(
        [
            (1, "sanctions target financial institutions"),
            (2, "financial sanctions target banks"),
            (3, "tropical storm approaches coastal communities"),
        ]
    )
    clusterer = IncrementalClusterer(
        similarity_threshold=0.2,
        outlier_policy="cluster",
    )
    timestamp = datetime(2026, 1, 1, tzinfo=UTC)
    first = clusterer.assign(embeddings[0], published_at=timestamp)
    second = clusterer.assign(embeddings[1], published_at=timestamp + timedelta(days=1))
    third = clusterer.assign(embeddings[2], published_at=timestamp + timedelta(days=2))

    assert first.created and first.outlier
    assert second.cluster_id == first.cluster_id
    assert not second.created and not second.outlier
    assert third.cluster_id != first.cluster_id
    duplicate = clusterer.assign(embeddings[0], published_at=timestamp)
    assert duplicate.duplicate
    assert clusterer.clusters[0].article_count == 2


def test_duplicate_content_with_new_article_id_does_not_increase_cluster_count():
    embedder = TfidfEmbedder()
    first, duplicate = embedder.fit_transform([(1, "same report text"), (2, "same report text")])
    clusterer = IncrementalClusterer(similarity_threshold=0.5, outlier_policy="cluster")
    timestamp = datetime(2026, 1, 1, tzinfo=UTC)
    clusterer.assign(first, published_at=timestamp)
    outcome = clusterer.assign(duplicate, published_at=timestamp + timedelta(days=1))
    assert outcome.duplicate
    assert clusterer.clusters[0].article_count == 1


def test_reused_article_id_with_different_content_is_rejected():
    embedder = TfidfEmbedder()
    first, other = embedder.fit_transform([(1, "same report text"), (2, "different conflict")])
    clusterer = IncrementalClusterer(similarity_threshold=0.5, outlier_policy="cluster")
    timestamp = datetime(2026, 1, 1, tzinfo=UTC)
    clusterer.assign(first, published_at=timestamp)
    reused_id = type(other)(
        article_id=1,
        terms=other.terms,
        dimension=other.dimension,
        model_version=other.model_version,
        content_hash=other.content_hash,
    )
    try:
        clusterer.assign(reused_id, published_at=timestamp)
    except ValueError as error:
        assert "different content" in str(error)
    else:
        raise AssertionError("reused article identity with different content must fail")


def test_duplicate_content_with_different_embedding_version_is_rejected():
    first = TfidfEmbedder(model_version="v1").fit_transform([(1, "same report text")])[0]
    duplicate = TfidfEmbedder(model_version="v2").fit_transform([(2, "same report text")])[0]
    clusterer = IncrementalClusterer(similarity_threshold=0.5, outlier_policy="cluster")
    timestamp = datetime(2026, 1, 1, tzinfo=UTC)
    clusterer.assign(first, published_at=timestamp)
    try:
        clusterer.assign(duplicate, published_at=timestamp + timedelta(days=1))
    except ValueError as error:
        assert "different model version" in str(error)
    else:
        raise AssertionError("duplicate content across embedding versions must fail")


def test_cluster_rejects_naive_timestamps():
    embedding = TfidfEmbedder().fit_transform([(1, "some article content")])[0]
    try:
        IncrementalClusterer(
            similarity_threshold=0.5,
            outlier_policy="cluster",
        ).assign(embedding, published_at=datetime(2026, 1, 1))
    except ValueError as error:
        assert "timezone-aware" in str(error)
    else:
        raise AssertionError("naive timestamps must be rejected")
