from datetime import UTC, datetime, timedelta

import pytest

from geotrade._json_storage import (
    ArtifactNotFoundError,
    CorruptedArtifactError,
    IncompatibleArtifactError,
)
from geotrade.narratives.clustering import IncrementalClusterer
from geotrade.narratives.embeddings import TfidfEmbedder
from geotrade.narratives.storage import NarrativeClusterStore


def test_cluster_snapshot_restores_membership_duplicate_aliases_and_next_id(tmp_path):
    embedder = TfidfEmbedder()
    first, duplicate, other = embedder.fit_transform(
        [
            (1, "regional sanctions target financial institutions"),
            (2, "regional sanctions target financial institutions"),
            (3, "severe tropical storm threatens coastal communities"),
        ]
    )
    clusterer = IncrementalClusterer(
        similarity_threshold=0.2,
        outlier_policy="cluster",
    )
    start = datetime(2026, 1, 1, tzinfo=UTC)
    clusterer.assign(first, published_at=start)
    clusterer.assign(duplicate, published_at=start + timedelta(days=1))
    path = tmp_path / "clusters.json"
    NarrativeClusterStore(path).save(clusterer)

    restored = NarrativeClusterStore(path).load()
    repeated = restored.assign(duplicate, published_at=start + timedelta(days=2))
    assert repeated.duplicate
    assert restored.clusters[0].article_count == 1
    assert [item.article_id for item in restored.memberships()] == [1]

    other_copy = type(other)(
        article_id=4,
        terms=other.terms,
        dimension=other.dimension,
        model_version=other.model_version,
        content_hash=other.content_hash,
    )
    left = (
        NarrativeClusterStore(path)
        .load()
        .assign(other_copy, published_at=start + timedelta(days=3))
    )
    right = (
        NarrativeClusterStore(path)
        .load()
        .assign(other_copy, published_at=start + timedelta(days=3))
    )
    assert left.cluster_id == right.cluster_id


def test_missing_and_corrupt_cluster_snapshots_fail_explicitly(tmp_path):
    path = tmp_path / "clusters.json"
    store = NarrativeClusterStore(path)
    with pytest.raises(ArtifactNotFoundError):
        store.load()

    embedding = TfidfEmbedder().fit_transform([(1, "a conflict escalates")])[0]
    clusterer = IncrementalClusterer(similarity_threshold=0.5, outlier_policy="cluster")
    clusterer.assign(embedding, published_at=datetime(2026, 1, 1, tzinfo=UTC))
    store.save(clusterer)
    path.write_text("broken", encoding="utf-8")
    with pytest.raises(CorruptedArtifactError):
        store.load()


def test_invalid_cluster_state_is_not_restored(tmp_path):
    embedding = TfidfEmbedder().fit_transform([(1, "a conflict escalates")])[0]
    clusterer = IncrementalClusterer(similarity_threshold=0.5, outlier_policy="cluster")
    clusterer.assign(embedding, published_at=datetime(2026, 1, 1, tzinfo=UTC))
    state = clusterer.to_state()
    state["next_id"] = 1
    with pytest.raises(ValueError, match="next cluster ID"):
        IncrementalClusterer.from_state(state)


def test_snapshot_checks_expected_embedding_identity(tmp_path):
    embedding = TfidfEmbedder().fit_transform([(1, "a conflict escalates")])[0]
    clusterer = IncrementalClusterer(
        run_id="identity-run",
        similarity_threshold=0.5,
        outlier_policy="cluster",
    )
    clusterer.assign(embedding, published_at=datetime(2026, 1, 1, tzinfo=UTC))
    store = NarrativeClusterStore(tmp_path / "clusters.json")
    store.save(clusterer)

    with pytest.raises(IncompatibleArtifactError, match="model version"):
        store.load(expected_model_version="other-model")
    with pytest.raises(IncompatibleArtifactError, match="dimension"):
        store.load(expected_dimension=embedding.dimension + 1)
