"""Persistent JSON snapshots for incremental narrative clusters."""

from pathlib import Path

from geotrade._json_storage import (
    ArtifactNotFoundError,
    CorruptedArtifactError,
    IncompatibleArtifactError,
    read_json_artifact,
    write_json_artifact,
)
from geotrade.narratives.clustering import IncrementalClusterer

_ARTIFACT_TYPE = "geotrade.narrative-clusters"
_FORMAT_VERSION = 1


class NarrativeClusterStore:
    """Save and restore one clusterer state without changing database schemas.

    Snapshots contain centroids, unique memberships, duplicate aliases, hashes,
    timestamps, and the embedding identity. Updates replace the snapshot
    atomically; the store intentionally does not merge multiple writers.
    """

    def __init__(self, storage_path: str | Path) -> None:
        self.storage_path = Path(storage_path)

    def save(self, clusterer: IncrementalClusterer) -> Path:
        """Atomically persist a complete clusterer snapshot."""
        write_json_artifact(
            self.storage_path,
            artifact_type=_ARTIFACT_TYPE,
            format_version=_FORMAT_VERSION,
            payload=clusterer.to_state(),
        )
        return self.storage_path

    def load(
        self,
        *,
        expected_model_version: str | None = None,
        expected_dimension: int | None = None,
    ) -> IncrementalClusterer:
        """Restore a snapshot; missing or invalid state is never replaced silently."""
        state = read_json_artifact(
            self.storage_path,
            artifact_type=_ARTIFACT_TYPE,
            format_version=_FORMAT_VERSION,
        )
        try:
            clusterer = IncrementalClusterer.from_state(state)
        except (KeyError, TypeError, ValueError, OverflowError) as error:
            raise CorruptedArtifactError("narrative cluster state is invalid") from error
        identity = clusterer.embedding_identity
        if expected_model_version is not None and (
            identity is None or identity[0] != expected_model_version
        ):
            raise IncompatibleArtifactError(
                "cluster snapshot embedding model version does not match"
            )
        if expected_dimension is not None and (
            identity is None or identity[1] != expected_dimension
        ):
            raise IncompatibleArtifactError(
                "cluster snapshot embedding dimension does not match"
            )
        return clusterer


__all__ = [
    "ArtifactNotFoundError",
    "CorruptedArtifactError",
    "NarrativeClusterStore",
]
