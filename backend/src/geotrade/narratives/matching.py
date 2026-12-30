"""Explicit nearest-centroid matching rules for prior narrative clusters."""

from collections.abc import Sequence
from dataclasses import dataclass

from geotrade.narratives.embeddings import TfidfEmbedding, cosine_similarity


@dataclass(frozen=True)
class PriorNarrativeMatch:
    cluster_id: str
    similarity: float


class PriorNarrativeMatcher:
    """Match only compatible prior centroids meeting the configured threshold.

    Ties are resolved by lexicographically smallest cluster ID, ensuring stable
    assignment independent of dictionary insertion order.
    """

    def match(
        self,
        embedding: TfidfEmbedding,
        candidates: Sequence[tuple[str, TfidfEmbedding]],
        *,
        similarity_threshold: float,
    ) -> PriorNarrativeMatch | None:
        if not 0.0 <= similarity_threshold <= 1.0:
            raise ValueError("similarity_threshold must be between 0 and 1")
        scored = [
            (cosine_similarity(embedding, centroid), cluster_id)
            for cluster_id, centroid in candidates
        ]
        if not scored:
            return None
        similarity = max(score for score, _ in scored)
        if similarity < similarity_threshold:
            return None
        cluster_id = min(
            cluster_id for score, cluster_id in scored if score == similarity
        )
        return PriorNarrativeMatch(cluster_id=cluster_id, similarity=similarity)
