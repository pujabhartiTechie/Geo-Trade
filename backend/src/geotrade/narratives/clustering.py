"""Incremental nearest-centroid clustering over sparse TF-IDF vectors."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal
from uuid import uuid4

from geotrade.narratives.embeddings import (
    TfidfEmbedding,
)
from geotrade.narratives.evolution import ArticleMembership
from geotrade.narratives.matching import PriorNarrativeMatcher


@dataclass(frozen=True)
class ClusterAssignment:
    article_id: int
    cluster_id: str | None
    similarity: float
    created: bool
    duplicate: bool
    outlier: bool
    run_id: str


@dataclass(frozen=True)
class MembershipResult:
    article_id: int
    cluster_id: str
    published_at: datetime
    content_hash: str
    duplicate: bool
    alias_of: int


@dataclass(frozen=True)
class ClusterSnapshot:
    cluster_id: str
    article_count: int
    centroid_terms: tuple[tuple[str, float], ...]
    model_version: str
    created_at: datetime
    updated_at: datetime
    run_id: str


@dataclass
class _ClusterState:
    cluster_id: str
    centroid: dict[str, float]
    count: int
    model_version: str
    dimension: int
    run_id: str
    created_at: datetime
    updated_at: datetime
    article_ids: list[int] = field(default_factory=list)
    article_timestamps: dict[int, datetime] = field(default_factory=dict)


class IncrementalClusterer:
    """Assign by nearest centroid; below-threshold documents start outlier clusters."""

    def __init__(
        self,
        *,
        similarity_threshold: float = 0.35,
        run_id: str | None = None,
        outlier_policy: Literal["cluster", "unassigned"] = "cluster",
        prior_matcher: PriorNarrativeMatcher | None = None,
    ) -> None:
        if not 0.0 <= similarity_threshold <= 1.0:
            raise ValueError("similarity_threshold must be between 0 and 1")
        if outlier_policy not in ("cluster", "unassigned"):
            raise ValueError("outlier_policy must be 'cluster' or 'unassigned'")
        resolved_run_id = uuid4().hex if run_id is None else run_id
        if not resolved_run_id or any(
            not (character.isalnum() or character in "-_")
            for character in resolved_run_id
        ):
            raise ValueError("run_id must contain only letters, digits, hyphens, or underscores")
        self.similarity_threshold = similarity_threshold
        self.run_id = resolved_run_id
        self.outlier_policy = outlier_policy
        self.prior_matcher = (
            prior_matcher if prior_matcher is not None else PriorNarrativeMatcher()
        )
        self._clusters: dict[str, _ClusterState] = {}
        self._article_to_cluster: dict[int, str] = {}
        self._article_hashes: dict[int, str] = {}
        self._article_alias_of: dict[int, int] = {}
        self._article_timestamps: dict[int, datetime] = {}
        self._hash_to_cluster: dict[str, str] = {}
        self._hash_to_article: dict[str, int] = {}
        self._next_id = 1

    @staticmethod
    def _timestamp(value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("published_at must be timezone-aware")
        return value.astimezone(UTC)

    @staticmethod
    def _centroid_embedding(
        cluster: _ClusterState,
        article_id: int,
        content_hash: str,
    ) -> TfidfEmbedding:
        return TfidfEmbedding(
            article_id=article_id,
            terms=tuple(sorted(cluster.centroid.items())),
            dimension=cluster.dimension,
            model_version=cluster.model_version,
            content_hash=content_hash,
        )

    def _create_cluster(
        self, embedding: TfidfEmbedding, timestamp: datetime
    ) -> ClusterAssignment:
        cluster_id = f"narrative-{self.run_id}-{self._next_id:06d}"
        self._next_id += 1
        state = _ClusterState(
            cluster_id=cluster_id,
            centroid=dict(embedding.terms),
            count=1,
            model_version=embedding.model_version,
            dimension=embedding.dimension,
            run_id=self.run_id,
            created_at=timestamp,
            updated_at=timestamp,
            article_ids=[embedding.article_id],
            article_timestamps={embedding.article_id: timestamp},
        )
        self._clusters[cluster_id] = state
        self._article_to_cluster[embedding.article_id] = cluster_id
        self._article_hashes[embedding.article_id] = embedding.content_hash
        self._article_alias_of[embedding.article_id] = embedding.article_id
        self._article_timestamps[embedding.article_id] = timestamp
        self._hash_to_cluster[embedding.content_hash] = cluster_id
        self._hash_to_article[embedding.content_hash] = embedding.article_id
        return ClusterAssignment(
            article_id=embedding.article_id,
            cluster_id=cluster_id,
            similarity=0.0,
            created=True,
            duplicate=False,
            outlier=True,
            run_id=self.run_id,
        )

    def assign(self, embedding: TfidfEmbedding, *, published_at: datetime) -> ClusterAssignment:
        timestamp = self._timestamp(published_at)
        if embedding.article_id in self._article_to_cluster:
            if self._article_hashes[embedding.article_id] != embedding.content_hash:
                raise ValueError("article_id is already associated with different content")
            cluster = self._clusters[self._article_to_cluster[embedding.article_id]]
            if (
                cluster.model_version != embedding.model_version
                or cluster.dimension != embedding.dimension
            ):
                raise ValueError("duplicate article embedding uses a different model version")
            return ClusterAssignment(
                article_id=embedding.article_id,
                cluster_id=self._article_to_cluster[embedding.article_id],
                similarity=1.0,
                created=False,
                duplicate=True,
                outlier=False,
                run_id=self.run_id,
            )
        if embedding.content_hash in self._hash_to_cluster:
            cluster_id = self._hash_to_cluster[embedding.content_hash]
            cluster = self._clusters[cluster_id]
            if (
                cluster.model_version != embedding.model_version
                or cluster.dimension != embedding.dimension
            ):
                raise ValueError("duplicate content embedding uses a different model version")
            self._article_to_cluster[embedding.article_id] = cluster_id
            self._article_hashes[embedding.article_id] = embedding.content_hash
            self._article_alias_of[embedding.article_id] = self._hash_to_article[
                embedding.content_hash
            ]
            self._article_timestamps[embedding.article_id] = timestamp
            return ClusterAssignment(
                article_id=embedding.article_id,
                cluster_id=cluster_id,
                similarity=1.0,
                created=False,
                duplicate=True,
                outlier=False,
                run_id=self.run_id,
            )
        if not self._clusters:
            return self._create_cluster(embedding, timestamp)

        candidates: list[tuple[str, TfidfEmbedding]] = []
        for cluster_id, cluster in self._clusters.items():
            if (
                cluster.model_version != embedding.model_version
                or cluster.dimension != embedding.dimension
            ):
                raise ValueError("embedding model version and dimension must remain consistent")
            candidates.append(
                (
                    cluster_id,
                    self._centroid_embedding(
                        cluster,
                        embedding.article_id,
                        embedding.content_hash,
                    ),
                )
            )
        match = self.prior_matcher.match(
            embedding,
            candidates,
            similarity_threshold=self.similarity_threshold,
        )
        if match is None:
            if self.outlier_policy == "unassigned":
                return ClusterAssignment(
                    article_id=embedding.article_id,
                    cluster_id=None,
                    similarity=0.0,
                    created=False,
                    duplicate=False,
                    outlier=True,
                    run_id=self.run_id,
                )
            return self._create_cluster(embedding, timestamp)

        similarity, cluster_id = match.similarity, match.cluster_id
        cluster = self._clusters[cluster_id]
        incoming = dict(embedding.terms)
        terms = set(cluster.centroid) | set(incoming)
        averaged = {
            term: (cluster.centroid.get(term, 0.0) * cluster.count + incoming.get(term, 0.0))
            / (cluster.count + 1)
            for term in terms
        }
        cluster.centroid = {term: value for term, value in averaged.items() if value}
        cluster.count += 1
        cluster.updated_at = max(cluster.updated_at, timestamp)
        cluster.article_ids.append(embedding.article_id)
        cluster.article_timestamps[embedding.article_id] = timestamp
        self._article_to_cluster[embedding.article_id] = cluster_id
        self._article_hashes[embedding.article_id] = embedding.content_hash
        self._article_alias_of[embedding.article_id] = embedding.article_id
        self._article_timestamps[embedding.article_id] = timestamp
        self._hash_to_cluster[embedding.content_hash] = cluster_id
        self._hash_to_article[embedding.content_hash] = embedding.article_id
        return ClusterAssignment(
            article_id=embedding.article_id,
            cluster_id=cluster_id,
            similarity=similarity,
            created=False,
            duplicate=False,
            outlier=False,
            run_id=self.run_id,
        )

    @property
    def clusters(self) -> tuple[ClusterSnapshot, ...]:
        return tuple(
            ClusterSnapshot(
                cluster_id=cluster.cluster_id,
                article_count=cluster.count,
                centroid_terms=tuple(sorted(cluster.centroid.items())),
                model_version=cluster.model_version,
                created_at=cluster.created_at,
                updated_at=cluster.updated_at,
                run_id=cluster.run_id,
            )
            for cluster in self._clusters.values()
        )

    def memberships(self) -> tuple[ArticleMembership, ...]:
        """Return unique counted members, preserving the original convenience API."""
        return tuple(
            ArticleMembership(
                article_id=article_id,
                cluster_id=cluster.cluster_id,
                published_at=cluster.article_timestamps[article_id],
                content_hash=self._article_hashes[article_id],
            )
            for cluster in self._clusters.values()
            for article_id in cluster.article_ids
        )

    def membership_results(self) -> tuple[MembershipResult, ...]:
        """Return unique members and duplicate aliases, with canonical article IDs."""
        return tuple(
            MembershipResult(
                article_id=article_id,
                cluster_id=cluster_id,
                published_at=self._article_timestamps[article_id],
                content_hash=self._article_hashes[article_id],
                duplicate=self._article_alias_of[article_id] != article_id,
                alias_of=self._article_alias_of[article_id],
            )
            for article_id, cluster_id in sorted(self._article_to_cluster.items())
        )

    @property
    def embedding_identity(self) -> tuple[str, int] | None:
        if not self._clusters:
            return None
        cluster = next(iter(self._clusters.values()))
        return cluster.model_version, cluster.dimension

    def to_state(self) -> dict[str, Any]:
        """Return the complete JSON-compatible state needed for deterministic restore."""
        return {
            "state_version": 2,
            "similarity_threshold": self.similarity_threshold,
            "run_id": self.run_id,
            "outlier_policy": self.outlier_policy,
            "next_id": self._next_id,
            "clusters": [
                {
                    "cluster_id": cluster.cluster_id,
                    "centroid": [list(item) for item in sorted(cluster.centroid.items())],
                    "count": cluster.count,
                    "model_version": cluster.model_version,
                    "dimension": cluster.dimension,
                    "run_id": cluster.run_id,
                    "created_at": cluster.created_at.isoformat(),
                    "updated_at": cluster.updated_at.isoformat(),
                    "memberships": [
                        [article_id, cluster.article_timestamps[article_id].isoformat()]
                        for article_id in cluster.article_ids
                    ],
                }
                for cluster in self._clusters.values()
            ],
            "article_to_cluster": [
                list(item) for item in sorted(self._article_to_cluster.items())
            ],
            "article_hashes": [list(item) for item in sorted(self._article_hashes.items())],
            "article_aliases": [
                list(item) for item in sorted(self._article_alias_of.items())
            ],
            "article_timestamps": [
                [article_id, timestamp.isoformat()]
                for article_id, timestamp in sorted(self._article_timestamps.items())
            ],
        }

    @classmethod
    def from_state(cls, state: Any) -> IncrementalClusterer:
        """Restore validated state, including duplicate aliases not counted as members."""
        required = {
            "similarity_threshold",
            "next_id",
            "clusters",
            "article_to_cluster",
            "article_hashes",
        }
        optional = {
            "state_version",
            "run_id",
            "outlier_policy",
            "article_aliases",
            "article_timestamps",
        }
        if (
            not isinstance(state, dict)
            or not required.issubset(state)
            or not set(state).issubset(required | optional)
        ):
            raise ValueError("cluster state has invalid fields")
        threshold = state["similarity_threshold"]
        if (
            isinstance(threshold, bool)
            or not isinstance(threshold, (int, float))
            or not math.isfinite(threshold)
        ):
            raise ValueError("cluster threshold must be finite")
        run_id = state.get("run_id", "legacy")
        outlier_policy = state.get("outlier_policy", "cluster")
        clusterer = cls(
            similarity_threshold=float(threshold),
            run_id=run_id,
            outlier_policy=outlier_policy,
        )
        if state.get("state_version", 1) not in (1, 2):
            raise ValueError("unsupported cluster state version")
        raw_clusters = state["clusters"]
        if not isinstance(raw_clusters, list):
            raise ValueError("clusters must be a list")
        cluster_ids: set[str] = set()
        memberships_seen: set[int] = set()
        model_identity: tuple[str, int] | None = None
        largest_generated_id = 0

        def read_timestamp(value: Any) -> datetime:
            if not isinstance(value, str):
                raise ValueError("cluster timestamps must be ISO strings")
            timestamp = datetime.fromisoformat(value)
            return cls._timestamp(timestamp)

        for raw in raw_clusters:
            expected = {
                "cluster_id",
                "centroid",
                "count",
                "model_version",
                "dimension",
                "created_at",
                "updated_at",
                "memberships",
            }
            if not isinstance(raw, dict):
                raise ValueError("cluster record must be an object")
            if "run_id" in raw:
                expected.add("run_id")
            if set(raw) != expected:
                raise ValueError("cluster record has invalid fields")
            cluster_id = raw["cluster_id"]
            model_version = raw["model_version"]
            cluster_run_id = raw.get("run_id", run_id)
            dimension = raw["dimension"]
            count = raw["count"]
            if (
                not isinstance(cluster_id, str)
                or not cluster_id
                or cluster_id in cluster_ids
                or not isinstance(model_version, str)
                or not model_version.strip()
                or cluster_run_id != run_id
                or isinstance(dimension, bool)
                or not isinstance(dimension, int)
                or dimension < 1
                or isinstance(count, bool)
                or not isinstance(count, int)
                or count < 1
            ):
                raise ValueError("cluster identity, count, or dimension is invalid")
            identity = (model_version, dimension)
            if model_identity is not None and identity != model_identity:
                raise ValueError("restored clusters must share one embedding identity")
            model_identity = identity
            if cluster_id.startswith("narrative-"):
                suffix = cluster_id.rsplit("-", maxsplit=1)[-1]
                if suffix.isdigit():
                    largest_generated_id = max(largest_generated_id, int(suffix))

            centroid_data = raw["centroid"]
            if not isinstance(centroid_data, list):
                raise ValueError("cluster centroid must be a list")
            centroid: dict[str, float] = {}
            for item in centroid_data:
                if (
                    not isinstance(item, list)
                    or len(item) != 2
                    or not isinstance(item[0], str)
                    or not item[0]
                    or item[0] in centroid
                    or isinstance(item[1], bool)
                    or not isinstance(item[1], (int, float))
                    or not math.isfinite(item[1])
                    or item[1] < 0.0
                ):
                    raise ValueError("cluster centroid terms are invalid")
                centroid[item[0]] = float(item[1])
            if len(centroid) > dimension:
                raise ValueError("cluster centroid exceeds its vector dimension")

            created_at = read_timestamp(raw["created_at"])
            updated_at = read_timestamp(raw["updated_at"])
            if updated_at < created_at:
                raise ValueError("cluster update time cannot precede creation time")
            raw_memberships = raw["memberships"]
            if not isinstance(raw_memberships, list) or len(raw_memberships) != count:
                raise ValueError("cluster count does not match its unique memberships")
            article_ids: list[int] = []
            article_timestamps: dict[int, datetime] = {}
            for item in raw_memberships:
                if (
                    not isinstance(item, list)
                    or len(item) != 2
                    or isinstance(item[0], bool)
                    or not isinstance(item[0], int)
                    or item[0] <= 0
                    or item[0] in memberships_seen
                ):
                    raise ValueError("cluster membership identity is invalid or repeated")
                article_id = item[0]
                timestamp = read_timestamp(item[1])
                article_ids.append(article_id)
                article_timestamps[article_id] = timestamp
                memberships_seen.add(article_id)

            cluster_ids.add(cluster_id)
            clusterer._clusters[cluster_id] = _ClusterState(
                cluster_id=cluster_id,
                centroid=centroid,
                count=count,
                model_version=model_version,
                dimension=dimension,
                run_id=cluster_run_id,
                created_at=created_at,
                updated_at=updated_at,
                article_ids=article_ids,
                article_timestamps=article_timestamps,
            )

        raw_mapping = state["article_to_cluster"]
        raw_hashes = state["article_hashes"]
        if not isinstance(raw_mapping, list) or not isinstance(raw_hashes, list):
            raise ValueError("article mappings and hashes must be lists")
        article_to_cluster: dict[int, str] = {}
        for item in raw_mapping:
            if (
                not isinstance(item, list)
                or len(item) != 2
                or isinstance(item[0], bool)
                or not isinstance(item[0], int)
                or item[0] <= 0
                or item[0] in article_to_cluster
                or item[1] not in cluster_ids
            ):
                raise ValueError("article-to-cluster mapping is invalid")
            article_to_cluster[item[0]] = item[1]
        article_hashes: dict[int, str] = {}
        for item in raw_hashes:
            if (
                not isinstance(item, list)
                or len(item) != 2
                or isinstance(item[0], bool)
                or not isinstance(item[0], int)
                or item[0] <= 0
                or item[0] in article_hashes
                or not isinstance(item[1], str)
                or not item[1]
            ):
                raise ValueError("article content hash mapping is invalid")
            article_hashes[item[0]] = item[1]
        if set(article_to_cluster) != set(article_hashes):
            raise ValueError("article and content-hash mappings must have equal identities")
        alias_data = state.get("article_aliases")
        if alias_data is None:
            article_alias_of = {
                article_id: article_id for article_id in memberships_seen
            }
            for article_id, cluster_id in article_to_cluster.items():
                if article_id not in article_alias_of:
                    canonical = next(
                        (
                            member_id
                            for member_id in clusterer._clusters[cluster_id].article_ids
                            if article_hashes.get(member_id) == article_hashes[article_id]
                        ),
                        None,
                    )
                    if canonical is None:
                        raise ValueError("legacy duplicate mapping has no canonical member")
                    article_alias_of[article_id] = canonical
        else:
            if not isinstance(alias_data, list):
                raise ValueError("article aliases must be a list")
            article_alias_of = {}
            for item in alias_data:
                if (
                    not isinstance(item, list)
                    or len(item) != 2
                    or isinstance(item[0], bool)
                    or not isinstance(item[0], int)
                    or isinstance(item[1], bool)
                    or not isinstance(item[1], int)
                    or item[0] in article_alias_of
                ):
                    raise ValueError("article alias mapping is invalid")
                article_alias_of[item[0]] = item[1]
            if set(article_alias_of) != set(article_to_cluster):
                raise ValueError("article aliases must cover all mapped articles")

        timestamp_data = state.get("article_timestamps")
        if timestamp_data is None:
            article_timestamps = {
                article_id: cluster.article_timestamps[article_id]
                for cluster in clusterer._clusters.values()
                for article_id in cluster.article_ids
            }
            for article_id, canonical in article_alias_of.items():
                if article_id not in article_timestamps:
                    article_timestamps[article_id] = article_timestamps[canonical]
        else:
            if not isinstance(timestamp_data, list):
                raise ValueError("article timestamps must be a list")
            article_timestamps = {}
            for item in timestamp_data:
                if (
                    not isinstance(item, list)
                    or len(item) != 2
                    or isinstance(item[0], bool)
                    or not isinstance(item[0], int)
                    or item[0] in article_timestamps
                ):
                    raise ValueError("article timestamp entry is invalid")
                article_timestamps[item[0]] = read_timestamp(item[1])
            if set(article_timestamps) != set(article_to_cluster):
                raise ValueError("article timestamps must cover all mapped articles")

        for cluster in clusterer._clusters.values():
            if any(
                article_to_cluster.get(article_id) != cluster.cluster_id
                for article_id in cluster.article_ids
            ):
                raise ValueError("cluster memberships disagree with article mappings")
            if any(
                article_alias_of.get(article_id) != article_id
                for article_id in cluster.article_ids
            ):
                raise ValueError("unique cluster members cannot be aliases")
        if not memberships_seen.issubset(article_to_cluster):
            raise ValueError("a cluster member has no article mapping")
        canonical_articles = {
            article_id
            for article_id, canonical in article_alias_of.items()
            if article_id == canonical
        }
        if canonical_articles != memberships_seen:
            raise ValueError("unique article aliases must match cluster memberships")
        for article_id, canonical in article_alias_of.items():
            if (
                canonical not in article_to_cluster
                or article_to_cluster[canonical] != article_to_cluster[article_id]
                or article_hashes[canonical] != article_hashes[article_id]
                or article_alias_of.get(canonical) != canonical
            ):
                raise ValueError("article alias does not point to a canonical member")

        hash_to_cluster: dict[str, str] = {}
        hash_to_article: dict[str, int] = {}
        for article_id, content_hash in article_hashes.items():
            cluster_id = article_to_cluster[article_id]
            previous_cluster = hash_to_cluster.setdefault(content_hash, cluster_id)
            if previous_cluster != cluster_id:
                raise ValueError("identical content hashes cannot belong to different clusters")
            canonical = article_alias_of[article_id]
            hash_to_article.setdefault(content_hash, canonical)
        if set(article_timestamps) != set(article_to_cluster):
            raise ValueError("article timestamps do not match mapped articles")
        next_id = state["next_id"]
        if (
            isinstance(next_id, bool)
            or not isinstance(next_id, int)
            or next_id <= largest_generated_id
            or next_id < 1
        ):
            raise ValueError("next cluster ID is invalid")
        clusterer._article_to_cluster = article_to_cluster
        clusterer._article_hashes = article_hashes
        clusterer._article_alias_of = article_alias_of
        clusterer._article_timestamps = article_timestamps
        clusterer._hash_to_cluster = hash_to_cluster
        clusterer._hash_to_article = hash_to_article
        clusterer._next_id = next_id
        return clusterer
