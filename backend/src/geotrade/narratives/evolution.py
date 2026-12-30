"""Unique-article cluster counts over rolling time windows."""

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta


@dataclass(frozen=True)
class ArticleMembership:
    article_id: int
    cluster_id: str
    published_at: datetime
    content_hash: str | None = None
    duplicate: bool = False


@dataclass(frozen=True)
class ClusterGrowth:
    cluster_id: str
    window_start: datetime
    window_end: datetime
    current_count: int
    previous_count: int
    growth_count: int
    growth_rate: float | None


def measure_cluster_growth(
    cluster_id: str,
    memberships: tuple[ArticleMembership, ...] | list[ArticleMembership],
    *,
    as_of: datetime,
    window: timedelta = timedelta(days=7),
) -> ClusterGrowth:
    """Count unique non-duplicate articles in current and immediately prior windows."""
    if not cluster_id.strip():
        raise ValueError("cluster_id must not be blank")
    if window.total_seconds() <= 0:
        raise ValueError("window must be positive")
    if as_of.tzinfo is None or as_of.utcoffset() is None:
        raise ValueError("as_of must be timezone-aware")
    end = as_of.astimezone(UTC)
    start = end - window
    previous_start = start - window

    seen_ids: set[int] = set()
    seen_hashes: set[str] = set()
    current_ids: set[int] = set()
    previous_ids: set[int] = set()
    candidates: list[tuple[datetime, ArticleMembership]] = []
    for membership in memberships:
        if membership.cluster_id != cluster_id or membership.duplicate:
            continue
        timestamp = membership.published_at
        if timestamp.tzinfo is None or timestamp.utcoffset() is None:
            raise ValueError("membership timestamps must be timezone-aware")
        candidates.append((timestamp.astimezone(UTC), membership))

    for timestamp, membership in sorted(
        candidates,
        key=lambda item: (item[0], item[1].article_id),
    ):
        if membership.article_id in seen_ids:
            continue
        if membership.content_hash and membership.content_hash in seen_hashes:
            continue
        if timestamp > end or timestamp < previous_start:
            continue
        seen_ids.add(membership.article_id)
        if membership.content_hash:
            seen_hashes.add(membership.content_hash)
        if start <= timestamp <= end:
            current_ids.add(membership.article_id)
        elif previous_start <= timestamp < start:
            previous_ids.add(membership.article_id)

    current_count = len(current_ids)
    previous_count = len(previous_ids)
    rate = current_count / previous_count - 1.0 if previous_count else None
    return ClusterGrowth(
        cluster_id=cluster_id,
        window_start=start,
        window_end=end,
        current_count=current_count,
        previous_count=previous_count,
        growth_count=current_count - previous_count,
        growth_rate=rate,
    )
