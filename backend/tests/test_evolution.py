from datetime import UTC, datetime, timedelta

from geotrade.narratives.evolution import ArticleMembership, measure_cluster_growth


def test_growth_counts_unique_articles_in_rolling_windows():
    end = datetime(2026, 1, 15, tzinfo=UTC)
    memberships = [
        ArticleMembership(1, "narrative-1", end - timedelta(days=2), "hash-1"),
        ArticleMembership(1, "narrative-1", end - timedelta(days=2), "hash-1"),
        ArticleMembership(2, "narrative-1", end - timedelta(days=8), "hash-2"),
        ArticleMembership(3, "narrative-1", end - timedelta(days=1), "hash-2"),
        ArticleMembership(4, "narrative-2", end, "hash-4"),
        ArticleMembership(5, "narrative-1", end + timedelta(days=1), "hash-5"),
    ]
    result = measure_cluster_growth("narrative-1", memberships, as_of=end)
    assert result.current_count == 1
    assert result.previous_count == 1
    assert result.growth_count == 0
    assert result.growth_rate == 0.0


def test_growth_rate_is_none_when_previous_window_is_empty():
    end = datetime(2026, 1, 15, tzinfo=UTC)
    result = measure_cluster_growth(
        "narrative-1",
        [ArticleMembership(1, "narrative-1", end, "hash-1")],
        as_of=end,
    )
    assert result.current_count == 1
    assert result.previous_count == 0
    assert result.growth_rate is None


def test_duplicate_content_is_counted_once():
    end = datetime(2026, 1, 15, tzinfo=UTC)
    result = measure_cluster_growth(
        "narrative-1",
        [
            ArticleMembership(1, "narrative-1", end, "same"),
            ArticleMembership(2, "narrative-1", end, "same"),
        ],
        as_of=end,
    )
    assert result.current_count == 1
