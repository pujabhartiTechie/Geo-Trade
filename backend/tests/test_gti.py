from datetime import UTC, date, datetime, timedelta, timezone

import pytest

from geotrade.domain import (
    GLOBAL_REGION,
    Article,
    Event,
    GTIScope,
    GTIStatus,
    NLPResult,
)
from geotrade.gti import GTICalculator, GTIConfig, GTIContribution

AS_OF = datetime(2026, 1, 15, 12, tzinfo=UTC)
DAY = date(2026, 1, 15)


def gti_config(**overrides) -> GTIConfig:
    values = {
        "intensity_weight": 0.35,
        "severity_weight": 0.30,
        "article_stress_weight": 0.20,
        "escalation_weight": 0.15,
        "current_window_days": 7,
        "baseline_window_days": 28,
        "intensity_saturation": 20.0,
        "escalation_pseudocount": 0.5,
        "age_decay_half_life_days": 14.0,
        "escalation_log_scale": 16.0,
        "formula_version": "test-gti-v1",
        "missing_data_policy": "strict",
    }
    values.update(overrides)
    return GTIConfig(**values)


def article(article_id: int, event_day: date, *, source_weight: float = 0.8) -> Article:
    return Article(
        title="Geopolitical event reported",
        source="test",
        source_weight=source_weight,
        published_at=datetime.combine(event_day, datetime.min.time(), tzinfo=UTC),
        url=f"https://example.test/{article_id}",
        language="en",
        content_hash=f"hash-{article_id}",
    )


def event(
    article_id: int,
    *,
    region: str | None = "EUROPE",
    country_code: str | None = None,
    severity: float = 0.7,
) -> Event:
    return Event(
        article_id=article_id,
        event_type="CONFLICT",
        region=region,
        country_code=country_code,
        unresolved_reason="no_geographic_reference" if region is None else None,
        severity=severity,
        confidence=0.0,
    )


def nlp_result(article_id: int, stress: float = 0.6) -> NLPResult:
    return NLPResult(
        article_id=article_id,
        sentiment="NEGATIVE",
        stress_score=stress,
        classifier_confidence=0.0,
        model_versions="rules-v1",
    )


def calculate(
    events: list[Event],
    articles: dict[int, Article],
    results: dict[int, NLPResult],
    *,
    scope: GTIScope = GTIScope.REGION,
    region: str = "EUROPE",
    coverage: bool = True,
):
    return GTICalculator(gti_config()).calculate(
        day=DAY,
        scope=scope,
        region=region,
        events=events,
        articles=articles,
        nlp_results=results,
        coverage_complete=coverage,
        calculated_at=AS_OF,
    )


def test_incomplete_coverage_is_no_data_not_zero():
    result = calculate([], {}, {}, coverage=False)
    assert result.status is GTIStatus.NO_DATA
    assert result.score is None
    assert result.components == {}


def test_complete_coverage_with_no_events_is_a_valid_zero():
    result = calculate([], {}, {})
    assert result.status is GTIStatus.OK
    assert result.score == 0.0
    assert result.components["intensity"] == 0.0


def test_article_timestamp_is_attributed_by_utc_date():
    india = timezone(timedelta(hours=5, minutes=30))
    source = Article(
        title="Geopolitical event reported",
        source="test",
        source_weight=0.8,
        published_at=datetime(2026, 1, 16, 0, 30, tzinfo=india),
        url="https://example.test/utc-boundary",
        language="en",
        content_hash="utc-boundary",
    )
    result = calculate(
        [event(1)],
        {1: source},
        {1: nlp_result(1)},
    )
    assert source.published_at.astimezone(UTC).date() == DAY
    assert result.components["current_weighted_event_count"] == pytest.approx(0.8)


def test_zero_weight_events_do_not_become_a_false_zero_score():
    current_article = article(1, DAY, source_weight=0.0)
    result = calculate(
        [event(1)],
        {1: current_article},
        {1: nlp_result(1)},
    )
    assert result.status is GTIStatus.NO_DATA
    assert result.score is None


def test_regional_calculation_includes_weighted_components():
    current_article = article(1, DAY)
    prior_article = article(2, DAY - timedelta(days=8))
    result = calculate(
        [event(1), event(2)],
        {1: current_article, 2: prior_article},
        {1: nlp_result(1, 0.8), 2: nlp_result(2, 0.2)},
    )
    assert result.status is GTIStatus.OK
    assert 0.0 < result.score <= 100.0
    assert result.components["severity"] == pytest.approx(0.7)
    assert result.components["article_stress"] == pytest.approx(0.8)
    assert result.components["intensity_contribution"] == pytest.approx(
        gti_config().intensity_weight * result.components["intensity"]
    )
    assert result.formula_version == "test-gti-v1"


def test_missing_article_nlp_or_unresolved_region_is_no_data():
    assert calculate([event(9)], {}, {}, coverage=True).status is GTIStatus.NO_DATA

    current_article = article(1, DAY)
    assert (
        calculate(
            [event(1)],
            {1: current_article},
            {},
        ).status
        is GTIStatus.NO_DATA
    )

    assert (
        calculate(
            [event(1, region=None)],
            {1: current_article},
            {1: nlp_result(1)},
        ).status
        is GTIStatus.NO_DATA
    )


def test_global_scope_aggregates_events_across_regions():
    current_article = article(1, DAY)
    result = calculate(
        [event(1)],
        {1: current_article},
        {1: nlp_result(1)},
        scope=GTIScope.GLOBAL,
        region=GLOBAL_REGION,
    )
    assert result.status is GTIStatus.OK


def test_same_article_category_is_not_overcounted_across_geographies():
    current_article = article(1, DAY)
    events = [
        event(1, country_code="UA", severity=0.6),
        event(1, country_code="PL", severity=0.8),
    ]
    articles = {1: current_article}
    results = {1: nlp_result(1)}

    regional = calculate(events, articles, results)
    global_result = calculate(
        events,
        articles,
        results,
        scope=GTIScope.GLOBAL,
        region=GLOBAL_REGION,
    )
    assert regional.components["current_weighted_event_count"] == pytest.approx(0.8)
    assert global_result.components["current_weighted_event_count"] == pytest.approx(0.8)
    assert regional.components["severity"] == pytest.approx(0.8)


def test_scope_and_region_must_be_consistent():
    with pytest.raises(ValueError, match="global scope"):
        calculate([], {}, {}, scope=GTIScope.GLOBAL, region="EUROPE")


def test_component_aggregation_matches_configured_weighted_formula():
    current_article = article(1, DAY, source_weight=0.75)
    result = calculate(
        [event(1, severity=0.8)],
        {1: current_article},
        {1: nlp_result(1, 0.6)},
    )
    expected = 100 * (
        gti_config().intensity_weight * result.components["intensity"]
        + gti_config().severity_weight * result.components["severity"]
        + gti_config().article_stress_weight * result.components["article_stress"]
        + gti_config().escalation_weight * result.components["escalation"]
    )
    assert result.score == pytest.approx(round(expected, 6))
    assert result.components["current_source_weighted_event_count"] == pytest.approx(0.75)
    assert result.components["current_weighted_event_count"] == pytest.approx(0.75)


def test_age_decay_is_monotonic_and_contribution_is_typed():
    config = gti_config(
        intensity_weight=1.0,
        severity_weight=0.0,
        article_stress_weight=0.0,
        escalation_weight=0.0,
        age_decay_half_life_days=7.0,
    )
    calculator = GTICalculator(config)
    fresh = article(1, DAY)
    aged = article(2, DAY - timedelta(days=6))
    fresh_result = calculator.calculate(
        day=DAY,
        scope=GTIScope.REGION,
        region="EUROPE",
        events=[event(1)],
        articles={1: fresh},
        nlp_results={1: nlp_result(1)},
        coverage_complete=True,
        calculated_at=AS_OF,
    )
    aged_result = calculator.calculate(
        day=DAY,
        scope=GTIScope.REGION,
        region="EUROPE",
        events=[event(2)],
        articles={2: aged},
        nlp_results={2: nlp_result(2)},
        coverage_complete=True,
        calculated_at=AS_OF,
    )
    assert (
        fresh_result.components["current_weighted_event_count"]
        > (aged_result.components["current_weighted_event_count"])
    )
    assert fresh_result.score > aged_result.score
    contributions = calculator.contributions_for(
        day=DAY,
        scope=GTIScope.REGION,
        region="EUROPE",
        events=[event(2)],
        articles={2: aged},
        nlp_results={2: nlp_result(2)},
    )
    assert contributions is not None
    assert len(contributions) == 1
    assert isinstance(contributions[0], GTIContribution)
    assert contributions[0].severity == 0.7
    assert contributions[0].stress_score == 0.6
    assert contributions[0].effective_source_weight == pytest.approx(
        contributions[0].source_weight * contributions[0].decay_factor
    )


def test_window_boundaries_include_current_and_preceding_baseline():
    current_start = DAY - timedelta(days=6)
    baseline_start = current_start - timedelta(days=28)
    current = article(1, current_start)
    baseline = article(2, baseline_start)
    result = calculate(
        [event(1), event(2)],
        {1: current, 2: baseline},
        {1: nlp_result(1)},
    )
    assert result.status is GTIStatus.OK
    assert result.components["current_source_weighted_event_count"] == pytest.approx(0.8)
    assert result.components["baseline_source_weighted_event_count"] == pytest.approx(0.8)


def test_global_aggregation_includes_events_from_multiple_regions():
    articles = {1: article(1, DAY), 2: article(2, DAY)}
    results = {1: nlp_result(1), 2: nlp_result(2)}
    events = [
        event(1, region="EUROPE", severity=0.5),
        event(2, region="ASIA", severity=0.9),
    ]
    global_result = calculate(
        events,
        articles,
        results,
        scope=GTIScope.GLOBAL,
        region=GLOBAL_REGION,
    )
    europe_result = calculate(events, articles, results)
    assert global_result.components["current_source_weighted_event_count"] == pytest.approx(1.6)
    assert europe_result.components["current_source_weighted_event_count"] == pytest.approx(0.8)


def test_no_eligible_events_are_zero_only_with_complete_coverage():
    old_article = article(1, DAY - timedelta(days=100))
    result = calculate(
        [event(1)],
        {1: old_article},
        {},
    )
    assert result.status is GTIStatus.OK
    assert result.score == 0.0


@pytest.mark.parametrize(
    "changes",
    [
        {"intensity_weight": True},
        {"current_window_days": True},
        {"baseline_window_days": 0},
        {"intensity_saturation": float("nan")},
        {"age_decay_half_life_days": 0},
        {"escalation_log_scale": -1},
        {"formula_version": " "},
        {"missing_data_policy": "assume_zero"},
    ],
)
def test_invalid_formula_configuration_is_rejected(changes):
    with pytest.raises(ValueError):
        gti_config(**changes)


def test_formula_version_and_score_bounds_are_preserved():
    config = gti_config(
        intensity_weight=0,
        severity_weight=1,
        article_stress_weight=0,
        escalation_weight=0,
        formula_version="team-candidate-v2",
    )
    result = GTICalculator(config).calculate(
        day=DAY,
        scope=GTIScope.REGION,
        region="EUROPE",
        events=[event(1, severity=1.0)],
        articles={1: article(1, DAY)},
        nlp_results={1: nlp_result(1)},
        coverage_complete=True,
        calculated_at=AS_OF,
    )
    assert result.formula_version == "team-candidate-v2"
    assert 0.0 <= result.score <= 100.0
