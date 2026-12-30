from datetime import UTC, datetime

import pytest

from geotrade.domain import Article
from geotrade.nlp import AnalysisStatus, RuleBasedAnalyzer


def make_article(title: str, summary: str = "") -> Article:
    return Article(
        title=title,
        summary=summary,
        source="test",
        source_weight=0.8,
        published_at=datetime(2026, 1, 5, tzinfo=UTC),
        url="https://example.test/story",
        language="en",
        content_hash="story-hash",
    )


def rule_analyzer() -> RuleBasedAnalyzer:
    return RuleBasedAnalyzer(minimum_tokens=3, minimum_confidence=0.0)


def test_multiple_event_categories_emit_compatible_records():
    article = make_article(
        "Sanctions and missile attack",
        "Ukraine reports a missile attack after new sanctions were announced.",
    )
    result = rule_analyzer().analyze(article, article_id=12)

    assert result.status is AnalysisStatus.ANALYZED
    assert result.result is not None
    assert result.result.article_id == 12
    assert result.result.model_versions.startswith("rule-based-nlp-v1")
    assert result.result.classifier_confidence == 0.0
    assert {event.event_type for event in result.events} == {"SANCTIONS", "MILITARY_ACTION"}
    assert all(event.article_id == 12 and event.confidence == 0.0 for event in result.events)
    assert all(event.country_code == "UA" for event in result.events)


def test_empty_or_short_text_is_explicitly_insufficient():
    outcome = rule_analyzer().analyze(make_article("War"), article_id=1)
    assert outcome.status is AnalysisStatus.INSUFFICIENT_TEXT
    assert outcome.result is None
    assert outcome.reason


def test_sufficient_non_event_text_returns_nlp_result_without_events():
    outcome = rule_analyzer().analyze(
        make_article("A quiet and ordinary Tuesday in the city"), article_id=5
    )
    assert outcome.status is AnalysisStatus.NO_EVENT
    assert outcome.result is not None
    assert outcome.events == ()


def test_sentiment_is_deterministic():
    article = make_article("Peace agreement brings progress and cooperation")
    outcome = rule_analyzer().analyze(article, article_id=2)
    assert outcome.result is not None
    assert outcome.result.sentiment == "POSITIVE"


def test_article_id_must_be_positive():
    with pytest.raises(ValueError, match="positive"):
        rule_analyzer().analyze(make_article("Enough words for a story"), article_id=0)
