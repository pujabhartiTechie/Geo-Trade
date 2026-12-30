from datetime import UTC, datetime

import pytest

from geotrade.domain import Article, Sentiment
from geotrade.nlp.analyzer import AnalysisStatus, NLPOrchestrator
from geotrade.nlp.classification import ClassificationDecision, EventCategory
from geotrade.nlp.extraction import EntityRegionAnalysis, GeographicResolution
from geotrade.nlp.stress import StressAssessment


def _article(text: str = "Sanctions increase tensions in Europe") -> Article:
    return Article(
        title=text,
        source="test",
        source_weight=0.7,
        published_at=datetime(2026, 1, 1, tzinfo=UTC),
        url="https://example.test/nlp",
        language="en",
        content_hash="test-content",
    )


def _fallback_orchestrator(
    *,
    classifier_provider=None,
    stress_provider=None,
    entity_provider=None,
    minimum_confidence: float = 0.0,
) -> NLPOrchestrator:
    return NLPOrchestrator(
        classifier_provider=classifier_provider,
        stress_provider=stress_provider,
        entity_provider=entity_provider,
        minimum_tokens=3,
        minimum_confidence=minimum_confidence,
        require_injected_providers=False,
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Peace agreement brings cooperation and progress", Sentiment.POSITIVE),
        ("Deadly attack brings violence and crisis", Sentiment.NEGATIVE),
        ("Officials meet during ordinary talks today", Sentiment.NEUTRAL),
    ],
)
def test_sentiment_supports_positive_negative_and_neutral(text, expected):
    result = _fallback_orchestrator().analyze(_article(text), article_id=8)
    assert result.result is not None
    assert result.result.sentiment is expected


class _LowConfidenceClassifier:
    def classify(self, _text: str) -> ClassificationDecision:
        return ClassificationDecision(
            categories=(EventCategory.SANCTIONS,),
            severity_by_category=((EventCategory.SANCTIONS, 0.45),),
            confidence=0.2,
            calibrated=True,
            model_version="test-classifier-v2",
        )


def test_low_confidence_classification_returns_no_events():
    result = _fallback_orchestrator(
        classifier_provider=_LowConfidenceClassifier(),
        minimum_confidence=0.5,
    ).analyze(_article(), article_id=9)
    assert result.status is AnalysisStatus.LOW_CONFIDENCE
    assert result.result is not None
    assert result.result.classifier_confidence == pytest.approx(0.2)
    assert result.events == ()


def test_unresolved_geography_reason_is_preserved_on_emitted_event():
    result = _fallback_orchestrator().analyze(
        _article("Sanctions target financial institutions"),
        article_id=10,
    )
    assert result.events
    assert result.events[0].region is None
    assert result.events[0].unresolved_reason == "no_geographic_reference"


class _InjectedClassifier:
    def classify(self, _text: str) -> ClassificationDecision:
        return ClassificationDecision(
            categories=(EventCategory.ELECTION,),
            severity_by_category=((EventCategory.ELECTION, 0.3),),
            confidence=0.91,
            calibrated=True,
            model_version="fake-events-v3",
        )


class _InjectedStress:
    def analyze(self, _text: str) -> StressAssessment:
        return StressAssessment(
            sentiment=Sentiment.NEGATIVE,
            score=0.4,
            model_version="fake-stress-v2",
            calibrated=True,
        )


class _InjectedEntities:
    def analyze(self, _text: str) -> EntityRegionAnalysis:
        return EntityRegionAnalysis(
            entities=("Test Organization",),
            geographies=(GeographicResolution("Testland", "ZZ", "TEST_REGION"),),
            model_version="fake-entities-v5",
        )


def test_nlp_providers_are_independently_injectable_and_versions_are_reported():
    result = NLPOrchestrator(
        minimum_tokens=3,
        minimum_confidence=0.0,
        classifier_provider=_InjectedClassifier(),
        stress_provider=_InjectedStress(),
        entity_provider=_InjectedEntities(),
    ).analyze(_article(), article_id=11)

    assert result.result is not None
    assert result.result.sentiment is Sentiment.NEGATIVE
    assert result.result.classifier_confidence == pytest.approx(0.91)
    assert "fake-events-v3" in result.result.model_versions
    assert "fake-stress-v2" in result.result.model_versions
    assert "fake-entities-v5" in result.result.model_versions
    assert result.events[0].entities == ("Test Organization",)
    assert result.events[0].country_code == "ZZ"


def test_missing_required_provider_returns_explicit_unavailable_status():
    outcome = NLPOrchestrator(
        minimum_tokens=3,
        minimum_confidence=0.0,
    ).analyze(
        _article(),
        article_id=12,
    )
    assert outcome.status is AnalysisStatus.PROVIDER_UNAVAILABLE
    assert outcome.result is None


class _FailingStress:
    def analyze(self, _text: str) -> StressAssessment:
        raise RuntimeError("provider offline")


def test_failed_provider_is_reported_without_rule_fallback():
    outcome = _fallback_orchestrator(stress_provider=_FailingStress()).analyze(
        _article(),
        article_id=13,
    )
    assert outcome.status is AnalysisStatus.PROVIDER_UNAVAILABLE
    assert outcome.events == ()
    assert "stress analyzer provider failed" in (outcome.reason or "")
