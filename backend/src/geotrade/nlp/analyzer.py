"""Composable natural-language analysis with deterministic rule-based defaults."""

import re
from dataclasses import dataclass
from enum import StrEnum

from geotrade.domain import Article, Event, NLPResult
from geotrade.nlp.classification import (
    EventCategory,
    EventClassificationProvider,
    EventClassifier,
    base_severity,
    severity_map,
)
from geotrade.nlp.extraction import (
    EntityRegionExtractor,
    EntityRegionProvider,
)
from geotrade.nlp.providers import ProviderExecutionError
from geotrade.nlp.stress import (
    StressAnalysisProvider,
    StressAnalyzer,
)


class AnalysisStatus(StrEnum):
    ANALYZED = "ANALYZED"
    NO_EVENT = "NO_EVENT"
    INSUFFICIENT_TEXT = "INSUFFICIENT_TEXT"
    LOW_CONFIDENCE = "LOW_CONFIDENCE"
    PROVIDER_UNAVAILABLE = "PROVIDER_UNAVAILABLE"


@dataclass(frozen=True)
class AnalysisOutcome:
    article_id: int
    status: AnalysisStatus
    result: NLPResult | None
    events: tuple[Event, ...]
    reason: str | None = None


class NLPOrchestrator:
    """Compose independently injectable classifier, stress, and entity providers."""

    def __init__(
        self,
        *,
        classifier_provider: EventClassificationProvider | None = None,
        stress_provider: StressAnalysisProvider | None = None,
        entity_provider: EntityRegionProvider | None = None,
        minimum_tokens: int = 3,
        minimum_confidence: float = 0.0,
        require_injected_providers: bool = False,
    ) -> None:
        if minimum_tokens < 1:
            raise ValueError("minimum_tokens must be positive")
        if not 0.0 <= minimum_confidence <= 1.0:
            raise ValueError("minimum_confidence must be between 0 and 1")
        self.minimum_tokens = minimum_tokens
        self.minimum_confidence = minimum_confidence
        self.require_injected_providers = require_injected_providers
        self._provided = (
            classifier_provider is not None,
            stress_provider is not None,
            entity_provider is not None,
        )
        self.classifier = EventClassifier(
            classifier_provider,
            minimum_confidence=minimum_confidence,
        )
        self.stress_analyzer = StressAnalyzer(stress_provider)
        self.entity_extractor = EntityRegionExtractor(entity_provider)

    def analyze(self, article: Article, *, article_id: int) -> AnalysisOutcome:
        if article_id <= 0:
            raise ValueError("article_id must be a positive persisted identifier")
        if self.require_injected_providers and not all(self._provided):
            return AnalysisOutcome(
                article_id,
                AnalysisStatus.PROVIDER_UNAVAILABLE,
                None,
                (),
                "one or more required NLP providers were not supplied",
            )

        text = " ".join(part for part in (article.title, article.summary) if part).strip()
        tokens = re.findall(r"\b[\w'-]+\b", text, flags=re.UNICODE)
        if len(tokens) < self.minimum_tokens:
            return AnalysisOutcome(
                article_id,
                AnalysisStatus.INSUFFICIENT_TEXT,
                None,
                (),
                f"requires at least {self.minimum_tokens} tokens",
            )

        try:
            decision = self.classifier.classify(text)
            stress = self.stress_analyzer.analyze(text)
            extracted = self.entity_extractor.analyze(text)
        except ProviderExecutionError as error:
            return AnalysisOutcome(
                article_id,
                AnalysisStatus.PROVIDER_UNAVAILABLE,
                None,
                (),
                str(error),
            )

        classifier_version = decision.model_version
        stress_score = min(
            1.0,
            base_severity(decision.categories) + stress.score,
        )
        confidence = decision.confidence if decision.calibrated else 0.0
        model_versions = (
            f"{classifier_version};stress={stress.model_version};"
            f"entity_region={extracted.model_version}"
        )
        result = NLPResult(
            article_id=article_id,
            sentiment=stress.sentiment,
            stress_score=stress_score,
            classifier_confidence=confidence,
            model_versions=model_versions,
        )

        low_confidence = (
            bool(decision.categories)
            and self.minimum_confidence > 0.0
            and (not decision.calibrated or decision.confidence < self.minimum_confidence)
        )
        if low_confidence:
            return AnalysisOutcome(
                article_id,
                AnalysisStatus.LOW_CONFIDENCE,
                result,
                (),
                "classification did not meet the configured calibrated confidence threshold",
            )

        severities = severity_map(decision)
        events = tuple(
            Event(
                article_id=article_id,
                event_type=category.value,
                region=geography.region,
                country_code=geography.country_code,
                unresolved_reason=geography.unresolved_reason,
                entities=extracted.entities,
                severity=severities[category],
                confidence=confidence,
            )
            for category in decision.categories
            for geography in extracted.geographies
        )
        status = AnalysisStatus.ANALYZED if events else AnalysisStatus.NO_EVENT
        return AnalysisOutcome(article_id, status, result, events)


class RuleBasedAnalyzer(NLPOrchestrator):
    """Backward-compatible default analyzer backed by transparent rule providers."""

    def __init__(self, *, minimum_tokens: int = 3) -> None:
        super().__init__(minimum_tokens=minimum_tokens)


def analyze_article(article: Article, *, article_id: int) -> AnalysisOutcome:
    """Convenience entry point for the deterministic rule-based baseline."""
    return RuleBasedAnalyzer().analyze(article, article_id=article_id)


__all__ = [
    "AnalysisOutcome",
    "AnalysisStatus",
    "EventCategory",
    "NLPOrchestrator",
    "RuleBasedAnalyzer",
    "analyze_article",
]
