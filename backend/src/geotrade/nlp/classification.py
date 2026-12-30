"""Injectable event classification with an explicitly uncalibrated rule baseline."""

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

from geotrade.nlp.providers import ProviderExecutionError


class EventCategory(StrEnum):
    CONFLICT = "CONFLICT"
    MILITARY_ACTION = "MILITARY_ACTION"
    TERRORISM = "TERRORISM"
    SANCTIONS = "SANCTIONS"
    DIPLOMACY = "DIPLOMACY"
    POLITICAL_INSTABILITY = "POLITICAL_INSTABILITY"
    ELECTION = "ELECTION"
    TRADE_DISRUPTION = "TRADE_DISRUPTION"
    CYBER_ATTACK = "CYBER_ATTACK"
    ENERGY_DISRUPTION = "ENERGY_DISRUPTION"
    HUMANITARIAN_CRISIS = "HUMANITARIAN_CRISIS"


@dataclass(frozen=True)
class ClassificationDecision:
    categories: tuple[EventCategory, ...]
    severity_by_category: tuple[tuple[EventCategory, float], ...]
    confidence: float
    calibrated: bool
    model_version: str


class EventClassificationProvider(Protocol):
    """Provider contract implemented by rule-based or learned classifiers."""

    def classify(self, text: str) -> ClassificationDecision: ...


_CATEGORY_RULES: dict[EventCategory, tuple[str, ...]] = {
    EventCategory.CONFLICT: ("war", "armed conflict", "ceasefire", "battle"),
    EventCategory.MILITARY_ACTION: ("airstrike", "missile", "troops", "military operation"),
    EventCategory.TERRORISM: ("terrorist attack", "terrorism", "suicide bombing"),
    EventCategory.SANCTIONS: ("sanctions", "embargo", "asset freeze"),
    EventCategory.DIPLOMACY: ("peace talks", "diplomatic", "negotiations", "summit"),
    EventCategory.POLITICAL_INSTABILITY: ("coup", "protest", "political unrest", "martial law"),
    EventCategory.ELECTION: ("election", "presidential vote", "parliamentary vote"),
    EventCategory.TRADE_DISRUPTION: ("trade war", "tariff", "export ban", "trade blockade"),
    EventCategory.CYBER_ATTACK: ("cyberattack", "cyber attack", "ransomware", "hacking"),
    EventCategory.ENERGY_DISRUPTION: ("oil supply", "gas pipeline", "energy crisis", "oil embargo"),
    EventCategory.HUMANITARIAN_CRISIS: (
        "refugee crisis",
        "humanitarian crisis",
        "displacement",
        "famine",
    ),
}

_BASE_SEVERITY: dict[EventCategory, float] = {
    EventCategory.CONFLICT: 0.70,
    EventCategory.MILITARY_ACTION: 0.65,
    EventCategory.TERRORISM: 0.70,
    EventCategory.SANCTIONS: 0.45,
    EventCategory.DIPLOMACY: 0.25,
    EventCategory.POLITICAL_INSTABILITY: 0.50,
    EventCategory.ELECTION: 0.30,
    EventCategory.TRADE_DISRUPTION: 0.45,
    EventCategory.CYBER_ATTACK: 0.50,
    EventCategory.ENERGY_DISRUPTION: 0.55,
    EventCategory.HUMANITARIAN_CRISIS: 0.65,
}
_STRESS_TERMS = frozenset(
    {"attack", "crisis", "deadly", "escalation", "killed", "missile", "threat", "violence"}
)
RULE_CLASSIFIER_VERSION = "rule-based-nlp-v1"


def _phrase_matches(text: str, phrase: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", text, flags=re.IGNORECASE) is not None


class RuleBasedEventClassifier:
    """Transparent keyword classifier; its zero confidence is not calibration."""

    model_version = RULE_CLASSIFIER_VERSION

    def classify(self, text: str) -> ClassificationDecision:
        categories = tuple(
            category
            for category, phrases in _CATEGORY_RULES.items()
            if any(_phrase_matches(text, phrase) for phrase in phrases)
        )
        stress_hits = sum(
            token in _STRESS_TERMS for token in re.findall(r"[a-z]+", text.casefold())
        )
        severities = tuple(
            (
                category,
                min(1.0, _BASE_SEVERITY[category] + min(stress_hits, 3) * 0.05),
            )
            for category in categories
        )
        return ClassificationDecision(
            categories=categories,
            severity_by_category=severities,
            confidence=0.0,
            calibrated=False,
            model_version=f"{self.model_version};confidence=uncalibrated",
        )


class EventClassifier:
    """Validate and expose a pluggable event classifier with safe low-confidence handling."""

    def __init__(
        self,
        provider: EventClassificationProvider,
        *,
        minimum_confidence: float,
    ) -> None:
        if (
            isinstance(minimum_confidence, bool)
            or not isinstance(minimum_confidence, (int, float))
            or not math.isfinite(minimum_confidence)
            or not 0.0 <= minimum_confidence <= 1.0
        ):
            raise ValueError("minimum_confidence must be between 0 and 1")
        self.provider = provider
        self.minimum_confidence = minimum_confidence

    def classify(self, text: str) -> ClassificationDecision:
        try:
            decision = self.provider.classify(text)
        except Exception as error:
            raise ProviderExecutionError("event classifier provider failed") from error
        if not isinstance(decision, ClassificationDecision):
            raise ProviderExecutionError("event classifier returned an invalid decision")
        if (
            isinstance(decision.confidence, bool)
            or not isinstance(decision.confidence, (int, float))
            or not math.isfinite(decision.confidence)
            or not 0.0 <= decision.confidence <= 1.0
            or not isinstance(decision.calibrated, bool)
            or not isinstance(decision.model_version, str)
            or not decision.model_version.strip()
            or not isinstance(decision.categories, tuple)
            or any(not isinstance(category, EventCategory) for category in decision.categories)
            or len(set(decision.categories)) != len(decision.categories)
            or not isinstance(decision.severity_by_category, tuple)
            or any(
                not isinstance(item, tuple)
                or len(item) != 2
                or not isinstance(item[0], EventCategory)
                for item in decision.severity_by_category
            )
            or len({category for category, _ in decision.severity_by_category})
            != len(decision.severity_by_category)
            or {category for category, _ in decision.severity_by_category}
            != set(decision.categories)
            or any(
                isinstance(score, bool)
                or not isinstance(score, (int, float))
                or not math.isfinite(score)
                or not 0.0 <= score <= 1.0
                for _, score in decision.severity_by_category
            )
        ):
            raise ProviderExecutionError("event classifier returned invalid scores or version")
        return decision


def severity_map(decision: ClassificationDecision) -> Mapping[EventCategory, float]:
    """Expose immutable decision severity values as a convenient mapping."""
    return dict(decision.severity_by_category)


def base_severity(categories: tuple[EventCategory, ...]) -> float:
    return max((_BASE_SEVERITY[category] for category in categories), default=0.0)
