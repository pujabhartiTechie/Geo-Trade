"""Injectable sentiment and geopolitical-stress analysis."""

import math
import re
from dataclasses import dataclass
from typing import Protocol

from geotrade.domain import Sentiment
from geotrade.nlp.classification import _STRESS_TERMS
from geotrade.nlp.providers import ProviderExecutionError

_POSITIVE_WORDS = frozenset(
    {"agreement", "calm", "cooperation", "peace", "progress", "relief", "success"}
)
_NEGATIVE_WORDS = frozenset(
    {"attack", "crisis", "deadly", "escalation", "killed", "threat", "violence", "war"}
)


@dataclass(frozen=True)
class StressAssessment:
    sentiment: Sentiment
    score: float
    model_version: str
    calibrated: bool = False


class StressAnalysisProvider(Protocol):
    def analyze(self, text: str) -> StressAssessment: ...


def analyze_rule_based_stress(text: str) -> StressAssessment:
    tokens = re.findall(r"[a-z]+", text.casefold())
    positive = sum(token in _POSITIVE_WORDS for token in tokens)
    negative = sum(token in _NEGATIVE_WORDS for token in tokens)
    sentiment = (
        Sentiment.POSITIVE
        if positive > negative
        else Sentiment.NEGATIVE
        if negative > positive
        else Sentiment.NEUTRAL
    )
    score = min(1.0, min(sum(token in _STRESS_TERMS for token in tokens), 5) * 0.04)
    return StressAssessment(
        sentiment=sentiment,
        score=score,
        model_version="rule-based-stress-v1;confidence=uncalibrated",
    )


class StressAnalyzer:
    """Run a pluggable stress provider and validate its output."""

    def __init__(self, provider: StressAnalysisProvider | None = None) -> None:
        self.provider = provider if provider is not None else _RuleBasedStressProvider()

    def analyze(self, text: str) -> StressAssessment:
        try:
            assessment = self.provider.analyze(text)
        except Exception as error:
            raise ProviderExecutionError("stress analyzer provider failed") from error
        if (
            not isinstance(assessment, StressAssessment)
            or isinstance(assessment.score, bool)
            or not isinstance(assessment.score, (int, float))
            or not math.isfinite(assessment.score)
            or not 0.0 <= assessment.score <= 1.0
            or not isinstance(assessment.sentiment, Sentiment)
            or not isinstance(assessment.model_version, str)
            or not assessment.model_version.strip()
            or not isinstance(assessment.calibrated, bool)
        ):
            raise ProviderExecutionError("stress analyzer returned an invalid assessment")
        return assessment


class _RuleBasedStressProvider:
    def analyze(self, text: str) -> StressAssessment:
        return analyze_rule_based_stress(text)
