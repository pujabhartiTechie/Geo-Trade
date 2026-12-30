"""Deterministic, configurable GTI candidate formula.

The default weights and windows are initial assumptions, not externally
approved project requirements. GTI describes reported geopolitical tension;
it is not a measure of truth and does not predict war.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta

from geotrade.domain import (
    GLOBAL_REGION,
    Article,
    Event,
    GTIRecord,
    GTIScope,
    GTIStatus,
    NLPResult,
)


@dataclass(frozen=True)
class GTIConfig:
    """Initial configurable candidate parameters, subject to team approval."""

    intensity_weight: float = 0.35
    severity_weight: float = 0.30
    article_stress_weight: float = 0.20
    escalation_weight: float = 0.15
    current_window_days: int = 7
    baseline_window_days: int = 28
    intensity_saturation: float = 20.0
    escalation_pseudocount: float = 0.5
    age_decay_half_life_days: float = 14.0
    escalation_log_scale: float = 16.0
    formula_version: str = "gti-v1-candidate"

    def __post_init__(self) -> None:
        weights = (
            self.intensity_weight,
            self.severity_weight,
            self.article_stress_weight,
            self.escalation_weight,
        )
        if any(
            isinstance(weight, bool)
            or not isinstance(weight, (int, float))
            or not math.isfinite(weight)
            or weight < 0.0
            for weight in weights
        ):
            raise ValueError("GTI weights must be finite nonnegative numbers")
        if not math.isclose(math.fsum(weights), 1.0, abs_tol=1e-9):
            raise ValueError("GTI component weights must sum to 1")
        windows = (self.current_window_days, self.baseline_window_days)
        if any(type(window) is not int or window < 1 for window in windows):
            raise ValueError("GTI window lengths must be positive integers")
        positive_values = (
            ("intensity_saturation", self.intensity_saturation),
            ("escalation_pseudocount", self.escalation_pseudocount),
            ("age_decay_half_life_days", self.age_decay_half_life_days),
            ("escalation_log_scale", self.escalation_log_scale),
        )
        for name, value in positive_values:
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value <= 0.0
            ):
                raise ValueError(f"{name} must be finite and positive")
        if not isinstance(self.formula_version, str) or not self.formula_version.strip():
            raise ValueError("formula_version must be a nonblank string")


@dataclass(frozen=True)
class GTIContribution:
    """Auditable event contribution before component aggregation.

    ``effective_source_weight`` is source reliability multiplied by the age
    decay factor. Event confidence is intentionally excluded because the
    existing rule-based classifier does not provide calibrated confidence.
    """

    article_id: int
    event_type: str
    region: str | None
    event_day: date
    age_days: int
    source_weight: float
    decay_factor: float
    effective_source_weight: float
    severity: float
    stress_score: float | None


class GTICalculator:
    """Calculate regional or global GTI from existing domain records."""

    def __init__(self, config: GTIConfig | None = None) -> None:
        self.config = config if config is not None else GTIConfig()

    def calculate(
        self,
        *,
        day: date,
        scope: GTIScope,
        region: str,
        events: Sequence[Event],
        articles: Mapping[int, Article],
        nlp_results: Mapping[int, NLPResult],
        coverage_complete: bool,
        calculated_at: datetime,
    ) -> GTIRecord:
        try:
            scope = GTIScope(scope)
        except ValueError as error:
            raise ValueError(f"unsupported GTI scope: {scope}") from error
        if scope is GTIScope.GLOBAL and region != GLOBAL_REGION:
            raise ValueError(f"global scope must use region {GLOBAL_REGION}")
        if scope is GTIScope.REGION and region == GLOBAL_REGION:
            raise ValueError(f"regional scope cannot use region {GLOBAL_REGION}")
        if not isinstance(region, str) or not region.strip():
            raise ValueError("region must be a nonblank string")
        if not isinstance(day, date) or isinstance(day, datetime):
            raise ValueError("day must be a date")
        if calculated_at.tzinfo is None or calculated_at.utcoffset() is None:
            raise ValueError("calculated_at must be timezone-aware")
        if not isinstance(coverage_complete, bool):
            raise ValueError("coverage_complete must be a boolean")
        if not coverage_complete:
            return self._no_data(day, scope, region, calculated_at)

        current_start = day - timedelta(days=self.config.current_window_days - 1)
        baseline_start = current_start - timedelta(days=self.config.baseline_window_days)
        contributions = self.contributions_for(
            day=day,
            scope=scope,
            region=region,
            events=events,
            articles=articles,
            nlp_results=nlp_results,
        )
        if contributions is None:
            return self._no_data(day, scope, region, calculated_at)

        components = self._aggregate(contributions, current_start, baseline_start, day)
        if components is None:
            return self._no_data(day, scope, region, calculated_at)
        raw_score = 100.0 * math.fsum(
            components[name]
            for name in (
                "intensity_contribution",
                "severity_contribution",
                "article_stress_contribution",
                "escalation_contribution",
            )
        )
        score = round(min(100.0, max(0.0, raw_score)), 6)
        return GTIRecord(
            day=day,
            scope=scope,
            region=region,
            status=GTIStatus.OK,
            score=score,
            components=components,
            formula_version=self.config.formula_version,
            calculated_at=calculated_at.astimezone(UTC),
        )

    def contributions_for(
        self,
        *,
        day: date,
        scope: GTIScope,
        region: str,
        events: Sequence[Event],
        articles: Mapping[int, Article],
        nlp_results: Mapping[int, NLPResult],
    ) -> tuple[GTIContribution, ...] | None:
        """Return the auditable, age-decayed event contributions for a window.

        ``None`` indicates incomplete required inputs. Events outside the
        current-plus-baseline window are excluded; regional unresolved events
        make the regional contribution set incomplete.
        """
        try:
            scope = GTIScope(scope)
        except ValueError as error:
            raise ValueError(f"unsupported GTI scope: {scope}") from error
        if scope is GTIScope.GLOBAL and region != GLOBAL_REGION:
            raise ValueError(f"global scope must use region {GLOBAL_REGION}")
        if scope is GTIScope.REGION and (
            not isinstance(region, str) or not region.strip() or region == GLOBAL_REGION
        ):
            raise ValueError("regional scope requires a nonblank non-global region")
        if not isinstance(day, date) or isinstance(day, datetime):
            raise ValueError("day must be a date")
        current_start = day - timedelta(days=self.config.current_window_days - 1)
        baseline_start = current_start - timedelta(days=self.config.baseline_window_days)
        deduplicated = self._select_events(
            day=day,
            baseline_start=baseline_start,
            scope=scope,
            region=region,
            events=events,
            articles=articles,
        )
        if deduplicated is None:
            return None
        return self._build_contributions(
            day=day,
            events=deduplicated,
            articles=articles,
            nlp_results=nlp_results,
            require_current_stress=True,
        )

    def _select_events(
        self,
        *,
        day: date,
        baseline_start: date,
        scope: GTIScope,
        region: str,
        events: Sequence[Event],
        articles: Mapping[int, Article],
    ) -> dict[tuple[int, str, str | None], Event] | None:
        deduplicated: dict[tuple[int, str, str | None], Event] = {}
        for event in events:
            article = articles.get(event.article_id)
            if article is None:
                return None
            event_day = article.published_at.astimezone(UTC).date()
            if event_day < baseline_start or event_day > day:
                continue
            if scope is GTIScope.REGION:
                if event.region is None:
                    return None
                if event.region != region:
                    continue
            key = (
                event.article_id,
                event.event_type,
                event.region if scope is GTIScope.REGION else None,
            )
            prior = deduplicated.get(key)
            if prior is None or event.severity > prior.severity:
                deduplicated[key] = event
        return deduplicated

    def _build_contributions(
        self,
        *,
        day: date,
        events: Mapping[tuple[int, str, str | None], Event],
        articles: Mapping[int, Article],
        nlp_results: Mapping[int, NLPResult],
        require_current_stress: bool,
    ) -> tuple[GTIContribution, ...] | None:
        contributions: list[GTIContribution] = []
        for event in events.values():
            article = articles[event.article_id]
            event_day = article.published_at.astimezone(UTC).date()
            age_days = (day - event_day).days
            decay = math.exp(
                -math.log(2.0) * age_days / self.config.age_decay_half_life_days
            )
            nlp_result = nlp_results.get(event.article_id)
            if nlp_result is not None and nlp_result.article_id != event.article_id:
                return None
            if require_current_stress and age_days < self.config.current_window_days:
                if nlp_result is None:
                    return None
                stress_score: float | None = nlp_result.stress_score
            else:
                stress_score = (
                    nlp_result.stress_score if nlp_result is not None else None
                )
            contributions.append(
                GTIContribution(
                    article_id=event.article_id,
                    event_type=event.event_type,
                    region=event.region,
                    event_day=event_day,
                    age_days=age_days,
                    source_weight=article.source_weight,
                    decay_factor=decay,
                    effective_source_weight=article.source_weight * decay,
                    severity=event.severity,
                    stress_score=stress_score,
                )
            )
        return tuple(contributions)

    def _aggregate(
        self,
        contributions: tuple[GTIContribution, ...],
        current_start: date,
        baseline_start: date,
        day: date,
    ) -> dict[str, float] | None:
        current = [
            item for item in contributions if current_start <= item.event_day <= day
        ]
        baseline = [
            item for item in contributions if baseline_start <= item.event_day < current_start
        ]
        current_count = math.fsum(item.effective_source_weight for item in current)
        baseline_count = math.fsum(item.effective_source_weight for item in baseline)
        current_source_count = math.fsum(item.source_weight for item in current)
        baseline_source_count = math.fsum(item.source_weight for item in baseline)
        if current and current_count == 0.0:
            return None
        intensity = min(
            1.0,
            math.log1p(current_count) / math.log1p(self.config.intensity_saturation),
        )
        severity_weight = current_count
        severity = (
            math.fsum(
                item.effective_source_weight * item.severity for item in current
            )
            / severity_weight
            if severity_weight
            else 0.0
        )

        unique_articles: dict[int, GTIContribution] = {}
        for contribution in current:
            previous = unique_articles.get(contribution.article_id)
            if (
                previous is None
                or contribution.effective_source_weight
                > previous.effective_source_weight
            ):
                unique_articles[contribution.article_id] = contribution
        if any(item.stress_score is None for item in unique_articles.values()):
            return None
        article_weight = math.fsum(
            item.effective_source_weight for item in unique_articles.values()
        )
        stress = (
            math.fsum(
                item.effective_source_weight * item.stress_score
                for item in unique_articles.values()
                if item.stress_score is not None
            )
            / article_weight
            if article_weight
            else 0.0
        )

        if current_count == 0.0:
            escalation = 0.0
        else:
            baseline_daily_average = baseline_count / self.config.baseline_window_days
            ratio = (current_count + self.config.escalation_pseudocount) / (
                baseline_daily_average + self.config.escalation_pseudocount
            )
            escalation = max(
                0.0,
                min(
                    1.0,
                    0.5
                    + math.log(ratio) / math.log(self.config.escalation_log_scale),
                ),
            )
        values = {
            "intensity": intensity,
            "severity": severity,
            "article_stress": stress,
            "escalation": escalation,
            "current_weighted_event_count": current_count,
            "baseline_weighted_event_count": baseline_count,
            "current_source_weighted_event_count": current_source_count,
            "baseline_source_weighted_event_count": baseline_source_count,
            "intensity_contribution": self.config.intensity_weight * intensity,
            "severity_contribution": self.config.severity_weight * severity,
            "article_stress_contribution": self.config.article_stress_weight * stress,
            "escalation_contribution": self.config.escalation_weight * escalation,
        }
        if any(not math.isfinite(value) for value in values.values()):
            return None
        return values

    def _no_data(
        self,
        day: date,
        scope: GTIScope,
        region: str,
        calculated_at: datetime,
    ) -> GTIRecord:
        return GTIRecord(
            day=day,
            scope=scope,
            region=region,
            status=GTIStatus.NO_DATA,
            score=None,
            components={},
            formula_version=self.config.formula_version,
            calculated_at=calculated_at.astimezone(UTC),
        )
