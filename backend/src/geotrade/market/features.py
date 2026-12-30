"""Reproducible OHLC and lagged-GTI features with chronological cutoffs."""

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from types import MappingProxyType

from geotrade.domain import GTIRecord, GTIStatus, MarketObservation


@dataclass(frozen=True)
class MarketFeatureRow:
    instrument: str
    timestamp: datetime
    values: Mapping[str, float]
    feature_version: str
    schema_version: str = "market-feature-schema-v1"

    def __post_init__(self) -> None:
        if not isinstance(self.instrument, str) or not self.instrument.strip():
            raise ValueError("instrument must not be blank")
        if self.timestamp.tzinfo is None or self.timestamp.utcoffset() is None:
            raise ValueError("feature timestamp must be timezone-aware")
        if not isinstance(self.feature_version, str) or not self.feature_version.strip():
            raise ValueError("feature_version must not be blank")
        if not isinstance(self.schema_version, str) or not self.schema_version.strip():
            raise ValueError("schema_version must not be blank")
        copied = dict(self.values)
        if any(not isinstance(name, str) or not name for name in copied):
            raise ValueError("feature names must be nonblank strings")
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            for value in copied.values()
        ):
            raise ValueError("feature values must be finite numeric values")
        object.__setattr__(self, "values", MappingProxyType(copied))


@dataclass(frozen=True)
class FeatureSchema:
    """Ordered numeric feature contract bound to a model artifact."""

    feature_version: str
    schema_version: str
    feature_names: tuple[str, ...]
    feature_types: tuple[str, ...]

    def __post_init__(self) -> None:
        if (
            not isinstance(self.feature_version, str)
            or not self.feature_version.strip()
            or not isinstance(self.schema_version, str)
            or not self.schema_version.strip()
        ):
            raise ValueError("feature and schema versions must not be blank")
        if (
            not isinstance(self.feature_names, tuple)
            or not self.feature_names
            or any(not isinstance(name, str) for name in self.feature_names)
            or len(set(self.feature_names)) != len(self.feature_names)
        ):
            raise ValueError("feature names must be nonempty and unique")
        if not isinstance(self.feature_types, tuple) or any(
            not isinstance(value, str) for value in self.feature_types
        ):
            raise ValueError("feature types must be a tuple of strings")
        if len(self.feature_names) != len(self.feature_types):
            raise ValueError("each feature must declare a type")
        if any(not name.strip() for name in self.feature_names):
            raise ValueError("feature names must not be blank")
        if any(feature_type != "float64" for feature_type in self.feature_types):
            raise ValueError("only float64 features are supported")


class FeatureBuilder:
    """Build historical rows and derive their exact, ordered model schema."""

    def __init__(
        self,
        *,
        feature_version: str = "market-features-v1",
        schema_version: str = "market-feature-schema-v1",
    ) -> None:
        if not feature_version.strip() or not schema_version.strip():
            raise ValueError("feature and schema versions must not be blank")
        self.feature_version = feature_version
        self.schema_version = schema_version

    def build(
        self,
        observations: Sequence[MarketObservation],
        *,
        gti_records: Sequence[GTIRecord] = (),
        as_of: datetime | None = None,
    ) -> tuple[MarketFeatureRow, ...]:
        """Build rows with an explicit feature and schema version."""
        rows = build_market_features(
            observations,
            gti_records=gti_records,
            feature_version=self.feature_version,
            as_of=as_of,
        )
        return tuple(
            MarketFeatureRow(
                instrument=row.instrument,
                timestamp=row.timestamp,
                values=row.values,
                feature_version=row.feature_version,
                schema_version=self.schema_version,
            )
            for row in rows
        )

    @staticmethod
    def schema_for(rows: Sequence[MarketFeatureRow]) -> FeatureSchema:
        """Derive one schema, rejecting rows whose fields are inconsistent."""
        if not rows:
            raise ValueError("at least one feature row is required to derive schema")
        first = rows[0]
        names = tuple(first.values)
        if not names:
            raise ValueError("feature rows must contain at least one feature")
        expected = (
            first.feature_version,
            first.schema_version,
            names,
        )
        if any(
            (
                row.feature_version,
                row.schema_version,
                tuple(row.values),
            )
            != expected
            for row in rows
        ):
            raise ValueError("feature rows do not share one ordered schema")
        return FeatureSchema(
            feature_version=first.feature_version,
            schema_version=first.schema_version,
            feature_names=names,
            feature_types=("float64",) * len(names),
        )


def _period_return(current: MarketObservation, previous: MarketObservation | None) -> float | None:
    if current.period_return is not None:
        return current.period_return
    if previous is None:
        return None
    if previous.close <= 0.0 or current.close <= 0.0:
        raise ValueError("period_return is required to derive returns from non-positive prices")
    return current.close / previous.close - 1.0


def _compound_return(returns: Sequence[float]) -> float:
    return math.prod(1.0 + value for value in returns) - 1.0


def _sample_stddev(values: Sequence[float]) -> float:
    if len(values) < 2:
        raise ValueError("at least two returns are required for realized volatility")
    mean = math.fsum(values) / len(values)
    variance = math.fsum((value - mean) ** 2 for value in values) / (len(values) - 1)
    return math.sqrt(variance)


def _region_key(region: str) -> str:
    sanitized = re.sub(r"[^a-z0-9]+", "_", region.casefold()).strip("_")
    if not sanitized:
        raise ValueError("GTI region cannot be converted to a feature key")
    return sanitized


def _lagged_gti_features(
    records: Sequence[GTIRecord],
    *,
    timestamp: datetime,
) -> dict[str, float]:
    cutoff = timestamp.astimezone(UTC)
    eligible = [
        record
        for record in records
        if record.day < cutoff.date() and record.calculated_at <= cutoff
    ]
    by_region: dict[str, list[GTIRecord]] = {}
    for record in eligible:
        by_region.setdefault(record.region, []).append(record)

    features: dict[str, float] = {}
    feature_regions: dict[str, str] = {}
    for region, regional_records in sorted(by_region.items()):
        ordered = sorted(
            regional_records,
            key=lambda record: (record.day, record.calculated_at, record.formula_version),
        )
        latest = ordered[-1]
        if latest.status is not GTIStatus.OK or latest.score is None:
            continue
        key = _region_key(region)
        prior_region = feature_regions.get(key)
        if prior_region is not None and prior_region != region:
            raise ValueError(f"GTI regions {prior_region!r} and {region!r} share a feature key")
        feature_regions[key] = region
        features[f"gti_{key}_score"] = float(latest.score)
        previous = next(
            (
                record
                for record in reversed(ordered[:-1])
                if record.day < latest.day
                and record.status is GTIStatus.OK
                and record.score is not None
            ),
            None,
        )
        if previous is not None and previous.score is not None:
            features[f"gti_{key}_change_1d"] = float(latest.score - previous.score)
    return features


def build_market_features(
    observations: Sequence[MarketObservation],
    *,
    gti_records: Sequence[GTIRecord] = (),
    feature_version: str = "market-features-v1",
    as_of: datetime | None = None,
) -> tuple[MarketFeatureRow, ...]:
    """Build past-only features; the first 20 returns are a warm-up period.

    Returns are non-annualized, compounded over the stated periods. Volatility is
    the sample standard deviation of periodic returns, also non-annualized.
    """
    if not feature_version.strip():
        raise ValueError("feature_version must not be blank")
    if as_of is not None and (as_of.tzinfo is None or as_of.utcoffset() is None):
        raise ValueError("as_of must be timezone-aware")
    cutoff = as_of.astimezone(UTC) if as_of is not None else None

    grouped: dict[str, list[MarketObservation]] = {}
    for observation in observations:
        timestamp = observation.timestamp.astimezone(UTC)
        if cutoff is not None and timestamp > cutoff:
            continue
        grouped.setdefault(observation.instrument, []).append(observation)

    output: list[MarketFeatureRow] = []
    for instrument in sorted(grouped):
        history = sorted(grouped[instrument], key=lambda item: item.timestamp)
        timestamps = [item.timestamp.astimezone(UTC) for item in history]
        if len(set(timestamps)) != len(timestamps):
            raise ValueError(f"duplicate observation timestamp for instrument {instrument}")

        returns: list[float | None] = []
        for index, observation in enumerate(history):
            value = _period_return(observation, history[index - 1] if index else None)
            if value is not None and not math.isfinite(value):
                raise ValueError("period returns must be finite")
            returns.append(value)

        for index, observation in enumerate(history):
            trailing_returns = returns[index - 19 : index + 1]
            if index < 20 or any(value is None for value in trailing_returns):
                continue
            trailing = [value for value in trailing_returns if value is not None]
            values: dict[str, float] = {}
            for periods in (1, 5, 20):
                period_returns = returns[index - periods + 1 : index + 1]
                values[f"return_{periods}"] = _compound_return(
                    [value for value in period_returns if value is not None]
                )
            for periods in (5, 20):
                values[f"realized_volatility_{periods}"] = _sample_stddev(trailing[-periods:])

            denominator = max(abs(observation.close), 1e-12)
            if observation.high is not None and observation.low is not None:
                if observation.high < observation.low:
                    raise ValueError("high must be greater than or equal to low")
                values["ohlc_range"] = (observation.high - observation.low) / denominator
            if observation.open is not None:
                values["ohlc_body"] = (observation.close - observation.open) / max(
                    abs(observation.open), 1e-12
                )
            values.update(
                _lagged_gti_features(
                    gti_records,
                    timestamp=observation.timestamp,
                )
            )
            output.append(
                MarketFeatureRow(
                    instrument=instrument,
                    timestamp=observation.timestamp.astimezone(UTC),
                    values=values,
                    feature_version=feature_version,
                )
            )
    return tuple(sorted(output, key=lambda row: (row.timestamp, row.instrument)))
