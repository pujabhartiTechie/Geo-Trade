"""Persistence-independent projections used by dashboard services."""

from datetime import date
from typing import Annotated

from pydantic import Field

from geotrade.domain import (
    DomainRecord,
    GTIRecord,
    JobRun,
    MarketObservation,
    Prediction,
    Text,
    UnitScore,
    UtcDatetime,
)


class EventReadModel(DomainRecord):
    event_id: Annotated[int, Field(gt=0)]
    event_type: Text
    title: Text
    summary: str | None
    region: str | None
    country_code: str | None
    occurred_at: UtcDatetime | None
    severity: UnitScore


class AssetMappingReadModel(DomainRecord):
    region: Text
    instrument: Text
    asset_class: str | None
    display_name: str | None


class DashboardSnapshot(DomainRecord):
    generated_at: UtcDatetime
    data_as_of: UtcDatetime | None
    events: tuple[EventReadModel, ...] = ()
    gti_records: tuple[GTIRecord, ...] = ()
    market_observations: tuple[MarketObservation, ...] = ()
    predictions: tuple[Prediction, ...] = ()
    asset_mappings: tuple[AssetMappingReadModel, ...] = ()
    job_runs: tuple[JobRun, ...] = ()

    @property
    def no_data(self) -> bool:
        return not any(
            (
                self.events,
                self.gti_records,
                self.market_observations,
                self.predictions,
                self.asset_mappings,
            )
        )


class PredictionQuery(DomainRecord):
    instrument: Text | None = None
    region: Text | None = None
    horizon: Text | None = None
    limit: Annotated[int, Field(ge=1, le=100)] = 20
    offset: Annotated[int, Field(ge=0)] = 0


class EventQuery(DomainRecord):
    region: Text | None = None
    category: Text | None = None
    from_time: UtcDatetime | None = None
    to_time: UtcDatetime | None = None
    limit: Annotated[int, Field(ge=1, le=100)] = 20
    offset: Annotated[int, Field(ge=0)] = 0


class GTIQuery(DomainRecord):
    region: Text | None = None
    from_day: date | None = None
    to_day: date | None = None
    limit: Annotated[int, Field(ge=1, le=100)] = 20
    offset: Annotated[int, Field(ge=0)] = 0
