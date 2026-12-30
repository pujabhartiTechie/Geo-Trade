"""Validated, opt-in contextual mappings without financial recommendations."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Literal

from geotrade.domain import Event


@dataclass(frozen=True)
class ContextualAssetAssociation:
    """A descriptive association only; it is not a prediction or trade signal."""

    instrument: str
    event_type: str
    region: str | None
    association_sources: tuple[str, ...]
    contextual_only: Literal[True] = True


@dataclass(frozen=True)
class SignalMappingConfig:
    """Approved instrument allowlist and opt-in region/event associations.

    Defaults intentionally contain no mappings because the project has no
    approved region-to-asset or event-to-asset entries.
    """

    supported_instruments: tuple[str, ...] = ()
    region_to_assets: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    event_type_to_assets: Mapping[str, tuple[str, ...]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        supported = tuple(self.supported_instruments)
        if any(not isinstance(item, str) or not item.strip() for item in supported):
            raise ValueError("supported instruments must be nonblank strings")
        if len(set(supported)) != len(supported):
            raise ValueError("supported instruments must be unique")
        supported_set = set(supported)
        normalized_maps: list[Mapping[str, tuple[str, ...]]] = []
        for name, mappings in (
            ("region_to_assets", self.region_to_assets),
            ("event_type_to_assets", self.event_type_to_assets),
        ):
            normalized: dict[str, tuple[str, ...]] = {}
            for key, assets in mappings.items():
                if not isinstance(key, str) or not key.strip():
                    raise ValueError(f"{name} keys must be nonblank strings")
                asset_tuple = tuple(assets)
                if any(not isinstance(asset, str) or not asset.strip() for asset in asset_tuple):
                    raise ValueError(f"{name} values must contain nonblank instruments")
                if len(set(asset_tuple)) != len(asset_tuple):
                    raise ValueError(f"{name} entries must not contain duplicates")
                unsupported = set(asset_tuple) - supported_set
                if unsupported:
                    raise ValueError(
                        f"{name} references unsupported instruments: "
                        f"{', '.join(sorted(unsupported))}"
                    )
                normalized[key] = asset_tuple
            normalized_maps.append(MappingProxyType(normalized))
        object.__setattr__(self, "supported_instruments", supported)
        object.__setattr__(self, "region_to_assets", normalized_maps[0])
        object.__setattr__(self, "event_type_to_assets", normalized_maps[1])

    def map_event(self, event: Event) -> tuple[ContextualAssetAssociation, ...]:
        """Map only explicitly configured assets, recording why each matched."""
        sources_by_instrument: dict[str, list[str]] = {}
        if event.region is not None:
            for instrument in self.region_to_assets.get(event.region, ()):
                sources_by_instrument.setdefault(instrument, []).append("region")
        for instrument in self.event_type_to_assets.get(event.event_type, ()):
            sources_by_instrument.setdefault(instrument, []).append("event_type")
        return tuple(
            ContextualAssetAssociation(
                instrument=instrument,
                event_type=event.event_type,
                region=event.region,
                association_sources=tuple(sources_by_instrument[instrument]),
            )
            for instrument in sorted(sources_by_instrument)
        )


__all__ = ["ContextualAssetAssociation", "SignalMappingConfig"]
