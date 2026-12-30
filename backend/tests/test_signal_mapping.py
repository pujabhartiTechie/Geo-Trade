import pytest

from geotrade.domain import Event, RegionAssetMapping
from geotrade.signals import SignalMappingConfig


def event(*, region="EUROPE", event_type="CONFLICT"):
    return Event(
        article_id=1,
        event_type=event_type,
        region=region,
        unresolved_reason=None if region else "unresolved",
        severity=0.7,
        confidence=0.0,
    )


def test_empty_mapping_configuration_produces_no_contextual_association():
    assert SignalMappingConfig().map_event(event()) == ()


def test_explicit_mappings_are_contextual_and_explain_each_match():
    config = SignalMappingConfig(
        supported_instruments=("GOLD", "OIL"),
        region_to_assets={"EUROPE": ("GOLD",)},
        event_type_to_assets={"CONFLICT": ("GOLD", "OIL")},
    )
    result = config.map_event(event())
    assert [item.instrument for item in result] == ["GOLD", "OIL"]
    assert result[0].association_sources == ("region", "event_type")
    assert result[1].association_sources == ("event_type",)
    assert all(item.contextual_only is True for item in result)
    assert not hasattr(result[0], "recommendation")


def test_event_mapping_can_apply_without_resolved_geography():
    config = SignalMappingConfig(
        supported_instruments=("GOLD",),
        event_type_to_assets={"CONFLICT": ("GOLD",)},
    )
    result = config.map_event(event(region=None))
    assert len(result) == 1
    assert result[0].region is None
    assert result[0].association_sources == ("event_type",)


def test_mapping_rejects_instruments_outside_explicit_allowlist():
    with pytest.raises(ValueError, match="unsupported instruments"):
        SignalMappingConfig(
            supported_instruments=("GOLD",),
            region_to_assets={"EUROPE": ("SILVER",)},
        )


def test_mapping_config_is_immutable_after_validation():
    config = SignalMappingConfig(
        supported_instruments=("GOLD",),
        region_to_assets={"EUROPE": ("GOLD",)},
    )
    with pytest.raises(TypeError):
        config.region_to_assets["ASIA"] = ("GOLD",)


def test_mapping_can_be_built_from_shared_region_asset_records():
    config = SignalMappingConfig.from_region_asset_mappings(
        [
            RegionAssetMapping(region="EUROPE", instrument="GOLD", asset_class="COMMODITY"),
            RegionAssetMapping(region="EUROPE", instrument="OIL", asset_class="COMMODITY"),
        ],
        supported_instruments=("GOLD", "OIL"),
    )
    associations = config.map_event(event())
    assert [association.instrument for association in associations] == ["GOLD", "OIL"]
    assert all(association.association_sources == ("region",) for association in associations)
