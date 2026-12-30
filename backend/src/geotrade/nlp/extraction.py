"""Transparent dictionary-based entity and geographic extraction."""

import re
from dataclasses import dataclass
from typing import Protocol

from geotrade.nlp.providers import ProviderExecutionError


@dataclass(frozen=True)
class GeographicResolution:
    country: str | None
    country_code: str | None
    region: str | None
    unresolved_reason: str | None = None


@dataclass(frozen=True)
class EntityRegionAnalysis:
    entities: tuple[str, ...]
    geographies: tuple[GeographicResolution, ...]
    model_version: str


class EntityRegionProvider(Protocol):
    def analyze(self, text: str) -> EntityRegionAnalysis: ...


class _DictionaryEntityRegionProvider:
    model_version = "dictionary-entity-region-v1"

    def analyze(self, text: str) -> EntityRegionAnalysis:
        return EntityRegionAnalysis(
            entities=extract_entities(text),
            geographies=resolve_geographies(text),
            model_version=self.model_version,
        )


class EntityRegionExtractor:
    """Injectable entity/geography extraction service with the dictionary default."""

    def __init__(self, provider: EntityRegionProvider | None = None) -> None:
        self.provider = (
            provider if provider is not None else _DictionaryEntityRegionProvider()
        )

    def analyze(self, text: str) -> EntityRegionAnalysis:
        try:
            result = self.provider.analyze(text)
        except Exception as error:
            raise ProviderExecutionError("entity-region provider failed") from error
        if (
            not isinstance(result, EntityRegionAnalysis)
            or not isinstance(result.model_version, str)
            or not result.model_version.strip()
            or not isinstance(result.entities, tuple)
            or any(not isinstance(entity, str) or not entity.strip() for entity in result.entities)
            or not isinstance(result.geographies, tuple)
            or not result.geographies
            or any(
                not isinstance(geography, GeographicResolution)
                or any(
                    value is not None and not isinstance(value, str)
                    for value in (
                        geography.country,
                        geography.country_code,
                        geography.region,
                        geography.unresolved_reason,
                    )
                )
                or (geography.region is None)
                == (geography.unresolved_reason is None)
                for geography in result.geographies
            )
        ):
            raise ProviderExecutionError("entity-region provider returned an invalid result")
        return result


_COUNTRIES: tuple[tuple[str, str, str, tuple[str, ...]], ...] = (
    ("United States", "US", "NORTH_AMERICA", ("united states", "u.s.", "US", "america")),
    ("Canada", "CA", "NORTH_AMERICA", ("canada",)),
    ("Mexico", "MX", "NORTH_AMERICA", ("mexico",)),
    ("United Kingdom", "GB", "EUROPE", ("united kingdom", "uk", "britain")),
    ("France", "FR", "EUROPE", ("france",)),
    ("Germany", "DE", "EUROPE", ("germany",)),
    ("Ukraine", "UA", "EUROPE", ("ukraine",)),
    ("Russia", "RU", "EUROPE", ("russia", "russian federation")),
    ("China", "CN", "ASIA", ("china", "prc")),
    ("Taiwan", "TW", "ASIA", ("taiwan",)),
    ("India", "IN", "ASIA", ("india",)),
    ("Pakistan", "PK", "ASIA", ("pakistan",)),
    ("Japan", "JP", "ASIA", ("japan",)),
    ("South Korea", "KR", "ASIA", ("south korea", "republic of korea")),
    ("Iran", "IR", "MIDDLE_EAST", ("iran",)),
    ("Iraq", "IQ", "MIDDLE_EAST", ("iraq",)),
    ("Israel", "IL", "MIDDLE_EAST", ("israel",)),
    ("Palestine", "PS", "MIDDLE_EAST", ("palestine",)),
    ("Saudi Arabia", "SA", "MIDDLE_EAST", ("saudi arabia",)),
    ("Syria", "SY", "MIDDLE_EAST", ("syria",)),
    ("Turkey", "TR", "EUROPE", ("turkey", "türkiye")),
    ("Egypt", "EG", "AFRICA", ("egypt",)),
    ("Sudan", "SD", "AFRICA", ("sudan",)),
    ("Ethiopia", "ET", "AFRICA", ("ethiopia",)),
    ("Nigeria", "NG", "AFRICA", ("nigeria",)),
    ("South Africa", "ZA", "AFRICA", ("south africa",)),
    ("Brazil", "BR", "SOUTH_AMERICA", ("brazil",)),
    ("Venezuela", "VE", "SOUTH_AMERICA", ("venezuela",)),
    ("Australia", "AU", "OCEANIA", ("australia",)),
)

_ORGANIZATIONS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("NATO", ("nato",)),
    ("United Nations", ("united nations", "un")),
    ("European Union", ("european union",)),
    ("OPEC", ("opec",)),
    ("Hamas", ("hamas",)),
    ("Hezbollah", ("hezbollah",)),
    ("Wagner Group", ("wagner group",)),
)
_TITLED_PERSON = re.compile(
    r"\b(?:President|Prime Minister|Foreign Minister|Minister|Secretary[- ]General)"
    r"\s+([A-Z][A-Za-z'-]+(?:\s+[A-Z][A-Za-z'-]+){0,2})"
)


def resolve_geographies(text: str) -> tuple[GeographicResolution, ...]:
    """Resolve dictionary-known countries; never infer geography from an actor."""
    if not text.strip():
        return (GeographicResolution(None, None, None, "empty_text"),)

    matches: list[tuple[int, GeographicResolution]] = []
    for country, code, region, aliases in _COUNTRIES:
        positions = [
            match.start()
            for alias in aliases
            for match in _find_alias_matches(text, alias)
        ]
        if positions:
            matches.append(
                (
                    min(positions),
                    GeographicResolution(country, code, region),
                )
            )

    if not matches:
        return (GeographicResolution(None, None, None, "no_geographic_reference"),)
    matches.sort(key=lambda item: item[0])
    return tuple(resolution for _, resolution in matches)


def extract_entities(text: str) -> tuple[str, ...]:
    """Return canonical dictionary matches in order of first appearance."""
    if not text.strip():
        return ()

    matches: list[tuple[int, str]] = []
    for country, _code, _region, aliases in _COUNTRIES:
        positions = [
            match.start()
            for alias in aliases
            for match in _find_alias_matches(text, alias)
        ]
        if positions:
            matches.append((min(positions), country))

    for canonical, aliases in _ORGANIZATIONS:
        positions = [
            match.start()
            for alias in aliases
            for match in _find_alias_matches(text, alias)
        ]
        if positions:
            matches.append((min(positions), canonical))

    matches.extend(
        (match.start(1), match.group(1))
        for match in _TITLED_PERSON.finditer(text)
    )
    matches.sort(key=lambda item: item[0])
    return tuple(dict.fromkeys(entity for _, entity in matches))


def _find_alias_matches(text: str, alias: str) -> tuple[re.Match[str], ...]:
    flags = 0 if alias == "US" else re.IGNORECASE
    return tuple(
        re.finditer(rf"(?<!\w){re.escape(alias)}(?!\w)", text, flags=flags)
    )
