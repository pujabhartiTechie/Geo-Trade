from geotrade.nlp.extraction import extract_entities, resolve_geographies


def test_geography_resolves_country_code_and_region():
    result = resolve_geographies("Diplomats met in Ukraine.")
    assert [(item.country_code, item.region) for item in result] == [("UA", "EUROPE")]


def test_multiple_countries_are_returned_in_text_order():
    result = resolve_geographies("Talks involved China and the United States.")
    assert [item.country_code for item in result] == ["CN", "US"]


def test_unknown_geography_is_explicitly_unresolved():
    result = resolve_geographies("Talks continued between the two delegations.")
    assert result[0].region is None
    assert result[0].unresolved_reason == "no_geographic_reference"


def test_common_us_pronoun_is_not_resolved_as_a_country():
    result = resolve_geographies("Diplomats said the agreement benefits all of us.")
    assert result[0].unresolved_reason == "no_geographic_reference"
    assert "United States" not in extract_entities("The agreement benefits all of us.")


def test_uppercase_us_abbreviation_resolves_without_matching_lowercase_pronoun():
    result = resolve_geographies("US officials met with European diplomats.")
    assert result[0].country_code == "US"


def test_entities_are_canonical_and_deduplicated():
    assert extract_entities("NATO met NATO officials in Ukraine.") == ("NATO", "Ukraine")


def test_title_rule_extracts_named_person():
    assert extract_entities("President Joe Biden met NATO officials.") == (
        "Joe Biden",
        "NATO",
    )


def test_empty_text_has_no_entities():
    assert extract_entities("  ") == ()
