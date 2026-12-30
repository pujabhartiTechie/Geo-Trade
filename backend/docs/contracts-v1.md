# GeoTrade shared contracts, version 1

This is the draft contract baseline for the Dev1 contracts PR. The JSON
OpenAPI document at `contracts/openapi-v1.json` is the dashboard API contract.
Pipeline domain records live in `geotrade.domain`; response-only schemas live in
`geotrade.api_contracts`. Do not use database row classes as either contract.

## Shared rules

- Timestamps are timezone-aware and normalized to UTC. Naive datetimes are
  invalid. Calendar days such as `GTIRecord.day` are dates, not timestamps.
- `null` means a value is unknown, unavailable, or not applicable. It never
  means zero. `0` is a real numeric value. A missing collection is represented
  by an empty array, not `null`.
- Optional text is `null` when unavailable; required text is non-empty after
  whitespace trimming. Unknown provider/model-specific values are not
  represented by invented defaults.
- Dashboard APIs return persisted or cached data only. An absent prediction or
  GTI record is represented by an empty collection or `null` where the response
  is singular; no output is synthesized.
- API errors have `{ "error": { "code", "message", "request_id" } }`. The
  request ID may be `null`; messages are sanitized and never contain stack
  traces, SQL, credentials, or raw provider payloads.
- `FreshnessMetadata.data_mode` is `CACHE`, `DATABASE`, or explicitly labeled
  `DEMO`. `data_as_of: null` means no source timestamp is available;
  `no_data: true` means the requested data set is empty. `stale` is determined
  by configured freshness policy, not by a hard-coded duration in this
  contract.
- `UnitScore` is a bounded normalized score in `[0, 1]`; it is not a prediction
  threshold or production confidence target. GTI scores are in `[0, 100]`.
- Provider identities, source weighting policy, feature contents and versions,
  model checkpoints, formula versions, thresholds, weights, prediction horizon,
  cache technology, and scheduling technology remain configuration/integration
  decisions. This contract does not assign production values to them.
  Ingestion pagination state is the exception: the progress/checkpoint fields
  above define where a provider window may safely resume, without selecting a
  provider or provider cursor format.

## Canonical domain records

| Record | Canonical fields | Null/no-data behavior |
|---|---|---|
| `RawArticle` | `source`, `provider_article_id`, `url`, `title`, `content`, `published_at`, `fetched_at` | At least one of provider ID or URL is required. Title, content, and publication time may be null when not supplied; `fetched_at` is required. Raw content is not returned by dashboard routes. |
| `NormalizedArticle` | `title`, `summary`, `source`, `source_weight`, `published_at`, `url`, `provider_article_id`, `language`, `content_hash` | Requires URL or provider ID. Missing optional summary is the empty string for compatibility with the starter model; an unknown optional URL/provider ID is null. `Article` remains a source-compatible alias. |
| `MarketObservation` | `instrument`, `timestamp`, `open`, `high`, `low`, `close`, `period_return`, `volatility` | Close and timestamp are required for an observation; optional OHLC/return/volatility fields are null when unavailable. No observation means no row, not a synthetic price. |
| `NLPResult` | `article_id`, `sentiment`, `stress_score`, `classifier_confidence`, `model_versions` | All fields are required for a completed result. No result means no record; model identities/outputs remain supplied by the owning model integration. |
| `ClusterAssignment` | `article_id`, `cluster_id`, `assigned_at`, `confidence` | Confidence is null when not produced. No assignment means no record. |
| `NarrativeCluster` | `cluster_id`, `title`, `summary`, `event_type`, `region`, `created_at`, `updated_at`, `article_count` | Summary, event type, and region may be null when unknown; article count is zero or greater. Timestamps are required and `updated_at` cannot precede `created_at`. |
| `GTIRecord` | `day`, `scope`, `region`, `status`, `score`, `components`, `formula_version`, `calculated_at` | `NO_DATA` requires `score: null`; `OK` requires a numeric score (including valid zero). No stored record is not a `NO_DATA` record. Global records use `region: "GLOBAL"`. |
| `FeatureVector` | `instrument`, `region`, `computed_at`, `feature_version`, `values` | Values are the computed feature-name/value map; no feature values are fabricated. An absent vector is no record. Feature names and version are owned by the model integration. |
| `Prediction` | `instrument`, `region`, `timestamp`, `horizon`, `volatility_risk`, `bias`, `risk_regime`, `confidence`, `model_version`, `feature_version` | Every field belongs to an actual persisted model output. An absent prediction is no record; no default horizon, score, bias, or confidence is provided. |
| `RegionAssetMapping` | `region`, `instrument`, `asset_class`, `display_name` | Optional descriptive fields are null when not stored. No mapping is inferred from an event or prediction. |
| `IngestionProgress` | `provider`, `start_day`, `end_day`, `completed_day`, `active_day`, `cursor` | Completed and active days are nullable and remain within the inclusive requested range. A cursor requires an active day. Progress is committed with the batch it follows, and `completed_day` advances only after the entire day is consumed. |
| `ProviderCheckpoint` | `provider`, `last_success_at`, `window_start`, `window_end`, `cursor` | `last_success_at` may be null before the first completed run. Timestamps are timezone-aware UTC. An incomplete incremental window retains its exact bounds and cursor; `last_success_at` advances only after the window completes. |
| `QuarantinedArticleRecord` | `title`, `summary`, `url`, `provider_article_id`, `published_at`, `reason`, `quarantined_at` | Quarantined rows preserve only whitelisted source fields and a reason; raw content is not retained by this record. |
| `JobRun` | `job_name`, `status`, `started_at`, `finished_at`, `records_processed`, `error_count`, `errors`, `error_summary` | Nonterminal runs have no finish time; terminal runs require it. `SUCCEEDED`, `PARTIAL`, and `FAILED` are terminal outcomes. Error details use sanitized `code` and `message`; the count may exceed retained detail count. |
| `StageResult` | `stage_name`, `status`, `started_at`, `finished_at`, `records_processed`, `error_count`, `errors` | Uses `SUCCEEDED`, `PARTIAL`, or `FAILED`. Error details are sanitized; empty details with a positive count means details were omitted/truncated. |

`StageResult` and `JobRun` contracts describe outcomes; they do not prescribe
stage algorithms, retry policy, orchestration, or storage implementation.

## Dashboard API contract

The canonical paths, query parameters, typed response envelopes, error codes,
and example payloads are in `contracts/openapi-v1.json`. The API is read-only:
handlers must read cache/repositories and must not run ingestion or inference.
Responses with data include freshness metadata. Storage errors map to
`503 STORAGE_UNAVAILABLE`; unexpected errors map to `500 INTERNAL_ERROR`.

`GET /api/v1/market/predictions` supports optional exact-match `instrument`,
`region`, and `horizon` filters plus `limit` (1–100, default 20) and `offset`
(zero-based, default 0). Results are ordered by timestamp descending with
stable instrument, region, horizon, model-version, and feature-version
tie-breakers. `has_more` is true exactly when additional filtered results
remain. The horizon is a filter value, not a contract default.

Event and GTI list routes also use bounded `limit`/`offset` pagination.
`/market/timeline` requires an instrument and UTC `from`/`to` range, with
`from <= to`; samples are returned in timestamp-ascending order. Unknown
regions and instruments yield empty result sets rather than fabricated values.
Invalid parameter syntax/ranges yield `400 INVALID_PARAMETER`; absent singular
records yield `404 NOT_FOUND`.

The OpenAPI examples are explicitly demo/no-data examples. They contain no
reference-site prices, GTI values, or confidence figures.
