# GeoTrade backend

Run commands from this `backend/` directory. Python 3.11 or newer is required.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m geotrade.db.init
python -m uvicorn geotrade.api.app:app --reload
```

The API is available at `http://127.0.0.1:8000`; interactive docs are at
`/docs`, and the Dev 4 contract source is
[`contracts/openapi-v1.json`](contracts/openapi-v1.json). The HTTP routes are
read-only: they read a snapshot from the configured cache port or committed
repositories and never invoke ingestion or inference.

## Architecture and integration seams

| File | Purpose |
|---|---|
| `src/geotrade/domain.py` | Immutable, validated pipeline records, UTC timestamp rules, and write batches |
| `src/geotrade/api_contracts.py` | Dashboard response types, separate from domain and database records |
| `src/geotrade/repositories.py` | Database-independent repository and unit-of-work protocols |
| `src/geotrade/read_models.py` | Dashboard snapshot projections and query contracts |
| `src/geotrade/db/tables.py` | SQLAlchemy persistence models |
| `src/geotrade/db/repositories.py` | SQLite/PostgreSQL-compatible SQLAlchemy repository adapters |
| `src/geotrade/pipeline.py` | Stage, context, coordinator, scheduler seam, and job status wiring |
| `src/geotrade/cache.py` | Dashboard snapshot cache protocol and explicit disabled-cache adapter |
| `src/geotrade/services/dashboard.py` | Read-only composition, filtering, and cache/database fallback |
| `src/geotrade/api/app.py` | FastAPI app factory and versioned dashboard routes |
| `src/geotrade/ingestion/` | Dev2 provider adapters, news/market ingestion services, and ingestion ports |
| `src/geotrade/preprocessing/` | Dev2 normalization and duplicate detection |
| `src/geotrade/ingestion/repositories.py` | Buffered adapters that stage Dev2 writes into the pipeline batch |
| `src/geotrade/ingestion/stages.py` | PipelineStage adapters for Dev2 news and market services |
| `docs/contracts-v1.md` | Canonical field, null/no-data, and API behavior contract |

Pipeline stages implement `PipelineStage.name` and `PipelineStage.run(context)`.
They can add validated `PipelineWriteBatch` values through
`PipelineContext.stage_batch`. The coordinator commits the accumulated batch
and terminal job/stage results in one transaction for `SUCCEEDED` and
`PARTIAL` outcomes, then refreshes the cache only after a fully `SUCCEEDED`
run. A failed stage or failed commit leaves the prior successful cache
snapshot untouched. Cache connectivity errors do not fail a committed run;
dashboard reads fall back to the database on cache miss or cache outage.

`PipelineScheduler` is a technology-neutral port. `ManualPipelineScheduler`
provides an explicit trigger for local runs/tests; no timer or queue is selected.
Dev2’s news/market services are wired through `NewsIngestionStage` and
`MarketIngestionStage`; these stages require explicit composition and are not
automatically scheduled by the API. Their buffered repositories put articles,
observations, quarantine records, and incremental progress/checkpoints into the
same transaction as the terminal job/stage results.
`DisabledDashboardCache` is the default until a cache implementation is
selected. Dev2's ingestion adapters and Dev3's model implementation should use
the protocols in `repositories.py`, not import SQLAlchemy row classes. Dev3 can
use the typed write-batch and repository seams for model outputs. The
region-asset mapping repository and stored model records are available through
the same unit of work.

## Configuration and data behavior

Copy `.env.example` to `.env` if local overrides are needed. Settings use the
`GEOTRADE_` prefix. `GEOTRADE_DATABASE_URL` defaults to SQLite at
`geotrade.db`; SQLAlchemy URLs may also target PostgreSQL. The optional
`GEOTRADE_STALE_AFTER_SECONDS` remains unset until a freshness threshold is
approved. Dev2’s provider modules include prototype defaults and instrument
symbol mappings; deployments should not treat those defaults as approved
production selections. No model checkpoint, horizon, score threshold, formula
version, or weight is selected here.
Market volatility is disabled by default. A caller must explicitly supply both
`volatility_rule` and `volatility_window` in `MarketIngestionSettings` before
the ingestion service writes a volatility value; no production calculation
rule or window is selected by this repository.
Interrupted news windows persist their provider cursor in `ProviderCheckpoint`
or `IngestionProgress` in the same pipeline transaction as the article batch.
Local databases created before these prototype fields were added must be
recreated because `create_all` does not migrate existing tables.

The API returns stored values only. Missing observations or predictions are
empty arrays; singular missing GTI values are `null`; a persisted GTI
`NO_DATA` record has a null score and is distinct from an absent record.
`event.category` currently reflects the stored `event_type`; an event arc is
null unless endpoint data is stored. The API does not create prices,
predictions, confidence values, or GTI scores.

## Database and checks

`python -m geotrade.db.init` creates missing tables; it is not a migration
runner. While the prototype schema is changing, recreate a local `geotrade.db`
after a schema change rather than expecting `create_all` to alter existing
tables. Do not delete production data.

```powershell
python -m pytest
python -m ruff check src tests
python -m ruff format --check src tests
python -m mypy src/geotrade
```

Tests use labeled demo fixtures and SQLite in-memory storage. The production
database is not populated by these fixtures.
