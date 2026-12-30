# GeoTrade backend

Run everything from this `backend/` folder. Needs Python 3.11 or newer.

```
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest
python -m geotrade.db.init       # creates geotrade.db
```

| File | Purpose |
|---|---|
| `src/geotrade/config.py` | Typed settings, read from environment or `.env` |
| `src/geotrade/domain.py` | Validated records passed between components |
| `src/geotrade/db/tables.py` | Database tables; only repositories should import these |
| `src/geotrade/db/engine.py` | Database connection |
| `src/geotrade/db/init.py` | Creates missing tables |
| `src/geotrade/nlp/` | Rule-based event, sentiment, entity, and geography analysis |
| `src/geotrade/narratives/` | Sparse TF-IDF embeddings, incremental clustering, persistence, and growth metrics |
| `src/geotrade/gti/` | Configurable daily GTI calculation |
| `src/geotrade/market/` | Historical OHLC, lagged-GTI features, and ordered feature schemas |
| `src/geotrade/risk/` | Explicit LightGBM training/inference, model validation, immutable versioned storage, walk-forward validation, and historical evaluation |
| `src/geotrade/signals/` | Validated, context-only event-to-instrument associations |

The Dev 3 NLP baseline uses dictionaries and keyword rules; its confidence fields
are zero until calibrated evidence is available. Narrative embeddings are local
TF-IDF vectors and do not download pretrained models. GTI defaults are
configurable candidate assumptions: weights 0.35/0.30/0.20/0.15, a 7-day
current window, 28-day baseline, 14-day age-decay half-life, intensity
saturation 20, escalation pseudocount 0.5, and escalation log scale 16. These
are not approved project policy. GTI weighting uses source weights rather than
uncalibrated event confidence; it describes reported tension and is not a
measure of truth or a prediction of war.

## Analytical service interfaces

`NLPOrchestrator` composes injectable `EventClassifier`, `StressAnalyzer`, and
`EntityRegionExtractor` providers. The dictionary/rule implementation remains
the local default; a rule model reports zero uncalibrated classifier
confidence, and insufficient text or provider failures return explicit
statuses.

`EmbeddingService` wraps the injectable TF-IDF provider. `NarrativeClusterer`
composes embedding and incremental nearest-centroid assignment, reports
assigned/unassigned/provider-failed outcomes, and exposes canonical membership
plus duplicate aliases. `PriorNarrativeMatcher` owns the centroid matching
rule separately. `NarrativeClusterStore` saves/restores state as an atomic,
checksummed JSON snapshot; it does not coordinate simultaneous writers.

`GTICalculator` emits one validated daily regional or global `GTIRecord` and
offers typed `GTIContribution` records for attribution. `FeatureBuilder`
preserves historical-only feature rows and derives an ordered `FeatureSchema`
for model validation. These analytical services do not write to the database
or access ingestion/API/scheduler/frontend components.

## Risk prediction and feature schemas

The primary `MarketRiskPredictor` accepts only an explicitly registered,
exact-version model implementing the injectable `PredictionModel` interface.
`fit_lightgbm_model` explicitly trains CPU LightGBM boosters for volatility
spike probability and directional bias from supplied labelled features. No
model is downloaded or trained automatically. No production model or real
historical evaluation dataset is present, so prediction returns a typed
`PredictionUnavailable` result until a model is explicitly trained, versioned,
and registered. The existing `fit_risk_model` and `RiskModelStore`
scikit-learn logistic-regression path remains a named legacy baseline for
compatibility; the primary predictor never selects or substitutes it.

Model metadata binds ordered feature names/types, feature and schema versions,
and one prediction horizon. `PredictionValidator` rejects schema changes,
observations later than prediction time, and observations from the training
period. Saving an existing model version fails; inference requests one exact
version without fallback. LightGBM outputs are uncalibrated by default, and
`Prediction.confidence` is zero unless the model metadata explicitly records a
calibration method. No model metrics are claimed until chronological evaluation
has actually been run on labelled data.

Dashboard associations are contextual only and never indicate a buy/sell
instruction, expected return, target price, or position size. Since no approved
region/event-to-asset entries exist in the project, `SignalMappingConfig`
defaults to no supported instruments and no mappings. Add only team-approved
entries; unsupported instruments are rejected.

Run verification from `backend/`:

```powershell
python -m pytest -q
python -m ruff check src tests
```

To evaluate real historical data, use
`evaluate_historical_market_data` with chronological labelled observations and
the configured horizon purge gap. It uses LightGBM by default and records the
estimator name in the report; a logistic-regression comparison is available
only by passing an explicit sklearn estimator. Model fitting by itself is not
an evaluation and must not be reported as evidence of predictive quality.

An application supplies its own chronological rows, labels, and timestamps:

```python
from pathlib import Path
from geotrade.risk import (
    LightGBMPredictionStore,
    PredictionModelRegistry,
    fit_lightgbm_model,
)

model = fit_lightgbm_model(
    feature_rows,
    volatility_spike_labels,
    directional_bias_labels,
    model_version="risk-2026-01",
    horizon="5D",
    trained_at=training_timestamp,
)
registry = PredictionModelRegistry(
    LightGBMPredictionStore(Path("artifacts/risk-lightgbm"))
)
registry.register(model)
```

After restart, construct a new registry with the same store and request the
exact `model_version` through `MarketRiskPredictor`; missing artifacts return
an unavailable result, never another model.

## Legacy scikit-learn baseline persistence

Trained baseline models can be saved and recovered without pickle/joblib:

```python
from pathlib import Path
from geotrade.risk.storage import RiskModelStore

store = RiskModelStore(Path("artifacts/risk"))
store.save(trained_model)
restored = store.load(
    trained_model.model_version,
    expected_feature_version=trained_model.feature_version,
)
```

The legacy scikit-learn store serializes its fitted scaler and
logistic-regression coefficients as checksummed JSON and refuses to overwrite
an existing version. The primary LightGBM store records native booster text,
model and feature/schema versions, ordered feature names/types, horizon,
training timestamps/configuration, and calibration semantics. Both stores load
the exact requested version and reject missing, corrupt, or incompatible
artifacts; neither silently selects another model.

Narrative-cluster state can be stored separately:

```python
from pathlib import Path
from geotrade.narratives.storage import NarrativeClusterStore

store = NarrativeClusterStore(Path("artifacts/narratives/clusters.json"))
store.save(clusterer)
clusterer = store.load()
```

The snapshot preserves cluster IDs, centroids, unique article memberships,
duplicate article aliases and content hashes, timestamps, embedding identity,
threshold, and the next cluster ID. Both stores use a checksummed JSON envelope
and a temporary file followed by same-directory atomic replacement. They are
local-file stores, not multi-process databases: simultaneous writers are not
merged or locked, and callers must save cluster state after assignments. A
corrupt snapshot fails explicitly; recovery requires restoring a known-good
copy or deliberately creating a new clusterer.

## Evaluating supplied historical data

There is no real historical market dataset in this repository, so no real-data
performance result is claimed. `evaluate_historical_market_data` accepts a
sequence of existing `MarketObservation` records for one instrument, constructs
past-only market features and forward volatility-spike labels, and performs
purged chronological walk-forward validation. It reports sample/class counts,
evaluation dates, per-fold and aggregate Brier score, log loss, PR-AUC,
accuracy, precision, recall, F1, and the smoothed historical-rate baseline.
Supply `gap >= horizon`; insufficient data yields an explicit report with no
model metrics.

To evaluate external CSV history, convert each row to a timezone-aware
`MarketObservation` in chronological order. At minimum, provide one instrument,
one unique timestamp per period, and a positive close price; optional OHLC
fields enable range features, and a supplied `period_return` takes precedence
over deriving returns from closes. Do not mix instruments in one evaluation
unless selecting a single instrument explicitly. Choose enough history for the
20-period feature warm-up, configured trailing volatility lookback and minimum
history, plus the requested training and test folds and purge gap. Evaluation
does not download market data or claim results until this supplied history is
actually passed through the pipeline.

While the schema is still changing, delete `geotrade.db` and rerun the init
command after editing `tables.py`: it creates missing tables but does not alter
existing ones.
