from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from geotrade.domain import (
    Article,
    Bias,
    GTIScope,
    GTIStatus,
    MarketObservation,
    Sentiment,
)
from geotrade.gti import GTICalculator, GTIConfig
from geotrade.market import FeatureBuilder
from geotrade.narratives import IncrementalClusterer, NarrativeClusterer
from geotrade.nlp import NLPOrchestrator
from geotrade.nlp.classification import ClassificationDecision, EventCategory
from geotrade.nlp.extraction import (
    EntityRegionAnalysis,
    GeographicResolution,
)
from geotrade.nlp.stress import StressAssessment
from geotrade.risk import (
    MarketRiskPredictor,
    PredictionModelMetadata,
    PredictionModelRegistry,
    RiskRegimeThresholds,
)
from geotrade.signals import SignalMappingConfig


class _Classifier:
    def classify(self, _text):
        return ClassificationDecision(
            categories=(EventCategory.SANCTIONS,),
            severity_by_category=((EventCategory.SANCTIONS, 0.6),),
            confidence=0.0,
            calibrated=False,
            model_version="test-rules",
        )


class _Stress:
    def analyze(self, _text):
        return StressAssessment(
            sentiment=Sentiment.NEGATIVE,
            score=0.45,
            model_version="test-stress",
            calibrated=False,
        )


class _Entities:
    def analyze(self, _text):
        return EntityRegionAnalysis(
            entities=("Example Organization",),
            geographies=(GeographicResolution("Testland", "ZZ", "TEST_REGION"),),
            model_version="test-geography",
        )


@dataclass(frozen=True)
class _PredictionModel:
    metadata: PredictionModelMetadata

    def predict_risk_probability(self, _features):
        return 0.42

    def predict_bias_probabilities(self, _features):
        return {Bias.BEARISH: 0.6, Bias.BULLISH: 0.4}


def test_dev3_analytics_integrate_without_database_or_network_access():
    timestamp = datetime(2026, 1, 15, tzinfo=UTC)
    article = Article(
        title="Sanctions threaten regional trade",
        summary="Officials announce restrictions",
        source="test",
        source_weight=0.8,
        published_at=timestamp,
        url="https://example.test/analytical-pipeline",
        language="en",
        content_hash="pipeline-article",
    )
    analysis = NLPOrchestrator(
        classifier_provider=_Classifier(),
        stress_provider=_Stress(),
        entity_provider=_Entities(),
        minimum_tokens=3,
        minimum_confidence=0.0,
    ).analyze(article, article_id=101)
    assert analysis.result is not None
    assert analysis.events

    clustering = NarrativeClusterer(
        clusterer=IncrementalClusterer(
            run_id="pipeline-run",
            similarity_threshold=0.5,
            outlier_policy="cluster",
        )
    )
    assignment = clustering.fit_assign(
        [(101, f"{article.title} {article.summary}")],
        published_at={101: timestamp},
    )[0]
    assert assignment.assignment is not None

    gti = GTICalculator(
        GTIConfig(
            intensity_weight=0.35,
            severity_weight=0.30,
            article_stress_weight=0.20,
            escalation_weight=0.15,
            current_window_days=7,
            baseline_window_days=28,
            intensity_saturation=20.0,
            escalation_pseudocount=0.5,
            age_decay_half_life_days=14.0,
            escalation_log_scale=16.0,
            formula_version="pipeline-test-gti-v1",
            missing_data_policy="strict",
        )
    ).calculate(
        day=timestamp.date(),
        scope=GTIScope.REGION,
        region="TEST_REGION",
        events=analysis.events,
        articles={101: article},
        nlp_results={101: analysis.result},
        coverage_complete=True,
        calculated_at=timestamp + timedelta(hours=1),
    )
    assert gti.status is GTIStatus.OK
    assert gti.score is not None and gti.score > 0

    observations = [
        MarketObservation(
            instrument="GOLD",
            timestamp=datetime(2026, 1, 1, tzinfo=UTC) + timedelta(days=index),
            close=100 + index,
            period_return=None if index == 0 else 0.01,
        )
        for index in range(24)
    ]
    feature_builder = FeatureBuilder(
        feature_version="market-v1",
        schema_version="schema-v1",
    )
    feature_rows = feature_builder.build(observations)
    schema = feature_builder.schema_for(feature_rows)
    inference_feature = feature_rows[-1]
    metadata = PredictionModelMetadata(
        model_version="pipeline-test-v1",
        feature_version=schema.feature_version,
        feature_schema_version=schema.schema_version,
        feature_names=schema.feature_names,
        feature_types=schema.feature_types,
        horizon="5D",
        training_samples=30,
        training_end=datetime(2026, 1, 15, tzinfo=UTC),
        trained_at=datetime(2026, 1, 16, tzinfo=UTC),
        algorithm="test-only",
    )
    registry = PredictionModelRegistry()
    registry.register(_PredictionModel(metadata))
    prediction = MarketRiskPredictor(
        registry,
        regime_thresholds=RiskRegimeThresholds(low=0.3, high=0.7),
    ).predict(
        instrument="GOLD",
        region="TEST_REGION",
        prediction_time=inference_feature.timestamp,
        horizon="5D",
        model_version="pipeline-test-v1",
        feature=inference_feature,
    )
    assert prediction.volatility_risk == 0.42

    # These mappings are deliberately synthetic test fixtures, not project defaults.
    associations = SignalMappingConfig(
        supported_instruments=("GOLD",),
        region_to_assets={"TEST_REGION": ("GOLD",)},
        event_type_to_assets={"SANCTIONS": ("GOLD",)},
    ).map_event(analysis.events[0])
    assert len(associations) == 1
    assert associations[0].contextual_only
    assert assignment.assignment.run_id == "pipeline-run"
