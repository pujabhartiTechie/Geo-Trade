from datetime import UTC, datetime, timedelta

from sqlalchemy import inspect, select
from sqlalchemy.orm import Session

from geotrade.db.engine import make_engine
from geotrade.db.tables import (
    ArticleRow,
    Base,
    EventRow,
    GTIRecordRow,
    NLPResultRow,
    PredictionRow,
)
from geotrade.domain import Article, Bias, GTIScope, MarketObservation
from geotrade.gti import GTICalculator, GTIConfig
from geotrade.market import build_market_features
from geotrade.nlp import RuleBasedAnalyzer
from geotrade.risk.predictor import fit_risk_model, predict_risk
from geotrade.risk.validation import walk_forward_validate


def test_dev3_pipeline_integrates_with_existing_domain_and_tables():
    engine = make_engine("sqlite://")
    Base.metadata.create_all(engine)
    published_at = datetime(2026, 1, 25, 10, tzinfo=UTC)
    article = Article(
        title="Sanctions prompt diplomatic talks",
        summary="Ukraine officials discuss sanctions and new diplomatic talks.",
        source="integration-test",
        source_weight=0.8,
        published_at=published_at,
        url="https://example.test/integration-story",
        language="en",
        content_hash="integration-content",
    )

    with Session(engine) as session:
        article_row = ArticleRow(
            title=article.title,
            summary=article.summary,
            source=article.source,
            source_weight=article.source_weight,
            published_at=article.published_at,
            url=article.url,
            provider_article_id=article.provider_article_id,
            language=article.language,
            content_hash=article.content_hash,
        )
        session.add(article_row)
        session.flush()

        outcome = RuleBasedAnalyzer(
            minimum_tokens=3,
            minimum_confidence=0.0,
        ).analyze(article, article_id=article_row.article_id)
        assert outcome.result is not None
        session.add(
            NLPResultRow(
                article_id=article_row.article_id,
                sentiment=outcome.result.sentiment,
                stress_score=outcome.result.stress_score,
                classifier_confidence=outcome.result.classifier_confidence,
                model_versions=outcome.result.model_versions,
            )
        )
        session.add_all(
            EventRow(
                article_id=event.article_id,
                event_type=event.event_type,
                region=event.region,
                country_code=event.country_code,
                unresolved_reason=event.unresolved_reason,
                entities=list(event.entities),
                severity=event.severity,
                confidence=event.confidence,
            )
            for event in outcome.events
        )
        session.commit()
        persisted_article_id = article_row.article_id
        assert session.scalars(select(NLPResultRow)).one().article_id == persisted_article_id
        assert len(session.scalars(select(EventRow)).all()) >= 1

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
                formula_version="integration-test-gti-v1",
                missing_data_policy="strict",
            )
        ).calculate(
            day=published_at.date(),
            scope=GTIScope.REGION,
            region="EUROPE",
            events=outcome.events,
            articles={persisted_article_id: article},
            nlp_results={persisted_article_id: outcome.result},
            coverage_complete=True,
            calculated_at=published_at + timedelta(hours=2),
        )
        assert gti.score is not None
        session.add(
            GTIRecordRow(
                day=gti.day,
                scope=gti.scope,
                region=gti.region,
                status=gti.status,
                score=gti.score,
                components=gti.components,
                formula_version=gti.formula_version,
                calculated_at=gti.calculated_at,
            )
        )
        session.commit()
        assert session.scalars(select(GTIRecordRow)).one().score == gti.score

        observations = [
            MarketObservation(
                instrument="GOLD",
                timestamp=datetime(2026, 1, 26, tzinfo=UTC) + timedelta(days=index),
                open=100.0 + index,
                high=102.0 + index,
                low=99.0 + index,
                close=101.0 + index,
                period_return=0.01 if index else None,
            )
            for index in range(65)
        ]
        features = build_market_features(
            observations,
            gti_records=[gti],
        )
        training_rows = [row for row in features if row.timestamp < features[-1].timestamp][-30:]
        assert "gti_europe_score" in training_rows[-1].values
        labels = [index % 2 for index in range(len(training_rows))]
        report = walk_forward_validate(
            training_rows,
            labels,
            n_splits=3,
            gap=2,
            classification_threshold=0.5,
            minimum_train_size=15,
        )
        assert report.evaluated_folds > 0

        model = fit_risk_model(
            training_rows,
            labels,
            [Bias.BULLISH if index % 2 else Bias.BEARISH for index in range(len(training_rows))],
            model_version="integration-model-v1",
            feature_version=training_rows[-1].feature_version,
            trained_at=training_rows[-1].timestamp + timedelta(hours=1),
            minimum_samples=20,
        )
        prediction = predict_risk(
            model,
            features[-1],
            region="GLOBAL",
            horizon="1D",
            low_threshold=0.3,
            high_threshold=0.7,
        )
        session.add(
            PredictionRow(
                instrument=prediction.instrument,
                region=prediction.region,
                timestamp=prediction.timestamp,
                horizon=prediction.horizon,
                volatility_risk=prediction.volatility_risk,
                bias=prediction.bias,
                risk_regime=prediction.risk_regime,
                confidence=prediction.confidence,
                model_version=prediction.model_version,
                feature_version=prediction.feature_version,
            )
        )
        session.commit()
        stored_prediction = session.scalars(select(PredictionRow)).one()
        assert stored_prediction.model_version == "integration-model-v1"
        assert {
            "articles",
            "events",
            "gti_records",
            "job_runs",
            "market_observations",
            "nlp_results",
            "predictions",
        } <= set(inspect(engine).get_table_names())
    engine.dispose()
