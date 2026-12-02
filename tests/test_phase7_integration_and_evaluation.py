"""
Phase 7 — ML Routing Integration, Configuration, Usage Logging & Evaluation Tests.

Covers:
- Leakage-free CV pipeline verification (TF-IDF isolation across folds)
- ML configuration precedence (settings vs metadata.json, invalid config, enabled/disabled)
- Corrupt/missing model heuristic fallback
- Main gateway integration (POST /routing/generate, POST /pipeline/generate,
  POST /routing/ml/generate without double heuristic routing)
- SQLite usage logging & backward-compatible schema migration
- Independent 36-sample evaluation dataset (zero training overlap, deterministic seed)
- EvaluationEngine metrics, cost savings, offline vs live error handling
- All /evaluation/* API endpoints and SQLite + JSON persistence
"""
from __future__ import annotations

import asyncio
import json
import sqlite3
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import status
from fastapi.testclient import TestClient

from app.core.cache import reset_response_cache
from app.core.config import Settings, get_settings
from app.core.rate_limiter import reset_rate_limiter
from app.evaluation.dataset import (
    DATASET_METADATA,
    get_evaluation_dataset,
    verify_no_training_overlap,
)
from app.evaluation.evaluator import ALL_STRATEGIES, EvaluationEngine
from app.evaluation.repository import EvaluationRepository
from app.main import app
from app.providers.base import ProviderResponse
from app.providers.gemini import GeminiAPIError
from app.providers.openai import OpenAIAPIError
from app.routing.gateway import GatewayOrchestrator
from app.routing.ml_router import MLRouter, reset_ml_router
from app.storage.database import UsageRepository


@pytest.fixture(autouse=True)
def _reset_state() -> None:
    reset_ml_router()
    reset_response_cache()
    reset_rate_limiter()
    get_settings.cache_clear()
    yield
    reset_ml_router()
    reset_response_cache()
    reset_rate_limiter()
    get_settings.cache_clear()


def _make_settings(db_path: Path, **overrides: object) -> Settings:
    defaults: dict[str, object] = {
        "database_path": str(db_path),
        "gemini_api_key": "test-gemini-key",
        "gemini_model": "gemini-3.5-flash",
        "openai_api_key": "test-openai-key",
        "openai_model": "gpt-4o-mini",
        "ml_routing_enabled": True,
        "ml_model_dir": "models",
        "environment": "testing",
    }
    defaults.update(overrides)
    return Settings(**defaults)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- #
# Part A: Leakage-Free Cross-Validation Tests                                  #
# --------------------------------------------------------------------------- #

class TestLeakageFreeCV:
    def test_cv_pipeline_isolates_validation_vocabulary(self) -> None:
        """Tokens present ONLY in a validation fold must never enter that fold's TF-IDF vocabulary."""
        import numpy as np
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import StratifiedKFold
        from sklearn.pipeline import Pipeline

        from scripts.train_classifiers import build_feature_union

        prompts = [
            "simple lookup alphaone",
            "simple lookup alphatwo",
            "simple lookup alphathree",
            "simple lookup alphafour",
            "complex design betaone",
            "complex design betatwo",
            "complex design betathree",
            "complex design zzzuniquebetafour",
        ]
        y = np.array([0, 0, 0, 0, 1, 1, 1, 1])

        skf = StratifiedKFold(n_splits=4, shuffle=False)
        for train_idx, test_idx in skf.split(prompts, y):
            X_tr = [prompts[int(i)] for i in train_idx]
            X_te = [prompts[int(i)] for i in test_idx]
            pipe = Pipeline([
                ("features", build_feature_union()),
                ("clf", LogisticRegression(max_iter=200)),
            ])
            pipe.fit(X_tr, y[train_idx])
            tfidf = dict(pipe.named_steps["features"].transformer_list)["tfidf"]
            if "zzzuniquebetafour" in X_te[0] or any("zzzuniquebetafour" in t for t in X_te):
                assert "zzzuniquebetafour" not in tfidf.vocabulary_

    def test_train_script_cv_reports_leakage_free_metrics(self, tmp_path: Path) -> None:
        from scripts.train_classifiers import train_and_evaluate_models

        meta = train_and_evaluate_models(output_dir=tmp_path)
        assert meta["leakage_free_cv"] is True
        assert meta["cv_methodology"] == "leakage_free_pipeline_stratified_4fold"
        assert meta["training_samples"] == 57
        assert meta["feature_count"] == 313
        for clf_name in ("logistic_regression", "random_forest", "gradient_boosting"):
            m = meta["classifiers"][clf_name]
            assert 0.0 <= m["cv_accuracy"] <= 1.0
            assert 0.0 <= m["cv_precision_macro"] <= 1.0
            assert 0.0 <= m["cv_recall_macro"] <= 1.0
            assert 0.0 <= m["macro_f1"] <= 1.0
            cm = m["cv_confusion_matrix"]
            assert len(cm) == 3
            assert sum(sum(row) for row in cm) == 57


# --------------------------------------------------------------------------- #
# Part B: ML Configuration Precedence & Fallback Tests                         #
# --------------------------------------------------------------------------- #

class TestMLConfiguration:
    def test_explicit_setting_not_overwritten_by_metadata(self, tmp_path: Path) -> None:
        settings = _make_settings(tmp_path / "cfg.db", ml_default_classifier="random_forest")
        router = MLRouter(settings=settings)
        router.load_sync()

        assert router.active_model_name == "random_forest"
        assert router.configured_classifier == "random_forest"
        assert router.config_error is None
        res = asyncio.run(router.predict("What is the capital of Germany?"))
        assert res.model_name == "random_forest"
        assert res.algorithm == "RandomForestClassifier"
        assert res.fallback_used is False

    def test_absent_setting_falls_back_to_metadata_default(self, tmp_path: Path) -> None:
        settings = _make_settings(tmp_path / "cfg2.db", ml_default_classifier=None)
        router = MLRouter(settings=settings)
        router.load_sync()

        assert router.configured_classifier is None
        assert router.active_model_name == "gradient_boosting"

    def test_disabled_ml_routing_uses_heuristic_analyzer(self, tmp_path: Path) -> None:
        settings = _make_settings(tmp_path / "disabled.db", ml_routing_enabled=False)
        router = MLRouter(settings=settings)
        res = asyncio.run(router.predict("What is 2+2?"))

        assert router.is_enabled is False
        assert res.model_name == "heuristic_disabled"
        assert res.algorithm == "PromptAnalyzerRuleBased"
        assert res.fallback_used is True
        assert "disabled" in (res.fallback_reason or "").lower()

    def test_invalid_configured_classifier_falls_back_safely(self, tmp_path: Path) -> None:
        settings = _make_settings(
            tmp_path / "invalid_clf.db",
            ml_default_classifier="nonexistent_classifier_xyz",
        )
        router = MLRouter(settings=settings)
        router.load_sync()

        assert router.config_error is not None
        assert "nonexistent_classifier_xyz" in router.config_error
        res = asyncio.run(router.predict("What is 2+2?"))
        assert res.fallback_used is True
        assert res.model_name == "heuristic_fallback"
        assert res.predicted_tier == "SIMPLE"

    def test_corrupt_joblib_triggers_heuristic_fallback(self, tmp_path: Path) -> None:
        bad_dir = tmp_path / "corrupt_models"
        bad_dir.mkdir()
        (bad_dir / "feature_pipeline.joblib").write_text("not-valid-joblib", encoding="utf-8")
        (bad_dir / "gradient_boosting.joblib").write_text("corrupt", encoding="utf-8")

        settings = _make_settings(tmp_path / "corrupt.db", ml_model_dir=str(bad_dir))
        router = MLRouter(settings=settings)
        res = asyncio.run(router.predict("Explain binary search."))

        assert res.fallback_used is True
        assert res.model_name == "heuristic_fallback"

    def test_ml_health_reports_disabled_when_flag_false(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "health.db"))
        monkeypatch.setenv("ML_ROUTING_ENABLED", "false")
        get_settings.cache_clear()

        client = TestClient(app)
        resp = client.get("/routing/ml/health")
        assert resp.status_code == status.HTTP_200_OK
        data = resp.json()
        assert data["status"] == "disabled"
        assert data["ml_routing_enabled"] is False


# --------------------------------------------------------------------------- #
# Part C & D: Gateway Integration & SQLite Usage Logging                       #
# --------------------------------------------------------------------------- #

class TestGatewayMLIntegrationAndLogging:
    @pytest.mark.asyncio
    async def test_gateway_ml_enabled_selects_ml_model_without_double_heuristic(
        self, tmp_path: Path
    ) -> None:
        db_path = tmp_path / "gw_ml.db"
        settings = _make_settings(
            db_path,
            ml_routing_enabled=True,
            ml_default_classifier="gradient_boosting",
        )
        repo = UsageRepository(str(db_path))
        orchestrator = GatewayOrchestrator(settings=settings, repository=repo)

        complex_prompt = (
            "Analyze the trade-offs between Paxos, Raft, and Byzantine Fault Tolerant consensus algorithms. "
            "Compare quorum intersection, leader election under network partitions, message complexity, "
            "and formally analyze their behavior during split-brain scenarios."
        )
        fake_resp = ProviderResponse(
            text="Architecture response",
            model="gpt-4o",
            provider="openai",
            prompt_token_count=30,
            candidates_token_count=50,
            total_token_count=80,
        )

        # PromptAnalyzer must NOT be called when ML inference succeeds
        with patch("app.routing.gateway.PromptAnalyzer.analyze") as mock_analyzer, patch.object(
            orchestrator, "_get_provider"
        ) as mock_get_provider:
            mock_p = AsyncMock()
            mock_p.generate = AsyncMock(return_value=fake_resp)
            mock_get_provider.return_value.__aenter__ = AsyncMock(return_value=mock_p)
            mock_get_provider.return_value.__aexit__ = AsyncMock(return_value=False)

            result = await orchestrator.execute(complex_prompt)

        mock_analyzer.assert_not_called()
        mock_get_provider.assert_called_with("openai")
        mock_p.generate.assert_awaited_once()
        _, call_kwargs = mock_p.generate.call_args
        assert call_kwargs["model"] == "gpt-4o"

        assert result.provider == "openai"
        assert result.model == "gpt-4o"
        assert result.routing_strategy == "ml"
        assert result.selected_classifier == "gradient_boosting"
        assert result.heuristic_fallback_used is False
        assert result.complexity_level == "COMPLEX"

        records, total = repo.get_records()
        assert total == 1
        rec = records[0]
        assert rec.routing_strategy == "ml"
        assert rec.selected_classifier == "gradient_boosting"
        assert rec.complexity_level == "COMPLEX"
        assert rec.selected_model == "gpt-4o"
        assert rec.heuristic_fallback_used is False

    @pytest.mark.asyncio
    async def test_gateway_ml_disabled_uses_heuristic_and_logs_strategy(
        self, tmp_path: Path
    ) -> None:
        db_path = tmp_path / "gw_heur.db"
        settings = _make_settings(db_path, ml_routing_enabled=False)
        repo = UsageRepository(str(db_path))
        orchestrator = GatewayOrchestrator(settings=settings, repository=repo)

        fake_resp = ProviderResponse(
            text="4",
            model="gemini-3.5-flash",
            provider="gemini",
            prompt_token_count=5,
            candidates_token_count=2,
            total_token_count=7,
        )
        with patch.object(orchestrator, "_get_provider") as mock_get_provider:
            mock_p = AsyncMock()
            mock_p.generate = AsyncMock(return_value=fake_resp)
            mock_get_provider.return_value.__aenter__ = AsyncMock(return_value=mock_p)
            mock_get_provider.return_value.__aexit__ = AsyncMock(return_value=False)

            result = await orchestrator.execute("What is 2+2?")

        assert result.routing_strategy == "heuristic"
        assert result.selected_classifier is None
        assert result.heuristic_fallback_used is False

        records, _ = repo.get_records()
        assert records[0].routing_strategy == "heuristic"
        assert records[0].selected_classifier is None
        assert records[0].heuristic_fallback_used is False

    @pytest.mark.asyncio
    async def test_gateway_logs_heuristic_fallback_when_ml_artifacts_missing(
        self, tmp_path: Path
    ) -> None:
        db_path = tmp_path / "gw_ml_fb.db"
        settings = _make_settings(
            db_path,
            ml_routing_enabled=True,
            ml_model_dir=str(tmp_path / "missing_models"),
        )
        repo = UsageRepository(str(db_path))
        orchestrator = GatewayOrchestrator(settings=settings, repository=repo)

        fake_resp = ProviderResponse(
            text="Fallback heuristic route",
            model="gemini-3.5-flash",
            provider="gemini",
            prompt_token_count=5,
            candidates_token_count=5,
            total_token_count=10,
        )
        with patch.object(orchestrator, "_get_provider") as mock_get_provider:
            mock_p = AsyncMock()
            mock_p.generate = AsyncMock(return_value=fake_resp)
            mock_get_provider.return_value.__aenter__ = AsyncMock(return_value=mock_p)
            mock_get_provider.return_value.__aexit__ = AsyncMock(return_value=False)

            result = await orchestrator.execute("What is 2+2?")

        assert result.routing_strategy == "heuristic"
        assert result.heuristic_fallback_used is True

        records, _ = repo.get_records()
        assert records[0].routing_strategy == "heuristic"
        assert records[0].heuristic_fallback_used is True

    def test_endpoints_routing_pipeline_and_ml_generate_share_unified_gateway(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        db_path = tmp_path / "endpoints_ml.db"
        monkeypatch.setenv("DATABASE_PATH", str(db_path))
        monkeypatch.setenv("GEMINI_API_KEY", "test-gem")
        monkeypatch.setenv("OPENAI_API_KEY", "test-oai")
        monkeypatch.setenv("ML_ROUTING_ENABLED", "true")
        monkeypatch.setenv("ML_DEFAULT_CLASSIFIER", "logistic_regression")
        get_settings.cache_clear()

        client = TestClient(app)

        complex_prompt = (
            "Analyze the trade-offs between Paxos, Raft, and Byzantine Fault Tolerant consensus algorithms. "
            "Compare quorum intersection, leader election under network partitions, message complexity, "
            "and formally analyze their behavior during split-brain scenarios."
        )
        oai_resp = ProviderResponse(
            text="Proof by contradiction...",
            model="gpt-4o",
            provider="openai",
            prompt_token_count=20,
            candidates_token_count=40,
            total_token_count=60,
        )

        with patch("app.routing.gateway.OpenAIProvider") as MockOpenAI:
            o_inst = AsyncMock()
            o_inst.generate = AsyncMock(return_value=oai_resp)
            MockOpenAI.return_value.__aenter__ = AsyncMock(return_value=o_inst)
            MockOpenAI.return_value.__aexit__ = AsyncMock(return_value=False)

            r_route = client.post("/routing/generate", json={"prompt": complex_prompt})
            r_pipe = client.post(
                "/pipeline/generate",
                json={"prompt": complex_prompt, "use_cache": False},
            )
            r_ml = client.post("/routing/ml/generate", json={"prompt": complex_prompt})

        for r in (r_route, r_pipe, r_ml):
            assert r.status_code == status.HTTP_200_OK
            body = r.json()
            assert body["provider"] == "openai"
            assert body["model"] == "gpt-4o"
            assert body["routing"]["routing_strategy"] == "ml"
            assert body["routing"]["selected_classifier"] == "logistic_regression"
            assert body["routing"]["heuristic_fallback_used"] is False

        history = client.get("/analytics/history").json()
        assert history["total"] == 3
        for rec in history["records"]:
            assert rec["routing_strategy"] == "ml"
            assert rec["selected_classifier"] == "logistic_regression"
            assert rec["selected_model"] == "gpt-4o"
            assert rec["heuristic_fallback_used"] is False

    def test_legacy_usage_records_migrated_without_fabricating_ml_predictions(
        self, tmp_path: Path
    ) -> None:
        db_file = str(tmp_path / "legacy_p7.db")
        with sqlite3.connect(db_file) as conn:
            conn.execute(
                """
                CREATE TABLE usage_records (
                    request_id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    prompt_tokens INTEGER NOT NULL,
                    candidate_tokens INTEGER NOT NULL,
                    total_tokens INTEGER NOT NULL,
                    estimated_input_cost REAL NOT NULL,
                    estimated_output_cost REAL NOT NULL,
                    estimated_total_cost REAL NOT NULL,
                    latency_ms REAL NOT NULL,
                    complexity_level TEXT NOT NULL,
                    complexity_score REAL NOT NULL,
                    selected_provider TEXT NOT NULL,
                    selected_model TEXT NOT NULL,
                    final_provider TEXT NOT NULL,
                    final_model TEXT NOT NULL,
                    fallback_used INTEGER NOT NULL,
                    fallback_reason TEXT,
                    status TEXT NOT NULL,
                    error_category TEXT,
                    currency TEXT NOT NULL DEFAULT 'USD'
                );
                """
            )
            conn.execute(
                """
                INSERT INTO usage_records (
                    request_id, timestamp, prompt_tokens, candidate_tokens, total_tokens,
                    estimated_input_cost, estimated_output_cost, estimated_total_cost,
                    latency_ms, complexity_level, complexity_score, selected_provider,
                    selected_model, final_provider, final_model, fallback_used,
                    fallback_reason, status, error_category, currency
                ) VALUES (
                    'legacy-row-1', '2026-11-28T10:00:00Z', 10, 20, 30,
                    0.000001, 0.000007, 0.000008,
                    150.0, 'MEDIUM', 0.45, 'gemini',
                    'gemini-3.5-flash', 'gemini', 'gemini-3.5-flash', 0,
                    NULL, 'success', NULL, 'USD'
                );
                """
            )
            conn.commit()

        repo = UsageRepository(db_file)
        records, count = repo.get_records()
        assert count == 1
        rec = records[0]
        assert rec.request_id == "legacy-row-1"
        assert rec.routing_strategy == "heuristic"
        assert rec.selected_classifier is None
        assert rec.heuristic_fallback_used is False


# --------------------------------------------------------------------------- #
# Part E, F, G: Evaluation Dataset, Metrics & API Tests                        #
# --------------------------------------------------------------------------- #

class TestEvaluationDatasetAndEngine:
    def test_evaluation_dataset_composition_and_zero_overlap(self) -> None:
        samples = get_evaluation_dataset()
        assert len(samples) == 36
        assert DATASET_METADATA["total_samples"] == 36
        assert DATASET_METADATA["human_verified"] is False
        assert DATASET_METADATA["label_source"] == "synthetic_phase7"

        overlap_ok, overlaps = verify_no_training_overlap(samples)
        assert overlap_ok is True
        assert overlaps == []

        categories = {s.category for s in samples}
        assert categories == {
            "simple_factual",
            "summarization",
            "classification",
            "reasoning",
            "coding",
            "complex_analytical",
        }
        # Reproducible shuffle check
        s1 = [s.sample_id for s in get_evaluation_dataset(shuffle=True, seed=20261201)]
        s2 = [s.sample_id for s in get_evaluation_dataset(shuffle=True, seed=20261201)]
        assert s1 == s2

    @pytest.mark.asyncio
    async def test_offline_evaluation_compares_all_six_strategies(self, tmp_path: Path) -> None:
        db_path = tmp_path / "eval_engine.db"
        json_out = tmp_path / "eval_report.json"
        settings = _make_settings(db_path)
        engine = EvaluationEngine(settings=settings)

        payload = await engine.run_evaluation(
            mode="offline",
            persist=True,
            export_json=True,
            json_report_path=str(json_out),
        )

        assert payload["execution_mode"] == "offline_mock"
        assert payload["dataset_metadata"]["overlap_with_training_verified_zero"] is True
        assert set(payload["strategies"].keys()) == set(ALL_STRATEGIES)

        strong_cost = payload["strategies"]["always_strong"]["cost"]["estimated_total_cost_usd"]
        cheap_cost = payload["strategies"]["always_cheap"]["cost"]["estimated_total_cost_usd"]
        assert strong_cost > cheap_cost > 0

        for name in ALL_STRATEGIES:
            s = payload["strategies"][name]
            assert s["cost"]["actual_total_cost_usd"] is None
            assert s["quality_vs_always_strong"]["status"] == "not_measured_offline_mock"
            assert "avg" in s["latency_ms"] and "median" in s["latency_ms"] and "p95" in s["latency_ms"]
            cm = s["classification"]["confusion_matrix"]
            assert sum(sum(r) for r in cm) == 36

        assert json_out.is_file()
        loaded = json.loads(json_out.read_text(encoding="utf-8"))
        assert loaded["run_id"] == payload["run_id"]

        repo = EvaluationRepository(str(db_path))
        fetched = repo.get_run(payload["run_id"])
        assert fetched is not None
        assert fetched["sample_count"] == 36

    @pytest.mark.asyncio
    async def test_live_evaluation_records_actual_errors_without_fabricating_results(
        self, tmp_path: Path
    ) -> None:
        db_path = tmp_path / "eval_live.db"
        settings = _make_settings(db_path)
        engine = EvaluationEngine(settings=settings)

        def fail_provider(name: str) -> MagicMock:
            cm = MagicMock()
            p = AsyncMock()
            if name == "gemini":
                p.generate = AsyncMock(side_effect=GeminiAPIError("Quota exhausted", status_code=429))
            else:
                p.generate = AsyncMock(side_effect=OpenAIAPIError("No credits", status_code=429))
            cm.__aenter__ = AsyncMock(return_value=p)
            cm.__aexit__ = AsyncMock(return_value=False)
            return cm

        with patch.object(engine, "_get_live_provider", side_effect=fail_provider):
            payload = await engine.run_evaluation(
                mode="live",
                strategies=["always_cheap", "always_strong"],
                persist=False,
                export_json=False,
                max_live_samples=2,
            )

        assert payload["execution_mode"] == "live_provider"
        cheap = payload["strategies"]["always_cheap"]
        assert cheap["error_rate"] == 1.0
        assert cheap["fallback_frequency"] == 1.0
        assert cheap["cost"]["actual_total_cost_usd"] is None
        assert cheap["quality_vs_always_strong"]["status"] == "live_partial_or_failed"


class TestEvaluationEndpoints:
    def test_evaluation_endpoints_lifecycle(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        db_path = tmp_path / "eval_api.db"
        monkeypatch.setenv("DATABASE_PATH", str(db_path))
        get_settings.cache_clear()

        client = TestClient(app)

        # 1. Health endpoint
        health = client.get("/evaluation/health")
        assert health.status_code == status.HTTP_200_OK
        hdata = health.json()
        assert hdata["status"] == "healthy"
        assert hdata["dataset_samples"] == 36
        assert hdata["overlap_with_training_zero"] is True
        assert hdata["stored_runs_count"] == 0

        # 2. Empty summary/comparison/results return 404 cleanly
        assert client.get("/evaluation/summary").status_code == status.HTTP_404_NOT_FOUND
        assert client.get("/evaluation/comparison").status_code == status.HTTP_404_NOT_FOUND
        assert client.get("/evaluation/results").status_code == status.HTTP_404_NOT_FOUND

        # 3. Invalid strategy name rejected with 400
        bad = client.post("/evaluation/run", json={"mode": "offline", "strategies": ["unknown_strat"]})
        assert bad.status_code == status.HTTP_400_BAD_REQUEST

        # 4. Run full offline evaluation (skip writing workspace JSON during unit test)
        run_resp = client.post(
            "/evaluation/run",
            json={"mode": "offline", "persist": True, "export_json": False},
        )
        assert run_resp.status_code == status.HTTP_200_OK
        rdata = run_resp.json()
        run_id = rdata["run_id"]
        assert len(rdata["comparison"]) == 6

        # 5. Summary, comparison, and filtered results
        sum_resp = client.get("/evaluation/summary")
        assert sum_resp.status_code == status.HTTP_200_OK
        assert sum_resp.json()["run_id"] == run_id

        cmp_resp = client.get("/evaluation/comparison")
        assert cmp_resp.status_code == status.HTTP_200_OK
        assert set(cmp_resp.json()["strategies"].keys()) == set(ALL_STRATEGIES)

        det_resp = client.get("/evaluation/results?strategy=gradient_boosting")
        assert det_resp.status_code == status.HTTP_200_OK
        ddata = det_resp.json()
        assert list(ddata["details"].keys()) == ["gradient_boosting"]
        assert len(ddata["details"]["gradient_boosting"]) == 36
