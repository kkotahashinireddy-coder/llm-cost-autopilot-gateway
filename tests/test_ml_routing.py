"""
Phase 6 — Intelligent ML Routing tests.

Covers:
- PromptSignalExtractor feature extraction
- MLRouter initialization and model artifact loading
- Predictions across SIMPLE, MEDIUM, COMPLEX prompts
- Per-classifier inference (Logistic Regression, Random Forest, Gradient Boosting)
- Dynamic switching of active classifier
- Missing model / corruption fallback to heuristic PromptAnalyzer
- Multi-model benchmarking
- All Phase 6 API endpoints:
    - POST /routing/ml/predict
    - POST /routing/ml/generate
    - GET  /routing/ml/models
    - POST /routing/ml/models/active
    - GET  /routing/ml/benchmark
    - GET  /routing/ml/health
"""
from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from app.routing.cost_estimator import CostEstimate
from app.routing.gateway import AllProvidersFailedError, GatewayExecutionResult
from app.routing.ml_features import PromptSignalExtractor
from app.routing.ml_router import MLRouter, MLRouterError, reset_ml_router

# --------------------------------------------------------------------------- #
# Helpers & Fixtures                                                          #
# --------------------------------------------------------------------------- #

def _make_gateway_result(**overrides: object) -> GatewayExecutionResult:
    """Return a minimal GatewayExecutionResult for mocked execution."""
    defaults: dict[str, object] = {
        "text": "Generated response from test LLM.",
        "provider": "openai",
        "model": "gpt-4o",
        "prompt_tokens": 15,
        "candidate_tokens": 25,
        "total_tokens": 40,
        "latency_ms": 150.0,
        "complexity_level": "COMPLEX",
        "complexity_score": 0.9,
        "decision_reason": "ML classified as COMPLEX",
        "fallback_used": False,
        "original_provider": "openai",
        "fallback_reason": None,
        "estimated_cost": CostEstimate(
            estimated_input_tokens=15,
            estimated_output_tokens=25,
            estimated_input_cost=0.0000375,
            estimated_output_cost=0.00025,
            estimated_total_cost=0.0002875,
            provider="openai",
            model="gpt-4o",
            currency="USD",
            is_estimate=True,
        ),
        "request_id": "test-req-ml",
        "actual_cost": None,
        "reasoning_tokens": None,
    }
    defaults.update(overrides)
    return GatewayExecutionResult(**defaults)  # type: ignore[arg-type]


@pytest.fixture(autouse=True)
def reset_router() -> None:
    """Reset ML router singleton before and after each test."""
    reset_ml_router()
    yield
    reset_ml_router()


@pytest.fixture()
def client() -> TestClient:
    """FastAPI TestClient fixture."""
    from app.main import app
    return TestClient(app)


# --------------------------------------------------------------------------- #
# Feature Extractor Tests                                                      #
# --------------------------------------------------------------------------- #

class TestPromptSignalExtractor:
    def test_extract_features_shape(self) -> None:
        extractor = PromptSignalExtractor()
        texts = ["What is an API?", "```python\ndef add(a, b):\n    return a + b\n```"]
        features = extractor.transform(texts)
        assert features.shape == (2, 13)

    def test_detects_reasoning_keywords(self) -> None:
        extractor = PromptSignalExtractor()
        text = "Analyze and prove this algorithm's concurrency invariant step-by-step."
        features = extractor.transform([text])[0]
        # reasoning_hits feature is at index 5
        assert features[5] >= 3.0

    def test_detects_simple_keywords(self) -> None:
        extractor = PromptSignalExtractor()
        text = "What is the capital of Canada? Define simply."
        features = extractor.transform([text])[0]
        # simple_hits feature is at index 6
        assert features[6] >= 2.0

    def test_detects_code_and_structures(self) -> None:
        extractor = PromptSignalExtractor()
        text = "Here is JSON: {\"key\": \"value\"}\n```python\nimport sys\n```"
        features = extractor.transform([text])[0]
        # has_code_block (idx 8), has_json (idx 9)
        assert features[8] == 1.0
        assert features[9] == 1.0


# --------------------------------------------------------------------------- #
# MLRouter Engine Unit Tests                                                   #
# --------------------------------------------------------------------------- #

class TestMLRouterEngine:
    def test_models_loaded_correctly(self) -> None:
        router = MLRouter()
        router.load_sync()
        info = router.get_models_info()
        assert info["pipeline_loaded"] is True
        assert len(info["models"]) == 3
        names = [m["name"] for m in info["models"]]
        assert "logistic_regression" in names
        assert "random_forest" in names
        assert "gradient_boosting" in names

    def test_predict_simple_prompt(self) -> None:
        router = MLRouter()
        res = asyncio.run(router.predict("What is the capital of Germany?"))
        assert res.predicted_tier == "SIMPLE"
        assert res.selected_provider == "gemini"
        assert res.selected_model == "gemini-3.5-flash"
        assert res.confidence > 0.5
        assert res.fallback_used is False
        assert res.inference_latency_ms >= 0.0

    def test_predict_complex_prompt(self) -> None:
        router = MLRouter()
        prompt = (
            "Design a distributed, highly available event-driven architecture using Kafka. "
            "Detail partitioning strategies, consumer group rebalancing, and formal consensus."
        )
        res = asyncio.run(router.predict(prompt))
        assert res.predicted_tier == "COMPLEX"
        assert res.selected_provider == "openai"
        assert res.selected_model == "gpt-4o"
        assert res.confidence > 0.5
        assert res.fallback_used is False

    def test_predict_with_model_override(self) -> None:
        router = MLRouter()
        res_lr = asyncio.run(
            router.predict("Hello, how are you?", model_name="logistic_regression")
        )
        assert res_lr.model_name == "logistic_regression"
        assert res_lr.algorithm == "LogisticRegression"

        res_rf = asyncio.run(
            router.predict("Hello, how are you?", model_name="random_forest")
        )
        assert res_rf.model_name == "random_forest"
        assert res_rf.algorithm == "RandomForestClassifier"

    def test_set_active_model_success(self) -> None:
        router = MLRouter()
        router.load_sync()
        router.set_active_model("logistic_regression")
        assert router._active_model_name == "logistic_regression"  # noqa: SLF001
        router.set_active_model("gradient_boosting")
        assert router._active_model_name == "gradient_boosting"  # noqa: SLF001

    def test_set_active_model_invalid_raises_error(self) -> None:
        router = MLRouter()
        router.load_sync()
        with pytest.raises(MLRouterError):
            router.set_active_model("non_existent_model")

    def test_fallback_when_models_missing(self) -> None:
        """When pointed to a non-existent directory, router falls back gracefully."""
        settings = MagicMock()
        settings.ml_model_dir = "non_existent_dir_12345"
        settings.ml_default_classifier = "gradient_boosting"
        settings.ml_routing_enabled = True

        router = MLRouter(settings=settings)
        res = asyncio.run(router.predict("What is 2+2?"))
        assert res.fallback_used is True
        assert res.model_name == "heuristic_fallback"
        assert res.selected_provider in ["gemini", "openai"]

    def test_benchmark_compares_all_models(self) -> None:
        router = MLRouter()
        samples = ["Hello", "What is an API?", "Design a distributed consensus cluster"]
        results = asyncio.run(router.benchmark(samples))
        assert "logistic_regression" in results
        assert "random_forest" in results
        assert "gradient_boosting" in results
        for name in results:
            assert "avg_latency_ms" in results[name]
            assert "p95_latency_ms" in results[name]
            assert "tier_distribution" in results[name]


# --------------------------------------------------------------------------- #
# API Endpoint Tests                                                           #
# --------------------------------------------------------------------------- #

class TestMLRoutingEndpoints:
    _PREDICT_PATH = "/routing/ml/predict"
    _GENERATE_PATH = "/routing/ml/generate"
    _MODELS_PATH = "/routing/ml/models"
    _ACTIVE_PATH = "/routing/ml/models/active"
    _BENCHMARK_PATH = "/routing/ml/benchmark"
    _HEALTH_PATH = "/routing/ml/health"

    def test_predict_endpoint_success(self, client: TestClient) -> None:
        resp = client.post(
            self._PREDICT_PATH,
            json={"prompt": "What is the boiling point of water in Celsius?"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["predicted_tier"] == "SIMPLE"
        assert data["selected_provider"] == "gemini"
        assert data["selected_model"] == "gemini-3.5-flash"
        assert data["confidence"] > 0.5
        assert "probabilities" in data
        assert data["fallback_used"] is False

    def test_predict_endpoint_with_classifier_override(self, client: TestClient) -> None:
        resp = client.post(
            self._PREDICT_PATH,
            json={
                "prompt": "Write a distributed Raft consensus implementation in Rust.",
                "classifier_model": "random_forest",
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["classifier_name"] == "random_forest"
        assert data["algorithm"] == "RandomForestClassifier"

    def test_get_models_endpoint(self, client: TestClient) -> None:
        resp = client.get(self._MODELS_PATH)
        assert resp.status_code == 200
        data = resp.json()
        assert data["pipeline_loaded"] is True
        assert len(data["models"]) == 3
        model_names = [m["name"] for m in data["models"]]
        assert "gradient_boosting" in model_names
        assert "random_forest" in model_names
        assert "logistic_regression" in model_names

    def test_set_active_model_endpoint(self, client: TestClient) -> None:
        resp = client.post(self._ACTIVE_PATH, json={"model_name": "logistic_regression"})
        assert resp.status_code == 200
        assert resp.json()["active_model"] == "logistic_regression"

        # Verify it reflected in GET /routing/ml/models
        models_resp = client.get(self._MODELS_PATH)
        assert models_resp.json()["active_model"] == "logistic_regression"

        # Restore default
        client.post(self._ACTIVE_PATH, json={"model_name": "gradient_boosting"})

    def test_set_active_model_invalid_returns_400(self, client: TestClient) -> None:
        resp = client.post(self._ACTIVE_PATH, json={"model_name": "unknown_model"})
        assert resp.status_code == 400
        assert resp.json()["detail"]["error"] == "invalid_classifier"

    def test_benchmark_endpoint(self, client: TestClient) -> None:
        resp = client.get(self._BENCHMARK_PATH)
        assert resp.status_code == 200
        data = resp.json()
        assert data["sample_count"] > 0
        assert "benchmarks" in data
        assert "gradient_boosting" in data["benchmarks"]

    def test_health_endpoint(self, client: TestClient) -> None:
        resp = client.get(self._HEALTH_PATH)
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "healthy"
        assert data["pipeline_loaded"] is True
        assert data["loaded_models_count"] == 3

    @patch("app.api.ml_routing.GatewayOrchestrator")
    def test_ml_generate_endpoint_success(
        self, mock_orchestrator_cls: MagicMock, client: TestClient
    ) -> None:
        mock_orchestrator = MagicMock()
        mock_orchestrator.execute = AsyncMock(return_value=_make_gateway_result())
        mock_orchestrator_cls.return_value = mock_orchestrator

        resp = client.post(
            self._GENERATE_PATH,
            json={"prompt": "Design an async task queue in Python with Redis."},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["text"] == "Generated response from test LLM."
        assert "ml_prediction" in data
        assert data["ml_prediction"]["predicted_tier"] in ["SIMPLE", "MEDIUM", "COMPLEX"]
        assert "routing" in data
        assert "ML classifier" in data["routing"]["reason"]

    @patch("app.api.ml_routing.GatewayOrchestrator")
    def test_ml_generate_all_providers_failed_returns_502(
        self, mock_orchestrator_cls: MagicMock, client: TestClient
    ) -> None:
        mock_orchestrator = MagicMock()
        mock_orchestrator.execute = AsyncMock(
            side_effect=AllProvidersFailedError(
                "Both failed",
                primary_provider="openai",
                primary_error="no credits",
                fallback_provider="gemini",
                fallback_error="quota exhausted",
            )
        )
        mock_orchestrator_cls.return_value = mock_orchestrator

        resp = client.post(self._GENERATE_PATH, json={"prompt": "test prompt"})
        assert resp.status_code == 502
        assert resp.json()["detail"]["error"] == "all_providers_failed"
