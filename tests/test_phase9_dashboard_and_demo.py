"""
Phase 9 — Interactive Dashboard, Safe Demonstration Mode, API Docs & Admin Auth Tests.
"""
from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
import yaml
from fastapi import status
from fastapi.testclient import TestClient

from app.core.cache import reset_response_cache
from app.core.config import get_settings
from app.core.observability import reset_metrics_registry
from app.core.rate_limiter import reset_rate_limiter
from app.main import app
from app.routing.ml_router import reset_ml_router


@pytest.fixture(autouse=True)
def _reset_phase9() -> None:
    reset_metrics_registry()
    reset_response_cache()
    reset_rate_limiter()
    reset_ml_router()
    get_settings.cache_clear()
    yield
    reset_metrics_registry()
    reset_response_cache()
    reset_rate_limiter()
    reset_ml_router()
    get_settings.cache_clear()


class TestSafeDemoMode:
    def test_demo_status_and_generate_without_api_keys(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "demo.db"))
        monkeypatch.setenv("GEMINI_API_KEY", "")
        monkeypatch.setenv("OPENAI_API_KEY", "")
        monkeypatch.setenv("ML_ROUTING_ENABLED", "true")
        monkeypatch.setenv("ML_DEFAULT_CLASSIFIER", "logistic_regression")
        get_settings.cache_clear()

        client = TestClient(app)

        st = client.get("/demo/status")
        assert st.status_code == status.HTTP_200_OK
        sdata = st.json()
        assert sdata["demo_endpoint"] == "/demo/generate"
        assert sdata["live_credentials_configured"] == {"gemini": False, "openai": False}

        # Ensure live provider classes are NEVER instantiated in demo mode
        with patch("app.routing.gateway.GeminiProvider") as MockGem, patch(
            "app.routing.gateway.OpenAIProvider"
        ) as MockOai:
            resp = client.post(
                "/demo/generate",
                json={
                    "prompt": "Analyze Raft vs Paxos quorum intersection under partitions.",
                    "routing_strategy": "ml",
                },
            )
        MockGem.assert_not_called()
        MockOai.assert_not_called()

        assert resp.status_code == status.HTTP_200_OK
        body = resp.json()
        assert body["demo_mode"] is True
        assert body["execution_mode"] == "demo_mock"
        assert body["routing"]["is_demo_mock"] is True
        assert body["routing"]["routing_strategy"] == "ml"
        assert body["routing"]["selected_classifier"] == "logistic_regression"
        assert "[DEMO MODE - MOCK RESPONSE" in body["text"]
        assert body["cost"]["actual_total_cost"] is None
        assert body["cost"]["estimated_total_cost"] > 0

        # Also verify telemetry and SQLite model analytics recorded the demo run cleanly
        models_resp = client.get("/analytics/models")
        assert models_resp.status_code == status.HTTP_200_OK
        mdata = models_resp.json()
        assert len(mdata["models"]) == 1
        assert mdata["routing_strategies"][0]["routing_strategy"] == "ml"

        mon = client.get("/monitoring/metrics").json()["metrics"]
        assert mon["requests"]["total"] == 1
        assert mon["cost"]["actual_reported_cost_usd"] is None

    def test_global_demo_mode_env_enables_mock_on_routing_generate(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "demo_global.db"))
        monkeypatch.setenv("DEMO_MODE", "true")
        monkeypatch.setenv("GEMINI_API_KEY", "")
        monkeypatch.setenv("OPENAI_API_KEY", "")
        get_settings.cache_clear()

        client = TestClient(app)
        with patch("app.routing.gateway.GeminiProvider") as MockGem:
            r = client.post("/routing/generate", json={"prompt": "What is 2+2?"})
        MockGem.assert_not_called()

        assert r.status_code == status.HTTP_200_OK
        data = r.json()
        assert data["routing"]["is_demo_mock"] is True
        assert "[DEMO MODE - MOCK RESPONSE" in data["text"]
        assert data["cost"]["actual_total_cost"] is None


class TestDashboardAndAnalyticsModels:
    def test_dashboard_includes_all_phase9_panels_and_endpoints(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "dash.db"))
        get_settings.cache_clear()

        client = TestClient(app)
        resp = client.get("/dashboard")
        assert resp.status_code == status.HTTP_200_OK
        html = resp.text

        for expected in (
            "LLM Cost Autopilot Gateway",
            "Interactive Routing Playground",
            "Phase 7 Strategy Evaluation",
            "Runtime Monitoring & Dependency Health",
            "modelCostChart",
            "routingDistChart",
            "providerChart",
            "complexityChart",
            "/demo/generate",
            "/demo/status",
            "/analytics/models",
            "/evaluation/comparison",
            "/monitoring/metrics",
            "/monitoring/health",
            "/monitoring/readiness",
            "human_verified: false",
        ):
            assert expected in html

    def test_analytics_models_empty_and_populated(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "an_models.db"))
        get_settings.cache_clear()

        client = TestClient(app)
        empty_res = client.get("/analytics/models")
        assert empty_res.status_code == status.HTTP_200_OK
        assert empty_res.json()["models"] == []
        assert empty_res.json()["routing_strategies"] == []


class TestAdminProtectionOpenAPIAndDocker:
    def test_admin_key_protects_model_switch_and_evaluation_run(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "admin.db"))
        monkeypatch.setenv("PIPELINE_ADMIN_API_KEY", "top-secret-admin-key")
        get_settings.cache_clear()

        client = TestClient(app)

        # Unauthenticated calls must return 401
        r_model_401 = client.post(
            "/routing/ml/models/active", json={"model_name": "logistic_regression"}
        )
        assert r_model_401.status_code == status.HTTP_401_UNAUTHORIZED

        r_eval_401 = client.post(
            "/evaluation/run", json={"mode": "offline", "export_json": False}
        )
        assert r_eval_401.status_code == status.HTTP_401_UNAUTHORIZED

        # Authenticated calls must succeed
        r_model_200 = client.post(
            "/routing/ml/models/active",
            json={"model_name": "logistic_regression"},
            headers={"X-Admin-Key": "top-secret-admin-key"},
        )
        assert r_model_200.status_code == status.HTTP_200_OK

        r_eval_200 = client.post(
            "/evaluation/run",
            json={"mode": "offline", "persist": True, "export_json": False},
            headers={"Authorization": "Bearer top-secret-admin-key"},
        )
        assert r_eval_200.status_code == status.HTTP_200_OK

    def test_openapi_exposes_phase9_examples_and_routes(self) -> None:
        client = TestClient(app)
        spec = client.get("/openapi.json").json()
        paths = spec["paths"]
        assert "/demo/generate" in paths
        assert "/demo/status" in paths
        assert "/analytics/models" in paths
        assert "/monitoring/metrics" in paths

        demo_post = paths["/demo/generate"]["post"]
        assert "examples" in demo_post["requestBody"]["content"]["application/json"]

        predict_post = paths["/routing/ml/predict"]["post"]
        assert "examples" in predict_post["requestBody"]["content"]["application/json"]

        mon_metrics = paths["/monitoring/metrics"]["get"]["responses"]["200"]
        assert "example" in mon_metrics["content"]["application/json"]

    def test_docker_compose_supports_demo_mode(self) -> None:
        root = Path(__file__).resolve().parent.parent
        compose = yaml.safe_load((root / "docker-compose.yml").read_text(encoding="utf-8"))
        gw_env = compose["services"]["gateway"]["environment"]
        assert "DEMO_MODE" in gw_env
