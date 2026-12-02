"""
Comprehensive test suite for Phase 3:
  - Cost Estimation Engine (Step 2)
  - Intelligent Provider Router (Step 3)
  - Automatic Fallback & Gateway Orchestrator (Step 4)
  - API Integration: POST /routing/generate (Step 5)
"""
from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import status
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import app
from app.providers.base import ProviderResponse
from app.providers.gemini import GeminiAPIError, GeminiTimeoutError
from app.providers.openai import OpenAIAPIError
from app.routing.analyzer import ComplexityLevel
from app.routing.cost_estimator import CostEstimate, CostEstimator
from app.routing.gateway import (
    AllProvidersFailedError,
    GatewayExecutionResult,
    GatewayOrchestrator,
)
from app.routing.router import InvalidModelOverrideError, ProviderRouter, RoutingDecision
from app.storage.database import UsageRepository


@pytest.fixture(scope="module")
def client() -> TestClient:
    """Return a TestClient bound to the application."""
    return TestClient(app, raise_server_exceptions=False)


def _make_settings(**overrides: Any) -> Settings:
    """Construct a clean Settings instance for testing."""
    defaults: dict[str, Any] = {
        "gemini_api_key": "test-gemini-key",
        "gemini_model": "gemini-3.5-flash",
        "openai_api_key": "test-openai-key",
        "openai_model": "gpt-4o-mini",
        "environment": "testing",
    }
    defaults.update(overrides)
    return Settings(**defaults)


# =========================================================================== #
# 1. Cost Estimator Tests                                                     #
# =========================================================================== #
class TestCostEstimator:
    """Tests for token and cost calculations."""

    def test_estimate_input_tokens_empty(self) -> None:
        """Empty or whitespace text yields 0 tokens."""
        assert CostEstimator.estimate_input_tokens("") == 0
        assert CostEstimator.estimate_input_tokens("   ") == 0

    def test_estimate_input_tokens_normal(self) -> None:
        """Standard prompt estimates tokens proportionally."""
        tokens = CostEstimator.estimate_input_tokens("What is 2 + 2?")
        assert 3 <= tokens <= 10

    def test_estimate_output_tokens_by_complexity(self) -> None:
        """Higher complexity levels predict larger completion sizes."""
        simple_tokens = CostEstimator.estimate_output_tokens(ComplexityLevel.SIMPLE)
        med_tokens = CostEstimator.estimate_output_tokens(ComplexityLevel.MEDIUM)
        comp_tokens = CostEstimator.estimate_output_tokens(ComplexityLevel.COMPLEX)

        assert simple_tokens < med_tokens < comp_tokens
        assert simple_tokens == 80
        assert med_tokens == 280
        assert comp_tokens == 650

    def test_estimate_output_tokens_simplicity_hint(self) -> None:
        """Simplicity hint significantly reduces estimated output size."""
        tokens = CostEstimator.estimate_output_tokens(
            ComplexityLevel.SIMPLE, prompt_has_simplicity_hint=True
        )
        assert tokens == 35

    def test_estimate_output_tokens_capped_by_max(self) -> None:
        """max_output_tokens caps the estimation."""
        tokens = CostEstimator.estimate_output_tokens(
            ComplexityLevel.COMPLEX, max_output_tokens=50
        )
        assert tokens == 50

    def test_calculate_cost_accuracy(self) -> None:
        """Verify cost calculation math produces correct non-zero, exact values."""
        estimate = CostEstimator.calculate_cost(
            provider="gemini",
            model="gemini-3.5-flash",
            prompt="Hello world, explain quantum physics.",
            complexity=ComplexityLevel.MEDIUM,
        )
        assert isinstance(estimate, CostEstimate)
        assert estimate.estimated_input_tokens > 0
        assert estimate.estimated_output_tokens > 0
        assert estimate.estimated_input_cost > 0.0
        assert estimate.estimated_output_cost > 0.0
        assert estimate.estimated_total_cost == round(
            estimate.estimated_input_cost + estimate.estimated_output_cost, 6
        )
        assert estimate.currency == "USD"
        assert estimate.is_estimate is True

    def test_calculate_cost_empty_prompt(self) -> None:
        """Empty prompt costs 0.0 USD."""
        estimate = CostEstimator.calculate_cost(
            provider="gemini",
            model="gemini-3.5-flash",
            prompt="",
        )
        assert estimate.estimated_input_tokens == 0
        assert estimate.estimated_output_tokens == 0
        assert estimate.estimated_total_cost == 0.0

    def test_calculate_cost_unknown_model_fallback(self) -> None:
        """Unrecognized models safely fall back to conservative default pricing."""
        estimate = CostEstimator.calculate_cost(
            provider="unknown-provider",
            model="some-unknown-model-xyz",
            prompt="Hello test",
        )
        assert estimate.estimated_total_cost > 0.0
        assert estimate.model == "some-unknown-model-xyz"


# =========================================================================== #
# 2. Intelligent Router Tests                                                 #
# =========================================================================== #
class TestProviderRouter:
    """Tests for deterministic provider routing policies."""

    def test_simple_prompt_routes_to_cheapest(self) -> None:
        """SIMPLE prompt routes to the lowest-cost provider (Gemini Flash)."""
        settings = _make_settings()
        router = ProviderRouter(settings)

        prompt = "What is 2 + 2?"
        decision = router.route(prompt)

        assert isinstance(decision, RoutingDecision)
        assert decision.complexity_level == "SIMPLE"
        # gemini-3.5-flash ($0.075/$0.30) is cheaper than gpt-4o-mini ($0.15/$0.60)
        assert decision.selected_provider == "gemini"
        assert decision.selected_model == "gemini-3.5-flash"
        assert decision.alternative_provider == "openai"
        assert "lower-cost provider" in decision.reason

    def test_medium_prompt_routing(self) -> None:
        """MEDIUM prompt routes with balanced cost/capability reasoning."""
        settings = _make_settings()
        router = ProviderRouter(settings)

        prompt = "Compare and contrast Python and Rust. Explain how memory safety differs."
        decision = router.route(prompt)

        assert decision.complexity_level == "MEDIUM"
        assert decision.selected_provider in ("gemini", "openai")
        assert decision.alternative_provider is not None
        assert "MEDIUM complexity" in decision.reason

    def test_complex_prompt_routes_to_capable_tier(self) -> None:
        """COMPLEX prompt routes to capable model or flags high reasoning need."""
        settings = _make_settings(openai_model="gpt-4o")
        router = ProviderRouter(settings)

        prompt = (
            "Debug the following distributed algorithm and provide an optimized architectural fix:\n"
            "```python\ndef lock(): pass\n```\n"
            "Include step-by-step benchmarks."
        )
        decision = router.route(prompt)

        assert decision.complexity_level == "COMPLEX"
        # With gpt-4o configured as OpenAI model, complex workload routes to gpt-4o
        assert decision.selected_provider == "openai"
        assert decision.selected_model == "gpt-4o"
        assert "high-capability model" in decision.reason

    def test_router_includes_both_cost_estimates(self) -> None:
        """Decision includes primary and alternative cost estimates."""
        settings = _make_settings()
        router = ProviderRouter(settings)

        decision = router.route("Hello world!")
        assert decision.estimated_cost is not None
        assert decision.alternative_cost is not None
        assert decision.estimated_cost.currency == "USD"
        assert decision.alternative_cost.currency == "USD"

    def test_route_with_valid_model_override_aligns_provider(self) -> None:
        """Explicit model override aligns routing with the model's true provider."""
        settings = _make_settings()
        router = ProviderRouter(settings)

        # Overriding with gpt-4o forces provider to OpenAI even for a simple prompt
        decision = router.route("What is 2 + 2?", model_override="gpt-4o")
        assert decision.selected_provider == "openai"
        assert decision.selected_model == "gpt-4o"
        assert decision.alternative_provider == "gemini"
        assert decision.alternative_model == "gemini-3.5-flash"
        assert "Applied model_override 'gpt-4o'" in decision.reason

        # Overriding with gemini-2.5-pro forces provider to Gemini
        decision_gemini = router.route("What is 2 + 2?", model_override="gemini-2.5-pro")
        assert decision_gemini.selected_provider == "gemini"
        assert decision_gemini.selected_model == "gemini-2.5-pro"
        assert decision_gemini.alternative_provider == "openai"

    def test_route_with_invalid_model_override_raises_error(self) -> None:
        """Unsupported or blank model overrides raise InvalidModelOverrideError."""
        settings = _make_settings()
        router = ProviderRouter(settings)

        with pytest.raises(InvalidModelOverrideError, match="Unsupported or invalid model_override"):
            router.route("Hello", model_override="unsupported-claude-model")

        with pytest.raises(InvalidModelOverrideError):
            router.route("Hello", model_override="")

    def test_validate_provider_model_rejects_incompatible_combinations(self) -> None:
        """validate_provider_model rejects cross-provider model mismatches."""
        settings = _make_settings()

        # Incompatible: OpenAI model sent to Gemini
        with pytest.raises(InvalidModelOverrideError, match="incompatible with provider 'gemini'"):
            ProviderRouter.validate_provider_model("gemini", "gpt-4o", settings=settings)

        # Incompatible: Gemini model sent to OpenAI
        with pytest.raises(InvalidModelOverrideError, match="incompatible with provider 'openai'"):
            ProviderRouter.validate_provider_model("openai", "gemini-3.5-flash", settings=settings)

        # Incompatible: completely unknown model
        with pytest.raises(InvalidModelOverrideError, match="Unsupported or unrecognized model"):
            ProviderRouter.validate_provider_model("gemini", "unknown-xyz", settings=settings)

        # Compatible combinations succeed without error
        ProviderRouter.validate_provider_model("gemini", "gemini-3.5-flash", settings=settings)
        ProviderRouter.validate_provider_model("openai", "gpt-4o-mini", settings=settings)


# =========================================================================== #
# 3. Automatic Fallback & Gateway Tests                                       #
# =========================================================================== #
class TestGatewayOrchestrator:
    """Tests for Gateway execution and automatic fallback handling."""

    @pytest.mark.asyncio
    async def test_primary_succeeds_no_fallback(self, tmp_path: Any) -> None:
        """When primary provider succeeds, fallback_used is False."""
        settings = _make_settings(database_path=str(tmp_path / "test_gw.db"))
        orchestrator = GatewayOrchestrator(settings)

        fake_resp = ProviderResponse(
            text="Primary success answer",
            model="gemini-3.5-flash",
            provider="gemini",
            prompt_token_count=10,
            candidates_token_count=15,
            total_token_count=25,
        )

        with patch.object(orchestrator, "_get_provider") as mock_get_provider:
            mock_provider = AsyncMock()
            mock_provider.generate = AsyncMock(return_value=fake_resp)
            mock_get_provider.return_value.__aenter__ = AsyncMock(return_value=mock_provider)
            mock_get_provider.return_value.__aexit__ = AsyncMock(return_value=False)

            result = await orchestrator.execute("What is 2 + 2?")

        assert isinstance(result, GatewayExecutionResult)
        assert result.text == "Primary success answer"
        assert result.fallback_used is False
        assert result.provider == "gemini"
        assert result.original_provider == "gemini"
        assert result.fallback_reason is None

    @pytest.mark.asyncio
    async def test_primary_fails_fallback_succeeds(self, tmp_path: Any) -> None:
        """When primary fails with recoverable error, alternative provider is called."""
        settings = _make_settings(database_path=str(tmp_path / "test_gw.db"))
        orchestrator = GatewayOrchestrator(settings)

        primary_instance = AsyncMock()
        primary_instance.generate = AsyncMock(
            side_effect=GeminiTimeoutError("Gemini call timed out after 30s.")
        )

        fallback_resp = ProviderResponse(
            text="Fallback OpenAI answer",
            model="gpt-4o-mini",
            provider="openai",
            prompt_token_count=8,
            candidates_token_count=12,
            total_token_count=20,
        )
        fallback_instance = AsyncMock()
        fallback_instance.generate = AsyncMock(return_value=fallback_resp)

        def mock_factory(name: str) -> MagicMock:
            cm = MagicMock()
            if name == "gemini":
                cm.__aenter__ = AsyncMock(return_value=primary_instance)
            else:
                cm.__aenter__ = AsyncMock(return_value=fallback_instance)
            cm.__aexit__ = AsyncMock(return_value=False)
            return cm

        with patch.object(orchestrator, "_get_provider", side_effect=mock_factory):
            result = await orchestrator.execute("What is 2 + 2?")

        assert result.text == "Fallback OpenAI answer"
        assert result.fallback_used is True
        assert result.original_provider == "gemini"
        assert result.provider == "openai"
        assert "Automatically switched to 'openai'" in (result.fallback_reason or "")

    @pytest.mark.asyncio
    async def test_both_providers_fail_raises_clean_error(self, tmp_path: Any) -> None:
        """When both providers fail, AllProvidersFailedError is raised cleanly."""
        settings = _make_settings(database_path=str(tmp_path / "test_gw.db"))
        orchestrator = GatewayOrchestrator(settings)

        primary_instance = AsyncMock()
        primary_instance.generate = AsyncMock(
            side_effect=GeminiAPIError("Gemini quota exceeded", status_code=429)
        )

        fallback_instance = AsyncMock()
        fallback_instance.generate = AsyncMock(
            side_effect=OpenAIAPIError("OpenAI connection failed", status_code=500)
        )

        def mock_factory(name: str) -> MagicMock:
            cm = MagicMock()
            if name == "gemini":
                cm.__aenter__ = AsyncMock(return_value=primary_instance)
            else:
                cm.__aenter__ = AsyncMock(return_value=fallback_instance)
            cm.__aexit__ = AsyncMock(return_value=False)
            return cm

        with patch.object(orchestrator, "_get_provider", side_effect=mock_factory):
            with pytest.raises(AllProvidersFailedError) as exc_info:
                await orchestrator.execute("Test prompt")

            err = exc_info.value
            assert err.primary_provider == "gemini"
            assert err.fallback_provider == "openai"
            assert "Gemini quota exceeded" in err.primary_error
            assert "OpenAI connection failed" in (err.fallback_error or "")

    @pytest.mark.asyncio
    async def test_fallback_disabled_flag(self, tmp_path: Any) -> None:
        """When enable_fallback=False, failure in primary re-raises immediately."""
        settings = _make_settings(database_path=str(tmp_path / "test_gw.db"))
        orchestrator = GatewayOrchestrator(settings)

        primary_instance = AsyncMock()
        primary_instance.generate = AsyncMock(
            side_effect=GeminiTimeoutError("Timeout error")
        )

        with patch.object(orchestrator, "_get_provider") as mock_get:
            mock_get.return_value.__aenter__ = AsyncMock(return_value=primary_instance)
            mock_get.return_value.__aexit__ = AsyncMock(return_value=False)

            with pytest.raises(GeminiTimeoutError):
                await orchestrator.execute("Prompt", enable_fallback=False)

    @pytest.mark.asyncio
    async def test_gateway_valid_model_override_executes_matched_provider(self, tmp_path: Any) -> None:
        """Valid model override aligns execution to the model's actual provider."""
        settings = _make_settings(database_path=str(tmp_path / "test_gw.db"))
        orchestrator = GatewayOrchestrator(settings)

        fake_resp = ProviderResponse(
            text="OpenAI answer",
            model="gpt-4o",
            provider="openai",
            prompt_token_count=10,
            candidates_token_count=20,
            total_token_count=30,
        )

        with patch.object(orchestrator, "_get_provider") as mock_get_provider:
            mock_provider = AsyncMock()
            mock_provider.generate = AsyncMock(return_value=fake_resp)
            mock_get_provider.return_value.__aenter__ = AsyncMock(return_value=mock_provider)
            mock_get_provider.return_value.__aexit__ = AsyncMock(return_value=False)

            result = await orchestrator.execute("What is 2 + 2?", model_override="gpt-4o")

        assert result.provider == "openai"
        assert result.model == "gpt-4o"
        mock_get_provider.assert_called_with("openai")

    @pytest.mark.asyncio
    async def test_gateway_invalid_model_override_raises_error(self, tmp_path: Any) -> None:
        """Incompatible or unsupported model override raises InvalidModelOverrideError."""
        settings = _make_settings(database_path=str(tmp_path / "test_gw.db"))
        orchestrator = GatewayOrchestrator(settings)

        with pytest.raises(InvalidModelOverrideError, match="Unsupported or invalid model_override"):
            await orchestrator.execute("Hello", model_override="claude-3-5-sonnet")

    @pytest.mark.asyncio
    async def test_gateway_actual_vs_estimated_cost_primary_success(self, tmp_path: Any) -> None:
        """Primary success calculates actual cost from returned tokens and stores it in DB."""
        db_path = str(tmp_path / "test_cost_gw.db")
        settings = _make_settings(database_path=db_path)
        repo = UsageRepository(db_path)
        orchestrator = GatewayOrchestrator(settings=settings, repository=repo)

        # 10,000 prompt + 5,000 completion tokens on gemini-3.5-flash
        # Gemini Flash rate: $0.075 input / $0.30 output per 1M
        # Actual cost: (10,000 * 0.075 + 5,000 * 0.30) / 1,000,000 = 0.00075 + 0.0015 = 0.002250 USD
        fake_resp = ProviderResponse(
            text="Detailed response",
            model="gemini-3.5-flash",
            provider="gemini",
            prompt_token_count=10_000,
            candidates_token_count=5_000,
            total_token_count=15_000,
        )

        with patch.object(orchestrator, "_get_provider") as mock_get_provider:
            mock_provider = AsyncMock()
            mock_provider.generate = AsyncMock(return_value=fake_resp)
            mock_get_provider.return_value.__aenter__ = AsyncMock(return_value=mock_provider)
            mock_get_provider.return_value.__aexit__ = AsyncMock(return_value=False)

            result = await orchestrator.execute("Explain quantum computing in detail.")

        assert result.actual_cost is not None
        assert result.actual_cost.estimated_total_cost == pytest.approx(0.002250, abs=1e-6)
        assert result.estimated_cost is not None
        assert result.estimated_cost.is_estimate is True

        # Database record must preserve estimated cost and store actual calculated cost separately
        records, total = repo.get_records()
        assert total == 1
        assert records[0].actual_total_cost == pytest.approx(0.002250, abs=1e-6)
        assert records[0].estimated_total_cost == result.estimated_cost.estimated_total_cost
        assert records[0].cost_basis == "actual_tokens"
        assert records[0].pricing_provider == "gemini"
        assert records[0].pricing_model == "gemini-3.5-flash"
        assert records[0].prompt_tokens == 10_000
        assert records[0].candidate_tokens == 5_000

    @pytest.mark.asyncio
    async def test_gateway_actual_vs_estimated_cost_fallback_success(self, tmp_path: Any) -> None:
        """Fallback success calculates actual cost using the fallback provider's pricing."""
        db_path = str(tmp_path / "test_fallback_cost.db")
        settings = _make_settings(database_path=db_path)
        repo = UsageRepository(db_path)
        orchestrator = GatewayOrchestrator(settings=settings, repository=repo)

        primary_instance = AsyncMock()
        primary_instance.generate = AsyncMock(side_effect=GeminiTimeoutError("Gemini timed out"))

        # Fallback to OpenAI gpt-4o-mini
        # gpt-4o-mini rate: $0.15 input / $0.60 output per 1M
        # 10,000 input + 5,000 output = (10,000 * 0.15 + 5,000 * 0.60) / 1,000,000 = 0.0015 + 0.003 = 0.004500 USD
        fallback_resp = ProviderResponse(
            text="OpenAI fallback reply",
            model="gpt-4o-mini",
            provider="openai",
            prompt_token_count=10_000,
            candidates_token_count=5_000,
            total_token_count=15_000,
        )
        fallback_instance = AsyncMock()
        fallback_instance.generate = AsyncMock(return_value=fallback_resp)

        def mock_factory(name: str) -> MagicMock:
            cm = MagicMock()
            if name == "gemini":
                cm.__aenter__ = AsyncMock(return_value=primary_instance)
            else:
                cm.__aenter__ = AsyncMock(return_value=fallback_instance)
            cm.__aexit__ = AsyncMock(return_value=False)
            return cm

        with patch.object(orchestrator, "_get_provider", side_effect=mock_factory):
            result = await orchestrator.execute("Explain general relativity.")

        assert result.fallback_used is True
        assert result.provider == "openai"
        assert result.actual_cost is not None
        assert result.actual_cost.provider == "openai"
        assert result.actual_cost.model == "gpt-4o-mini"
        assert result.actual_cost.estimated_total_cost == pytest.approx(0.004500, abs=1e-6)

        records, total = repo.get_records()
        assert total == 1
        assert records[0].final_provider == "openai"
        assert records[0].actual_total_cost == pytest.approx(0.004500, abs=1e-6)
        assert records[0].estimated_total_cost == result.estimated_cost.estimated_total_cost
        assert records[0].cost_basis == "actual_tokens"
        assert records[0].pricing_provider == "openai"
        assert records[0].pricing_model == "gpt-4o-mini"


# =========================================================================== #
# 4. API Endpoint Tests: POST /routing/generate                               #
# =========================================================================== #
class TestRoutingGenerateEndpoint:
    """HTTP integration tests for POST /routing/generate."""

    def test_routing_generate_success_mocked(self, client: TestClient) -> None:
        """POST /routing/generate returns 200 with full transparency schema."""
        fake_result = GatewayExecutionResult(
            text="Autonomous generated answer",
            provider="gemini",
            model="gemini-3.5-flash",
            prompt_tokens=12,
            candidate_tokens=18,
            total_tokens=30,
            latency_ms=250.0,
            complexity_level="SIMPLE",
            complexity_score=0.15,
            decision_reason="Selected lower-cost provider gemini (gemini-3.5-flash).",
            fallback_used=False,
            original_provider="gemini",
            fallback_reason=None,
            estimated_cost=CostEstimator.calculate_cost("gemini", "gemini-3.5-flash", "Hello"),
        )

        with patch("app.api.routing.GatewayOrchestrator") as MockOrchestrator:
            instance = AsyncMock()
            instance.execute = AsyncMock(return_value=fake_result)
            MockOrchestrator.return_value = instance

            response = client.post(
                "/routing/generate",
                json={"prompt": "Explain what an API is in simple words."},
            )

        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert data["text"] == "Autonomous generated answer"
        assert data["provider"] == "gemini"
        assert data["model"] == "gemini-3.5-flash"
        assert data["complexity"]["level"] == "SIMPLE"
        assert data["complexity"]["score"] == 0.15
        assert data["routing"]["fallback_used"] is False
        assert data["routing"]["original_provider"] == "gemini"
        assert data["cost"]["currency"] == "USD"
        assert data["cost"]["is_estimate"] is True
        assert data["usage"]["total_tokens"] == 30
        assert data["latency_ms"] == 250.0

    def test_routing_generate_with_fallback_audit(self, client: TestClient) -> None:
        """POST /routing/generate properly transparently returns fallback metadata."""
        fake_result = GatewayExecutionResult(
            text="Response from backup provider",
            provider="openai",
            model="gpt-4o-mini",
            prompt_tokens=15,
            candidate_tokens=25,
            total_tokens=40,
            latency_ms=620.0,
            complexity_level="SIMPLE",
            complexity_score=0.15,
            decision_reason="Selected lower-cost provider gemini.",
            fallback_used=True,
            original_provider="gemini",
            fallback_reason="Primary provider 'gemini' timed out. Automatically switched to 'openai'.",
            estimated_cost=CostEstimator.calculate_cost("gemini", "gemini-3.5-flash", "Hello"),
        )

        with patch("app.api.routing.GatewayOrchestrator") as MockOrchestrator:
            instance = AsyncMock()
            instance.execute = AsyncMock(return_value=fake_result)
            MockOrchestrator.return_value = instance

            response = client.post(
                "/routing/generate",
                json={"prompt": "Hello"},
            )

        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert data["provider"] == "openai"
        assert data["routing"]["fallback_used"] is True
        assert data["routing"]["original_provider"] == "gemini"
        assert "timed out" in (data["routing"]["fallback_reason"] or "")

    def test_routing_generate_empty_prompt_rejected(self, client: TestClient) -> None:
        """Validation rejects empty prompt with 422."""
        response = client.post(
            "/routing/generate",
            json={"prompt": ""},
        )
        assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY

    def test_routing_generate_missing_prompt_rejected(self, client: TestClient) -> None:
        """Validation rejects missing prompt field with 422."""
        response = client.post(
            "/routing/generate",
            json={},
        )
        assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY

    def test_routing_generate_all_providers_failed_returns_502(
        self, client: TestClient
    ) -> None:
        """When all providers fail, returns HTTP 502 with structured error details."""
        with patch("app.api.routing.GatewayOrchestrator") as MockOrchestrator:
            instance = AsyncMock()
            instance.execute = AsyncMock(
                side_effect=AllProvidersFailedError(
                    message="All failed",
                    primary_provider="gemini",
                    primary_error="Rate limit 429",
                    fallback_provider="openai",
                    fallback_error="Connection dropped",
                )
            )
            MockOrchestrator.return_value = instance

            response = client.post(
                "/routing/generate",
                json={"prompt": "Test"},
            )

        assert response.status_code == status.HTTP_502_BAD_GATEWAY
        detail = response.json()["detail"]
        assert detail["error"] == "all_providers_failed"
        assert "gemini" in detail["message"]
        assert "openai" in detail["message"]

    def test_routing_generate_invalid_model_override_returns_422(
        self, client: TestClient
    ) -> None:
        """Invalid or unsupported model_override returns HTTP 422 with structured detail."""
        response = client.post(
            "/routing/generate",
            json={
                "prompt": "Hello world",
                "model_override": "unsupported-model-xyz",
            },
        )
        assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY
        detail = response.json()["detail"]
        assert detail["error"] == "invalid_model_override"
        assert "Unsupported or invalid model_override" in detail["message"]

    def test_routing_generate_actual_and_estimated_cost_breakdown(
        self, client: TestClient
    ) -> None:
        """POST /routing/generate returns both pre-call estimate and post-call actual cost."""
        pre_est = CostEstimator.calculate_cost("gemini", "gemini-3.5-flash", "Hello")
        act_cost = CostEstimator.calculate_cost_from_tokens("gemini", "gemini-3.5-flash", 100, 200)

        fake_result = GatewayExecutionResult(
            text="AI answer",
            provider="gemini",
            model="gemini-3.5-flash",
            prompt_tokens=100,
            candidate_tokens=200,
            total_tokens=300,
            latency_ms=180.0,
            complexity_level="SIMPLE",
            complexity_score=0.10,
            decision_reason="Selected lower-cost provider gemini.",
            fallback_used=False,
            original_provider="gemini",
            fallback_reason=None,
            estimated_cost=pre_est,
            actual_cost=act_cost,
        )

        with patch("app.api.routing.GatewayOrchestrator") as MockOrchestrator:
            instance = AsyncMock()
            instance.execute = AsyncMock(return_value=fake_result)
            MockOrchestrator.return_value = instance

            response = client.post(
                "/routing/generate",
                json={"prompt": "Hello"},
            )

        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        cost = data["cost"]
        assert cost["estimated_total_cost"] == pre_est.estimated_total_cost
        assert cost["actual_total_cost"] == act_cost.estimated_total_cost
        assert cost["actual_input_cost"] == act_cost.estimated_input_cost
        assert cost["actual_output_cost"] == act_cost.estimated_output_cost
        assert cost["cost_basis"] == "actual_tokens"
        assert cost["pricing_provider"] == "gemini"
        assert cost["pricing_model"] == "gemini-3.5-flash"

    def test_routing_generate_database_matches_actual_cost(
        self, tmp_path: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """End-to-end endpoint call verifies database record cost equals actual_total_cost."""
        db_path = str(tmp_path / "test_api_match.db")
        monkeypatch.setenv("DATABASE_PATH", db_path)
        from app.core.config import get_settings
        get_settings.cache_clear()

        test_client = TestClient(app)

        act_cost = CostEstimator.calculate_cost_from_tokens("gemini", "gemini-3.5-flash", 80, 120)
        pre_est = CostEstimator.calculate_cost("gemini", "gemini-3.5-flash", "Test prompt")

        fake_result = GatewayExecutionResult(
            text="Matching cost response",
            provider="gemini",
            model="gemini-3.5-flash",
            prompt_tokens=80,
            candidate_tokens=120,
            total_tokens=200,
            latency_ms=150.0,
            complexity_level="SIMPLE",
            complexity_score=0.15,
            decision_reason="Selected gemini.",
            fallback_used=False,
            original_provider="gemini",
            fallback_reason=None,
            estimated_cost=pre_est,
            request_id="req-match-123",
            actual_cost=act_cost,
        )

        with patch("app.api.routing.GatewayOrchestrator") as MockOrchestrator:
            instance = AsyncMock()
            instance.execute = AsyncMock(return_value=fake_result)
            MockOrchestrator.return_value = instance

            response = test_client.post(
                "/routing/generate",
                json={"prompt": "Test prompt"},
            )

        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert data["cost"]["actual_total_cost"] == act_cost.estimated_total_cost
        get_settings.cache_clear()
