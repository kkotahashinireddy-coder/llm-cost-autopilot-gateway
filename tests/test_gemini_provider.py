"""
Tests for the Gemini provider service and its HTTP endpoint.

Organisation:
  • TestGeminiProviderUnit        — Pure unit tests; SDK is fully mocked.
  • TestGeminiGenerateEndpoint    — HTTP-level tests via TestClient; provider mocked.
  • TestGeminiIntegration         — Live-API test; auto-skipped when GEMINI_API_KEY
                                   is absent.
"""
from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import status
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import app
from app.providers.gemini import (
    GeminiAPIError,
    GeminiConfigError,
    GeminiError,
    GeminiProvider,
    GeminiResponse,
    GeminiTimeoutError,
)


# --------------------------------------------------------------------------- #
# Helpers / Fixtures                                                           #
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def client() -> TestClient:
    """Return a TestClient bound to the application."""
    return TestClient(app, raise_server_exceptions=False)


def _make_settings(**overrides: Any) -> Settings:
    """Build a Settings instance with sensible test defaults."""
    defaults: dict[str, Any] = {
        "gemini_api_key": "test-key-not-real",
        "gemini_model": "gemini-3.5-flash",
        "gemini_timeout": 10.0,
        "gemini_max_output_tokens": 256,
        "environment": "testing",
    }
    defaults.update(overrides)
    return Settings(**defaults)


def _fake_sdk_response(
    text: str = "Hello from Gemini!",
    prompt_tokens: int = 5,
    candidate_tokens: int = 8,
    total_tokens: int = 13,
) -> MagicMock:
    """Create a mock object that behaves like ``genai_types.GenerateContentResponse``."""
    usage = MagicMock()
    usage.prompt_token_count = prompt_tokens
    usage.candidates_token_count = candidate_tokens
    usage.total_token_count = total_tokens

    response = MagicMock()
    response.text = text
    response.usage_metadata = usage
    return response


# --------------------------------------------------------------------------- #
# TestGeminiProviderUnit                                                       #
# --------------------------------------------------------------------------- #
class TestGeminiProviderUnit:
    """Unit tests for GeminiProvider with mocked SDK calls."""

    def test_satisfies_base_provider_protocol(self) -> None:
        """Verify GeminiProvider implements BaseProvider."""
        from app.providers.base import BaseProvider

        settings = _make_settings()
        provider = GeminiProvider(settings=settings)
        assert isinstance(provider, BaseProvider)

    @pytest.mark.asyncio
    async def test_generate_returns_response(self) -> None:
        """Happy path: generate() returns a GeminiResponse with text and usage."""
        settings = _make_settings()
        provider = GeminiProvider(settings=settings)

        fake_resp = _fake_sdk_response(text="Mocked answer", prompt_tokens=3)

        with patch.object(provider, "_get_client") as mock_client_fn:
            mock_client = MagicMock()
            mock_client.aio.models.generate_content = AsyncMock(return_value=fake_resp)
            mock_client_fn.return_value = mock_client

            result = await provider.generate("Test prompt")

        assert isinstance(result, GeminiResponse)
        assert result.text == "Mocked answer"
        assert result.model == "gemini-3.5-flash"
        assert result.prompt_token_count == 3

    @pytest.mark.asyncio
    async def test_generate_respects_model_override(self) -> None:
        """When caller passes model=, that model is used instead of the default."""
        settings = _make_settings()
        provider = GeminiProvider(settings=settings)
        fake_resp = _fake_sdk_response()

        with patch.object(provider, "_get_client") as mock_client_fn:
            mock_client = MagicMock()
            mock_gen = AsyncMock(return_value=fake_resp)
            mock_client.aio.models.generate_content = mock_gen
            mock_client_fn.return_value = mock_client

            result = await provider.generate("hi", model="gemini-2.5-pro")

        assert result.model == "gemini-2.5-pro"
        call_kwargs = mock_gen.call_args
        assert call_kwargs.kwargs.get("model") == "gemini-2.5-pro" or \
               (call_kwargs.args and call_kwargs.args[0] == "gemini-2.5-pro")

    @pytest.mark.asyncio
    async def test_generate_raises_config_error_when_key_missing(self) -> None:
        """If GEMINI_API_KEY is None, generate() should raise GeminiConfigError."""
        settings = _make_settings(gemini_api_key=None)
        provider = GeminiProvider(settings=settings)

        with pytest.raises(GeminiConfigError, match="GEMINI_API_KEY"):
            await provider.generate("Will fail")

    @pytest.mark.asyncio
    async def test_generate_raises_timeout_error(self) -> None:
        """httpx.TimeoutException maps to GeminiTimeoutError."""
        import httpx

        settings = _make_settings()
        provider = GeminiProvider(settings=settings)

        with patch.object(provider, "_get_client") as mock_client_fn:
            mock_client = MagicMock()
            mock_client.aio.models.generate_content = AsyncMock(
                side_effect=httpx.ReadTimeout("timed out"),
            )
            mock_client_fn.return_value = mock_client

            with pytest.raises(GeminiTimeoutError):
                await provider.generate("slow prompt")

    @pytest.mark.asyncio
    async def test_generate_raises_api_error_on_client_error(self) -> None:
        """SDK ClientError (4xx) maps to GeminiAPIError."""
        from google.genai import errors as genai_errors

        settings = _make_settings()
        provider = GeminiProvider(settings=settings)

        with patch.object(provider, "_get_client") as mock_client_fn:
            mock_client = MagicMock()
            mock_client.aio.models.generate_content = AsyncMock(
                side_effect=genai_errors.ClientError(
                    400, {"error": {"message": "bad request"}},
                ),
            )
            mock_client_fn.return_value = mock_client

            with pytest.raises(GeminiAPIError):
                await provider.generate("bad prompt")

    @pytest.mark.asyncio
    async def test_generate_raises_api_error_on_server_error(self) -> None:
        """SDK ServerError (5xx) maps to GeminiAPIError."""
        from google.genai import errors as genai_errors

        settings = _make_settings()
        provider = GeminiProvider(settings=settings)

        with patch.object(provider, "_get_client") as mock_client_fn:
            mock_client = MagicMock()
            mock_client.aio.models.generate_content = AsyncMock(
                side_effect=genai_errors.ServerError(
                    500, {"error": {"message": "internal error"}},
                ),
            )
            mock_client_fn.return_value = mock_client

            with pytest.raises(GeminiAPIError):
                await provider.generate("prompt")

    @pytest.mark.asyncio
    async def test_generate_raises_generic_error_on_unexpected(self) -> None:
        """Any unknown exception is wrapped in GeminiError."""
        settings = _make_settings()
        provider = GeminiProvider(settings=settings)

        with patch.object(provider, "_get_client") as mock_client_fn:
            mock_client = MagicMock()
            mock_client.aio.models.generate_content = AsyncMock(
                side_effect=RuntimeError("something weird"),
            )
            mock_client_fn.return_value = mock_client

            with pytest.raises(GeminiError, match="Unexpected error"):
                await provider.generate("prompt")

    @pytest.mark.asyncio
    async def test_context_manager_closes_client(self) -> None:
        """Using 'async with' should call close() on exit."""
        settings = _make_settings()
        provider = GeminiProvider(settings=settings)
        provider.close = AsyncMock()  # type: ignore[method-assign]

        async with provider:
            pass

        provider.close.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_response_handles_missing_usage_metadata(self) -> None:
        """When usage_metadata is absent, token counts should be None."""
        settings = _make_settings()
        provider = GeminiProvider(settings=settings)

        fake_resp = MagicMock()
        fake_resp.text = "No usage"
        fake_resp.usage_metadata = None

        with patch.object(provider, "_get_client") as mock_client_fn:
            mock_client = MagicMock()
            mock_client.aio.models.generate_content = AsyncMock(return_value=fake_resp)
            mock_client_fn.return_value = mock_client

            result = await provider.generate("prompt")

        assert result.prompt_token_count is None
        assert result.candidates_token_count is None
        assert result.total_token_count is None


# --------------------------------------------------------------------------- #
# TestGeminiGenerateEndpoint                                                   #
# --------------------------------------------------------------------------- #
class TestGeminiGenerateEndpoint:
    """HTTP-level tests for POST /providers/gemini/generate (provider mocked)."""

    def test_successful_generation(self, client: TestClient) -> None:
        """200 OK with valid prompt and mocked provider."""
        fake_result = GeminiResponse(
            text="Mocked text",
            model="gemini-3.5-flash",
            prompt_token_count=5,
            candidates_token_count=10,
            total_token_count=15,
        )

        with patch(
            "app.api.providers.GeminiProvider"
        ) as MockProvider:
            instance = AsyncMock()
            instance.generate = AsyncMock(return_value=fake_result)
            # Make it work as async context manager
            MockProvider.return_value.__aenter__ = AsyncMock(return_value=instance)
            MockProvider.return_value.__aexit__ = AsyncMock(return_value=False)

            response = client.post(
                "/providers/gemini/generate",
                json={"prompt": "Hello, Gemini!"},
            )

        assert response.status_code == status.HTTP_200_OK
        body = response.json()
        assert body["text"] == "Mocked text"
        assert body["model"] == "gemini-3.5-flash"
        assert body["usage"]["prompt_tokens"] == 5
        assert body["usage"]["candidate_tokens"] == 10
        assert body["usage"]["total_tokens"] == 15
        assert "latency_ms" in body
        assert body["latency_ms"] >= 0

    def test_empty_prompt_returns_422(self, client: TestClient) -> None:
        """Validation rejects an empty prompt."""
        response = client.post(
            "/providers/gemini/generate",
            json={"prompt": ""},
        )
        assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY

    def test_missing_prompt_returns_422(self, client: TestClient) -> None:
        """Validation rejects a missing prompt field."""
        response = client.post(
            "/providers/gemini/generate",
            json={},
        )
        assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY

    def test_config_error_returns_503(self, client: TestClient) -> None:
        """When API key is not set, the endpoint returns 503."""
        with patch(
            "app.api.providers.GeminiProvider"
        ) as MockProvider:
            instance = AsyncMock()
            instance.generate = AsyncMock(
                side_effect=GeminiConfigError("GEMINI_API_KEY is not configured."),
            )
            MockProvider.return_value.__aenter__ = AsyncMock(return_value=instance)
            MockProvider.return_value.__aexit__ = AsyncMock(return_value=False)

            response = client.post(
                "/providers/gemini/generate",
                json={"prompt": "test"},
            )

        assert response.status_code == status.HTTP_503_SERVICE_UNAVAILABLE
        assert response.json()["detail"]["error"] == "provider_not_configured"

    def test_timeout_error_returns_504(self, client: TestClient) -> None:
        """When Gemini times out, the endpoint returns 504."""
        with patch(
            "app.api.providers.GeminiProvider"
        ) as MockProvider:
            instance = AsyncMock()
            instance.generate = AsyncMock(
                side_effect=GeminiTimeoutError("Timed out"),
            )
            MockProvider.return_value.__aenter__ = AsyncMock(return_value=instance)
            MockProvider.return_value.__aexit__ = AsyncMock(return_value=False)

            response = client.post(
                "/providers/gemini/generate",
                json={"prompt": "slow"},
            )

        assert response.status_code == status.HTTP_504_GATEWAY_TIMEOUT
        assert response.json()["detail"]["error"] == "provider_timeout"

    def test_api_error_returns_502(self, client: TestClient) -> None:
        """When Gemini API fails, the endpoint returns 502."""
        with patch(
            "app.api.providers.GeminiProvider"
        ) as MockProvider:
            instance = AsyncMock()
            instance.generate = AsyncMock(
                side_effect=GeminiAPIError("Server error", status_code=500),
            )
            MockProvider.return_value.__aenter__ = AsyncMock(return_value=instance)
            MockProvider.return_value.__aexit__ = AsyncMock(return_value=False)

            response = client.post(
                "/providers/gemini/generate",
                json={"prompt": "fail"},
            )

        assert response.status_code == status.HTTP_502_BAD_GATEWAY
        assert response.json()["detail"]["error"] == "provider_api_error"

    def test_generic_error_returns_502(self, client: TestClient) -> None:
        """When an unknown provider error occurs, the endpoint returns 502."""
        with patch(
            "app.api.providers.GeminiProvider"
        ) as MockProvider:
            instance = AsyncMock()
            instance.generate = AsyncMock(
                side_effect=GeminiError("Something broke"),
            )
            MockProvider.return_value.__aenter__ = AsyncMock(return_value=instance)
            MockProvider.return_value.__aexit__ = AsyncMock(return_value=False)

            response = client.post(
                "/providers/gemini/generate",
                json={"prompt": "oops"},
            )

        assert response.status_code == status.HTTP_502_BAD_GATEWAY
        assert response.json()["detail"]["error"] == "provider_error"


# --------------------------------------------------------------------------- #
# TestGeminiIntegration — Live API (auto-skipped without key)                  #
# --------------------------------------------------------------------------- #
_test_settings = Settings()
_HAS_GEMINI_KEY = _test_settings.gemini_api_key is not None

@pytest.mark.skipif(
    not _HAS_GEMINI_KEY,
    reason="GEMINI_API_KEY not set — skipping live integration test.",
)
@pytest.mark.integration
class TestGeminiIntegration:
    """Live integration tests that call the real Gemini API.

    Run with:
        pytest -m integration tests/test_gemini_provider.py -v

    Requires GEMINI_API_KEY to be set in the environment (or .env file).
    """

    @pytest.mark.asyncio
    async def test_real_gemini_generate(self) -> None:
        """Send a real prompt to Gemini and validate the structured response."""
        async with GeminiProvider() as provider:
            result = await provider.generate(
                "Reply with exactly: INTEGRATION_TEST_OK",
                max_output_tokens=256,
                timeout=45.0,
            )

        assert isinstance(result, GeminiResponse)
        assert len(result.text) > 0
        assert result.model is not None
        # Token counts should be populated on a real call
        assert result.prompt_token_count is not None
        assert result.prompt_token_count > 0
