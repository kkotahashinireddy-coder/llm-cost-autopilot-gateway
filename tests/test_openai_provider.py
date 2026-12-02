"""
Tests for the OpenAI provider service and its HTTP endpoint.

Organisation:
  • TestOpenAIProviderUnit        — Pure unit tests; OpenAI SDK is fully mocked.
  • TestOpenAIGenerateEndpoint    — HTTP-level tests via TestClient; provider mocked.
  • TestOpenAIIntegration         — Live-API test; auto-skipped when OPENAI_API_KEY
                                   is absent.
"""
from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import openai
import pytest
from fastapi import status
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import app
from app.providers.base import BaseProvider, ProviderResponse
from app.providers.openai import (
    OpenAIAPIError,
    OpenAIConfigError,
    OpenAIError,
    OpenAIProvider,
    OpenAIResponse,
    OpenAITimeoutError,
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
        "openai_api_key": "test-openai-key-not-real",
        "openai_model": "gpt-4o-mini",
        "openai_timeout": 10.0,
        "openai_max_output_tokens": 256,
        "environment": "testing",
    }
    defaults.update(overrides)
    return Settings(**defaults)


def _fake_chat_completion(
    text: str = "Hello from OpenAI!",
    prompt_tokens: int = 6,
    completion_tokens: int = 12,
    total_tokens: int = 18,
) -> MagicMock:
    """Create a mock object that mimics an OpenAI ChatCompletion."""
    usage = MagicMock()
    usage.prompt_tokens = prompt_tokens
    usage.completion_tokens = completion_tokens
    usage.total_tokens = total_tokens

    choice = MagicMock()
    choice.message = MagicMock()
    choice.message.content = text

    response = MagicMock()
    response.choices = [choice]
    response.usage = usage
    return response


# --------------------------------------------------------------------------- #
# TestOpenAIProviderUnit                                                      #
# --------------------------------------------------------------------------- #
class TestOpenAIProviderUnit:
    """Unit tests for OpenAIProvider with mocked SDK calls."""

    def test_satisfies_base_provider_protocol(self) -> None:
        """Verify OpenAIProvider implements BaseProvider."""
        settings = _make_settings()
        provider = OpenAIProvider(settings=settings)
        assert isinstance(provider, BaseProvider)

    @pytest.mark.asyncio
    async def test_generate_returns_response(self) -> None:
        """Happy path: generate() returns an OpenAIResponse with text and usage."""
        settings = _make_settings()
        provider = OpenAIProvider(settings=settings)
        fake_resp = _fake_chat_completion(text="Mocked GPT answer", prompt_tokens=4)

        with patch.object(provider, "_get_client") as mock_client_fn:
            mock_client = MagicMock()
            mock_client.chat.completions.create = AsyncMock(return_value=fake_resp)
            mock_client_fn.return_value = mock_client

            result = await provider.generate("Test prompt")

        assert isinstance(result, OpenAIResponse)
        assert isinstance(result, ProviderResponse)
        assert result.text == "Mocked GPT answer"
        assert result.model == "gpt-4o-mini"
        assert result.provider == "openai"
        assert result.prompt_token_count == 4
        assert result.candidates_token_count == 12
        assert result.total_token_count == 18

    @pytest.mark.asyncio
    async def test_generate_respects_model_override(self) -> None:
        """When caller passes model=, that model is passed to the SDK."""
        settings = _make_settings()
        provider = OpenAIProvider(settings=settings)
        fake_resp = _fake_chat_completion()

        with patch.object(provider, "_get_client") as mock_client_fn:
            mock_client = MagicMock()
            mock_create = AsyncMock(return_value=fake_resp)
            mock_client.chat.completions.create = mock_create
            mock_client_fn.return_value = mock_client

            result = await provider.generate("hi", model="gpt-4o")

        assert result.model == "gpt-4o"
        call_kwargs = mock_create.call_args.kwargs
        assert call_kwargs.get("model") == "gpt-4o"

    @pytest.mark.asyncio
    async def test_generate_raises_config_error_when_key_missing(self) -> None:
        """If OPENAI_API_KEY is None, generate() raises OpenAIConfigError."""
        settings = _make_settings(openai_api_key=None)
        provider = OpenAIProvider(settings=settings)

        with pytest.raises(OpenAIConfigError, match="OPENAI_API_KEY"):
            await provider.generate("Will fail")

    @pytest.mark.asyncio
    async def test_generate_raises_timeout_error(self) -> None:
        """openai.APITimeoutError maps to OpenAITimeoutError."""
        settings = _make_settings()
        provider = OpenAIProvider(settings=settings)

        with patch.object(provider, "_get_client") as mock_client_fn:
            mock_client = MagicMock()
            mock_client.chat.completions.create = AsyncMock(
                side_effect=openai.APITimeoutError(request=MagicMock()),
            )
            mock_client_fn.return_value = mock_client

            with pytest.raises(OpenAITimeoutError):
                await provider.generate("slow prompt")

    @pytest.mark.asyncio
    async def test_generate_raises_api_error_on_status_error(self) -> None:
        """openai.APIStatusError maps to OpenAIAPIError with status code."""
        settings = _make_settings()
        provider = OpenAIProvider(settings=settings)

        response_mock = MagicMock()
        response_mock.status_code = 401

        with patch.object(provider, "_get_client") as mock_client_fn:
            mock_client = MagicMock()
            mock_client.chat.completions.create = AsyncMock(
                side_effect=openai.APIStatusError(
                    message="Invalid API Key",
                    response=response_mock,
                    body=None,
                ),
            )
            mock_client_fn.return_value = mock_client

            with pytest.raises(OpenAIAPIError) as exc_info:
                await provider.generate("prompt")

            assert exc_info.value.status_code == 401

    @pytest.mark.asyncio
    async def test_generate_raises_api_error_on_connection_error(self) -> None:
        """openai.APIConnectionError maps to OpenAIAPIError."""
        settings = _make_settings()
        provider = OpenAIProvider(settings=settings)

        with patch.object(provider, "_get_client") as mock_client_fn:
            mock_client = MagicMock()
            mock_client.chat.completions.create = AsyncMock(
                side_effect=openai.APIConnectionError(request=MagicMock()),
            )
            mock_client_fn.return_value = mock_client

            with pytest.raises(OpenAIAPIError):
                await provider.generate("prompt")

    @pytest.mark.asyncio
    async def test_generate_raises_generic_error_on_unexpected(self) -> None:
        """Any unknown exception is wrapped in OpenAIError."""
        settings = _make_settings()
        provider = OpenAIProvider(settings=settings)

        with patch.object(provider, "_get_client") as mock_client_fn:
            mock_client = MagicMock()
            mock_client.chat.completions.create = AsyncMock(
                side_effect=RuntimeError("unexpected connection drop"),
            )
            mock_client_fn.return_value = mock_client

            with pytest.raises(OpenAIError, match="Unexpected error"):
                await provider.generate("prompt")

    @pytest.mark.asyncio
    async def test_context_manager_closes_client(self) -> None:
        """Using 'async with' calls close() on exit."""
        settings = _make_settings()
        provider = OpenAIProvider(settings=settings)
        provider.close = AsyncMock()  # type: ignore[method-assign]

        async with provider:
            pass

        provider.close.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_response_handles_missing_usage(self) -> None:
        """When usage is absent, token counts are None."""
        settings = _make_settings()
        provider = OpenAIProvider(settings=settings)

        fake_resp = MagicMock()
        choice = MagicMock()
        choice.message = MagicMock()
        choice.message.content = "Answer without usage"
        fake_resp.choices = [choice]
        fake_resp.usage = None

        with patch.object(provider, "_get_client") as mock_client_fn:
            mock_client = MagicMock()
            mock_client.chat.completions.create = AsyncMock(return_value=fake_resp)
            mock_client_fn.return_value = mock_client

            result = await provider.generate("prompt")

        assert result.text == "Answer without usage"
        assert result.prompt_token_count is None
        assert result.candidates_token_count is None
        assert result.total_token_count is None


# --------------------------------------------------------------------------- #
# TestOpenAIGenerateEndpoint                                                  #
# --------------------------------------------------------------------------- #
class TestOpenAIGenerateEndpoint:
    """HTTP-level tests for POST /providers/openai/generate (provider mocked)."""

    def test_successful_generation(self, client: TestClient) -> None:
        """200 OK with valid prompt and mocked provider."""
        fake_result = OpenAIResponse(
            text="Mocked GPT answer",
            model="gpt-4o-mini",
            prompt_token_count=8,
            candidates_token_count=16,
            total_token_count=24,
        )

        with patch("app.api.providers.OpenAIProvider") as MockProvider:
            instance = AsyncMock()
            instance.generate = AsyncMock(return_value=fake_result)
            MockProvider.return_value.__aenter__ = AsyncMock(return_value=instance)
            MockProvider.return_value.__aexit__ = AsyncMock(return_value=False)

            response = client.post(
                "/providers/openai/generate",
                json={"prompt": "Hello OpenAI!"},
            )

        assert response.status_code == status.HTTP_200_OK
        body = response.json()
        assert body["text"] == "Mocked GPT answer"
        assert body["model"] == "gpt-4o-mini"
        assert body["usage"]["prompt_tokens"] == 8
        assert body["usage"]["candidate_tokens"] == 16
        assert body["usage"]["total_tokens"] == 24
        assert "latency_ms" in body
        assert body["latency_ms"] >= 0

    def test_empty_prompt_returns_422(self, client: TestClient) -> None:
        """Validation rejects empty prompt."""
        response = client.post(
            "/providers/openai/generate",
            json={"prompt": ""},
        )
        assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY

    def test_missing_prompt_returns_422(self, client: TestClient) -> None:
        """Validation rejects missing prompt."""
        response = client.post(
            "/providers/openai/generate",
            json={},
        )
        assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY

    def test_config_error_returns_503(self, client: TestClient) -> None:
        """When API key is not configured, endpoint returns 503."""
        with patch("app.api.providers.OpenAIProvider") as MockProvider:
            instance = AsyncMock()
            instance.generate = AsyncMock(
                side_effect=OpenAIConfigError("OPENAI_API_KEY is not configured."),
            )
            MockProvider.return_value.__aenter__ = AsyncMock(return_value=instance)
            MockProvider.return_value.__aexit__ = AsyncMock(return_value=False)

            response = client.post(
                "/providers/openai/generate",
                json={"prompt": "test"},
            )

        assert response.status_code == status.HTTP_503_SERVICE_UNAVAILABLE
        assert response.json()["detail"]["error"] == "provider_not_configured"

    def test_timeout_error_returns_504(self, client: TestClient) -> None:
        """When OpenAI times out, endpoint returns 504."""
        with patch("app.api.providers.OpenAIProvider") as MockProvider:
            instance = AsyncMock()
            instance.generate = AsyncMock(
                side_effect=OpenAITimeoutError("Timed out"),
            )
            MockProvider.return_value.__aenter__ = AsyncMock(return_value=instance)
            MockProvider.return_value.__aexit__ = AsyncMock(return_value=False)

            response = client.post(
                "/providers/openai/generate",
                json={"prompt": "slow"},
            )

        assert response.status_code == status.HTTP_504_GATEWAY_TIMEOUT
        assert response.json()["detail"]["error"] == "provider_timeout"

    def test_api_error_returns_502(self, client: TestClient) -> None:
        """When OpenAI API returns an error, endpoint returns 502."""
        with patch("app.api.providers.OpenAIProvider") as MockProvider:
            instance = AsyncMock()
            instance.generate = AsyncMock(
                side_effect=OpenAIAPIError("Rate limit exceeded", status_code=429),
            )
            MockProvider.return_value.__aenter__ = AsyncMock(return_value=instance)
            MockProvider.return_value.__aexit__ = AsyncMock(return_value=False)

            response = client.post(
                "/providers/openai/generate",
                json={"prompt": "fail"},
            )

        assert response.status_code == status.HTTP_502_BAD_GATEWAY
        assert response.json()["detail"]["error"] == "provider_api_error"

    def test_generic_error_returns_502(self, client: TestClient) -> None:
        """When an unknown error occurs, endpoint returns 502."""
        with patch("app.api.providers.OpenAIProvider") as MockProvider:
            instance = AsyncMock()
            instance.generate = AsyncMock(
                side_effect=OpenAIError("Unexpected issue"),
            )
            MockProvider.return_value.__aenter__ = AsyncMock(return_value=instance)
            MockProvider.return_value.__aexit__ = AsyncMock(return_value=False)

            response = client.post(
                "/providers/openai/generate",
                json={"prompt": "oops"},
            )

        assert response.status_code == status.HTTP_502_BAD_GATEWAY
        assert response.json()["detail"]["error"] == "provider_error"


# --------------------------------------------------------------------------- #
# TestOpenAIIntegration — Live API (auto-skipped without key)                 #
# --------------------------------------------------------------------------- #
_test_settings = Settings()
_HAS_OPENAI_KEY = _test_settings.openai_api_key is not None


@pytest.mark.skipif(
    not _HAS_OPENAI_KEY,
    reason="OPENAI_API_KEY not set — skipping live OpenAI integration test.",
)
@pytest.mark.integration
class TestOpenAIIntegration:
    """Live integration test for OpenAI API.

    Run with:
        pytest -m integration tests/test_openai_provider.py -v
    """

    @pytest.mark.asyncio
    async def test_real_openai_generate(self) -> None:
        """Send a real prompt to OpenAI and validate the structured response."""
        async with OpenAIProvider() as provider:
            result = await provider.generate(
                "Reply with exactly: INTEGRATION_TEST_OK",
                max_output_tokens=32,
            )

        assert isinstance(result, OpenAIResponse)
        assert len(result.text) > 0
        assert result.model is not None
        assert result.provider == "openai"
        assert result.prompt_token_count is not None
