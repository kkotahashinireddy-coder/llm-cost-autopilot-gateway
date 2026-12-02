"""
Unit tests verifying that provider error categories are assigned correctly.

Both GeminiProvider and OpenAIProvider must categorise SDK/HTTP errors into
the ProviderErrorCategory enum values so that the health tracker and routing
engine can make intelligent decisions (circuit breaking, fallback, retries).

All tests are fully mocked — no real API calls or network activity.
"""
from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import httpx
import openai
import pytest
from google.genai import errors as genai_errors

from app.providers.base import ProviderErrorCategory
from app.providers.gemini import (
    GeminiAPIError,
    GeminiConfigError,
    GeminiProvider,
    GeminiTimeoutError,
)
from app.providers.openai import (
    OpenAIAPIError,
    OpenAIConfigError,
    OpenAIProvider,
    OpenAITimeoutError,
)

# ---------------------------------------------------------------------------#
# Helpers                                                                     #
# ---------------------------------------------------------------------------#


def _make_gemini_settings(key: str = "fake-key") -> MagicMock:
    from pydantic import SecretStr

    settings = MagicMock()
    settings.gemini_api_key = SecretStr(key)
    settings.gemini_model = "gemini-2.0-flash"
    settings.gemini_timeout = 30.0
    settings.gemini_max_output_tokens = 256
    return settings


def _make_openai_settings(key: str = "sk-fake") -> MagicMock:
    from pydantic import SecretStr

    settings = MagicMock()
    settings.openai_api_key = SecretStr(key)
    settings.openai_model = "gpt-4o-mini"
    settings.openai_timeout = 30.0
    settings.openai_max_output_tokens = 256
    return settings


def _make_client_error(code: int, message: str) -> genai_errors.ClientError:
    """Build a real genai ClientError (requires code + response_json)."""
    resp = httpx.Response(code)
    return genai_errors.ClientError(code, {"error": {"message": message}}, resp)


def _make_server_error(code: int, message: str) -> genai_errors.ServerError:
    """Build a real genai ServerError."""
    resp = httpx.Response(code)
    return genai_errors.ServerError(code, {"error": {"message": message}}, resp)


def _make_openai_status_error(
    status_code: int, message: str, error_code: str = ""
) -> openai.APIStatusError:
    """Build a real openai APIStatusError with a minimal httpx request/response."""
    req = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    resp = httpx.Response(status_code, request=req)
    return openai.APIStatusError(
        message,
        response=resp,
        body={"error": {"message": message, "code": error_code}},
    )


# ---------------------------------------------------------------------------#
# GeminiProvider error categorisation                                         #
# ---------------------------------------------------------------------------#


class TestGeminiErrorCategories:
    @pytest.fixture()
    def provider(self) -> GeminiProvider:
        p = GeminiProvider(settings=_make_gemini_settings())
        # Pre-inject a mock client so _get_client() doesn't attempt a real connection
        mock_client = MagicMock()
        p._client = mock_client
        return p

    @pytest.mark.asyncio
    async def test_timeout_raises_gemini_timeout_error(self, provider: GeminiProvider) -> None:
        provider._client.aio.models.generate_content = AsyncMock(
            side_effect=httpx.ReadTimeout("timed out")
        )
        with pytest.raises(GeminiTimeoutError) as exc_info:
            await provider.generate("prompt")
        assert exc_info.value.category == ProviderErrorCategory.TIMEOUT
        assert exc_info.value.is_retryable is True

    @pytest.mark.asyncio
    async def test_connect_error_categorised_as_network_error(self, provider: GeminiProvider) -> None:
        provider._client.aio.models.generate_content = AsyncMock(
            side_effect=httpx.ConnectError("connection refused")
        )
        with pytest.raises(GeminiAPIError) as exc_info:
            await provider.generate("prompt")
        err = exc_info.value
        assert err.category == ProviderErrorCategory.NETWORK_ERROR
        assert err.is_retryable is True

    @pytest.mark.asyncio
    async def test_client_error_401_categorised_as_authentication_error(
        self, provider: GeminiProvider
    ) -> None:
        provider._client.aio.models.generate_content = AsyncMock(
            side_effect=_make_client_error(401, "api_key_invalid")
        )
        with pytest.raises(GeminiAPIError) as exc_info:
            await provider.generate("prompt")
        assert exc_info.value.category == ProviderErrorCategory.AUTHENTICATION_ERROR
        assert exc_info.value.is_retryable is False

    @pytest.mark.asyncio
    async def test_client_error_403_categorised_as_authentication_error(
        self, provider: GeminiProvider
    ) -> None:
        provider._client.aio.models.generate_content = AsyncMock(
            side_effect=_make_client_error(403, "api_key_invalid: permission denied")
        )
        with pytest.raises(GeminiAPIError) as exc_info:
            await provider.generate("prompt")
        assert exc_info.value.category == ProviderErrorCategory.AUTHENTICATION_ERROR

    @pytest.mark.asyncio
    async def test_client_error_resource_exhausted_categorised_as_quota(
        self, provider: GeminiProvider
    ) -> None:
        provider._client.aio.models.generate_content = AsyncMock(
            side_effect=_make_client_error(429, "resource_exhausted: quota exceeded")
        )
        with pytest.raises(GeminiAPIError) as exc_info:
            await provider.generate("prompt")
        assert exc_info.value.category == ProviderErrorCategory.INSUFFICIENT_QUOTA
        assert exc_info.value.is_retryable is False

    @pytest.mark.asyncio
    async def test_client_error_404_model_not_found_categorised_as_invalid_model(
        self, provider: GeminiProvider
    ) -> None:
        provider._client.aio.models.generate_content = AsyncMock(
            side_effect=_make_client_error(404, "not found: model does not exist")
        )
        with pytest.raises(GeminiAPIError) as exc_info:
            await provider.generate("prompt")
        assert exc_info.value.category == ProviderErrorCategory.INVALID_MODEL
        assert exc_info.value.is_retryable is False

    @pytest.mark.asyncio
    async def test_server_error_categorised_as_server_error_and_retryable(
        self, provider: GeminiProvider
    ) -> None:
        provider._client.aio.models.generate_content = AsyncMock(
            side_effect=_make_server_error(500, "Internal server error")
        )
        with pytest.raises(GeminiAPIError) as exc_info:
            await provider.generate("prompt")
        err = exc_info.value
        assert err.category == ProviderErrorCategory.SERVER_ERROR
        assert err.is_retryable is True

    @pytest.mark.asyncio
    async def test_config_error_raised_when_key_missing(self) -> None:
        settings = MagicMock()
        settings.gemini_api_key = None
        settings.gemini_model = "gemini-2.0-flash"
        settings.gemini_timeout = 30.0
        settings.gemini_max_output_tokens = 256

        provider = GeminiProvider(settings=settings)
        with pytest.raises(GeminiConfigError) as exc_info:
            await provider.generate("prompt")
        assert exc_info.value.category == ProviderErrorCategory.NOT_CONFIGURED

    @pytest.mark.asyncio
    async def test_config_error_raised_when_key_is_empty(self) -> None:
        from pydantic import SecretStr

        settings = MagicMock()
        settings.gemini_api_key = SecretStr("   ")  # whitespace only
        settings.gemini_model = "gemini-2.0-flash"
        settings.gemini_timeout = 30.0
        settings.gemini_max_output_tokens = 256

        provider = GeminiProvider(settings=settings)
        with pytest.raises(GeminiConfigError) as exc_info:
            await provider.generate("prompt")
        assert exc_info.value.category == ProviderErrorCategory.NOT_CONFIGURED


# ---------------------------------------------------------------------------#
# OpenAIProvider error categorisation                                         #
# ---------------------------------------------------------------------------#


class TestOpenAIErrorCategories:
    @pytest.fixture()
    def provider(self) -> OpenAIProvider:
        p = OpenAIProvider(settings=_make_openai_settings())
        # Pre-inject a mock client
        mock_client = MagicMock()
        p._client = mock_client
        return p

    @pytest.mark.asyncio
    async def test_timeout_raises_openai_timeout_error(self, provider: OpenAIProvider) -> None:
        provider._client.chat.completions.create = AsyncMock(
            side_effect=openai.APITimeoutError(request=MagicMock())
        )
        with pytest.raises(OpenAITimeoutError) as exc_info:
            await provider.generate("prompt")
        assert exc_info.value.category == ProviderErrorCategory.TIMEOUT
        assert exc_info.value.is_retryable is True

    @pytest.mark.asyncio
    async def test_401_categorised_as_authentication_error(self, provider: OpenAIProvider) -> None:
        provider._client.chat.completions.create = AsyncMock(
            side_effect=_make_openai_status_error(401, "Invalid API key", "invalid_api_key")
        )
        with pytest.raises(OpenAIAPIError) as exc_info:
            await provider.generate("prompt")
        err = exc_info.value
        assert err.category == ProviderErrorCategory.AUTHENTICATION_ERROR
        assert err.is_retryable is False

    @pytest.mark.asyncio
    async def test_insufficient_quota_message_categorised_as_quota(self, provider: OpenAIProvider) -> None:
        provider._client.chat.completions.create = AsyncMock(
            side_effect=_make_openai_status_error(
                402,
                "insufficient_quota: You have exhausted your credit balance",
                "insufficient_quota",
            )
        )
        with pytest.raises(OpenAIAPIError) as exc_info:
            await provider.generate("prompt")
        assert exc_info.value.category == ProviderErrorCategory.INSUFFICIENT_QUOTA
        assert exc_info.value.is_retryable is False

    @pytest.mark.asyncio
    async def test_billing_message_categorised_as_quota(self, provider: OpenAIProvider) -> None:
        provider._client.chat.completions.create = AsyncMock(
            side_effect=_make_openai_status_error(
                400,
                "You exceeded your current quota. Please check your billing",
                "",
            )
        )
        with pytest.raises(OpenAIAPIError) as exc_info:
            await provider.generate("prompt")
        assert exc_info.value.category == ProviderErrorCategory.INSUFFICIENT_QUOTA

    @pytest.mark.asyncio
    async def test_429_rate_limit_categorised_correctly(self, provider: OpenAIProvider) -> None:
        provider._client.chat.completions.create = AsyncMock(
            side_effect=_make_openai_status_error(429, "Rate limit exceeded", "rate_limit_exceeded")
        )
        with pytest.raises(OpenAIAPIError) as exc_info:
            await provider.generate("prompt")
        err = exc_info.value
        assert err.category == ProviderErrorCategory.RATE_LIMIT
        assert err.is_retryable is True

    @pytest.mark.asyncio
    async def test_404_model_not_found_categorised_as_invalid_model(self, provider: OpenAIProvider) -> None:
        provider._client.chat.completions.create = AsyncMock(
            side_effect=_make_openai_status_error(404, "The model does not exist", "model_not_found")
        )
        with pytest.raises(OpenAIAPIError) as exc_info:
            await provider.generate("prompt")
        err = exc_info.value
        assert err.category == ProviderErrorCategory.INVALID_MODEL
        assert err.is_retryable is False

    @pytest.mark.asyncio
    async def test_500_server_error_categorised_and_retryable(self, provider: OpenAIProvider) -> None:
        provider._client.chat.completions.create = AsyncMock(
            side_effect=_make_openai_status_error(500, "Internal server error", "server_error")
        )
        with pytest.raises(OpenAIAPIError) as exc_info:
            await provider.generate("prompt")
        err = exc_info.value
        assert err.category == ProviderErrorCategory.SERVER_ERROR
        assert err.is_retryable is True

    @pytest.mark.asyncio
    async def test_connection_error_categorised_as_network_error(self, provider: OpenAIProvider) -> None:
        provider._client.chat.completions.create = AsyncMock(
            side_effect=openai.APIConnectionError(request=MagicMock())
        )
        with pytest.raises(OpenAIAPIError) as exc_info:
            await provider.generate("prompt")
        err = exc_info.value
        assert err.category == ProviderErrorCategory.NETWORK_ERROR
        assert err.is_retryable is True

    @pytest.mark.asyncio
    async def test_config_error_raised_when_key_missing(self) -> None:
        settings = MagicMock()
        settings.openai_api_key = None
        settings.openai_model = "gpt-4o-mini"
        settings.openai_timeout = 30.0
        settings.openai_max_output_tokens = 256

        provider = OpenAIProvider(settings=settings)
        with pytest.raises(OpenAIConfigError) as exc_info:
            await provider.generate("prompt")
        assert exc_info.value.category == ProviderErrorCategory.NOT_CONFIGURED

    @pytest.mark.asyncio
    async def test_config_error_raised_when_key_is_empty(self) -> None:
        from pydantic import SecretStr

        settings = MagicMock()
        settings.openai_api_key = SecretStr("  ")
        settings.openai_model = "gpt-4o-mini"
        settings.openai_timeout = 30.0
        settings.openai_max_output_tokens = 256

        provider = OpenAIProvider(settings=settings)
        with pytest.raises(OpenAIConfigError) as exc_info:
            await provider.generate("prompt")
        assert exc_info.value.category == ProviderErrorCategory.NOT_CONFIGURED


# ---------------------------------------------------------------------------#
# Exception class sanity checks                                               #
# ---------------------------------------------------------------------------#


class TestExceptionClassInheritance:
    """Verify exception hierarchy so callers can catch at any level."""

    def test_gemini_config_error_is_gemini_error_and_provider_exception(self) -> None:
        from app.providers.base import ProviderException
        from app.providers.gemini import GeminiError

        err = GeminiConfigError("no key")
        assert isinstance(err, GeminiError)
        assert isinstance(err, ProviderException)
        assert isinstance(err, Exception)

    def test_gemini_timeout_error_is_gemini_error(self) -> None:
        from app.providers.gemini import GeminiError

        err = GeminiTimeoutError("timed out")
        assert isinstance(err, GeminiError)
        assert err.is_retryable is True

    def test_gemini_api_error_carries_category(self) -> None:
        err = GeminiAPIError(
            "quota",
            status_code=429,
            category=ProviderErrorCategory.INSUFFICIENT_QUOTA,
            is_retryable=False,
        )
        assert err.category == ProviderErrorCategory.INSUFFICIENT_QUOTA
        assert err.status_code == 429
        assert err.is_retryable is False

    def test_openai_config_error_is_openai_error_and_provider_exception(self) -> None:
        from app.providers.base import ProviderException
        from app.providers.openai import OpenAIError

        err = OpenAIConfigError("no key")
        assert isinstance(err, OpenAIError)
        assert isinstance(err, ProviderException)

    def test_openai_api_error_carries_category_and_status_code(self) -> None:
        err = OpenAIAPIError(
            "auth failed",
            status_code=401,
            category=ProviderErrorCategory.AUTHENTICATION_ERROR,
            is_retryable=False,
        )
        assert err.category == ProviderErrorCategory.AUTHENTICATION_ERROR
        assert err.status_code == 401
        assert err.provider == "openai"
