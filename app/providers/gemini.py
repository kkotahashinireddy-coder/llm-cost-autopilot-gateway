"""
Gemini provider service.

Wraps the official ``google-genai`` SDK to provide a clean async interface
for the rest of the application.

Design decisions:
- A single ``GeminiProvider`` class holds a lazily-created ``genai.Client``.
- The client is created once per provider instance (call ``close()`` to
  release the underlying HTTP session).
- All errors from the SDK are caught, logged, and re-raised as typed
  :class:`GeminiError` subclasses so callers never have to import SDK
  internals.
- The API key is sourced exclusively from :class:`~app.core.config.Settings`
  via ``SecretStr``; the raw value is retrieved with
  ``settings.gemini_api_key.get_secret_value()`` and is never logged,
  serialised, or included in any exception message.
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Final

import httpx
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types

from app.core.config import Settings, get_settings
from app.core.security import redact_secrets
from app.providers.base import ProviderErrorCategory, ProviderException, ProviderResponse

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------#
# Constants                                                                   #
# ---------------------------------------------------------------------------#
_DEFAULT_TIMEOUT_S: Final[float] = 30.0


# ---------------------------------------------------------------------------#
# Typed exceptions                                                             #
# ---------------------------------------------------------------------------#
class GeminiError(ProviderException):
    """Base class for all Gemini provider errors."""

    def __init__(
        self,
        message: str,
        category: ProviderErrorCategory = ProviderErrorCategory.UNKNOWN,
        status_code: int | None = None,
        provider: str = "gemini",
        is_retryable: bool = False,
    ) -> None:
        super().__init__(
            message=message,
            category=category,
            status_code=status_code,
            provider=provider,
            is_retryable=is_retryable,
        )


class GeminiConfigError(GeminiError):
    """Raised when the Gemini provider is not properly configured."""

    def __init__(self, message: str) -> None:
        super().__init__(
            message=message,
            category=ProviderErrorCategory.NOT_CONFIGURED,
            status_code=None,
            is_retryable=False,
        )


class GeminiTimeoutError(GeminiError):
    """Raised when a Gemini API call exceeds the configured timeout."""

    def __init__(self, message: str) -> None:
        super().__init__(
            message=message,
            category=ProviderErrorCategory.TIMEOUT,
            status_code=None,
            is_retryable=True,
        )


class GeminiAPIError(GeminiError):
    """Raised when the Gemini API returns an error response."""

    def __init__(
        self,
        message: str,
        status_code: int | None = None,
        category: ProviderErrorCategory = ProviderErrorCategory.UNKNOWN,
        is_retryable: bool = False,
    ) -> None:
        super().__init__(
            message=message,
            category=category,
            status_code=status_code,
            provider="gemini",
            is_retryable=is_retryable,
        )


# ---------------------------------------------------------------------------#
# Response dataclass                                                           #
# ---------------------------------------------------------------------------#
@dataclass
class GeminiResponse(ProviderResponse):
    """Structured result returned by :meth:`GeminiProvider.generate`."""

    provider: str = field(default="gemini")


# ---------------------------------------------------------------------------#
# Provider service                                                             #
# ---------------------------------------------------------------------------#
class GeminiProvider:
    """Async provider service for the Google Gemini API.

    Typical usage::

        provider = GeminiProvider()          # or GeminiProvider(settings)
        try:
            result = await provider.generate("Hello, world!")
        finally:
            await provider.close()

    Or use it as an async context manager::

        async with GeminiProvider() as provider:
            result = await provider.generate("Summarise this article...")
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings: Settings = settings or get_settings()
        self._client: genai.Client | None = None

    # ---------------------------------------------------------------------- #
    # Lifecycle helpers                                                        #
    # ---------------------------------------------------------------------- #
    def _get_client(self) -> genai.Client:
        """Return (or lazily create) the ``genai.Client``.

        Raises:
            GeminiConfigError: If ``GEMINI_API_KEY`` is not set.
        """
        if self._client is not None:
            return self._client

        if self._settings.gemini_api_key is None or not self._settings.gemini_api_key.get_secret_value().strip():
            raise GeminiConfigError(
                "GEMINI_API_KEY is not configured or is empty. "
                "Set it in your .env file or as an environment variable."
            )

        # Retrieve the raw secret value only here — nowhere else.
        api_key = self._settings.gemini_api_key.get_secret_value()
        self._client = genai.Client(api_key=api_key)
        logger.debug(
            "GeminiProvider: client initialised for model=%s",
            self._settings.gemini_model,
        )
        return self._client

    async def close(self) -> None:
        """Release the underlying HTTP session."""
        if self._client is not None:
            try:
                if hasattr(self._client.aio, "aclose"):
                    await self._client.aio.aclose()
                elif hasattr(self._client.aio, "close"):
                    await self._client.aio.close()
            except Exception:
                logger.debug("GeminiProvider: error during client close (ignored).")
            self._client = None
            logger.debug("GeminiProvider: client closed.")

    async def __aenter__(self) -> GeminiProvider:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()

    # ---------------------------------------------------------------------- #
    # Core generation method                                                   #
    # ---------------------------------------------------------------------- #
    async def generate(
        self,
        prompt: str,
        *,
        model: str | None = None,
        max_output_tokens: int | None = None,
        timeout: float | None = None,
    ) -> GeminiResponse:
        """Send a text prompt to Gemini and return the generated response.

        Args:
            prompt: The user prompt text.
            model: Overrides ``settings.gemini_model`` for this call only.
            max_output_tokens: Overrides ``settings.gemini_max_output_tokens``.
            timeout: Overrides ``settings.gemini_timeout`` (seconds).

        Returns:
            A :class:`GeminiResponse` with the generated text and token counts.

        Raises:
            GeminiConfigError: API key not configured.
            GeminiTimeoutError: The call timed out.
            GeminiAPIError: The API returned an error.
            GeminiError: Any other SDK-level failure.
        """
        effective_model = model or self._settings.gemini_model
        effective_max_tokens = max_output_tokens or self._settings.gemini_max_output_tokens
        effective_timeout = timeout or self._settings.gemini_timeout

        client = self._get_client()

        logger.info(
            "GeminiProvider: generate | model=%s max_tokens=%d timeout=%.1fs",
            effective_model,
            effective_max_tokens,
            effective_timeout,
        )

        config = genai_types.GenerateContentConfig(
            max_output_tokens=effective_max_tokens,
            http_options=genai_types.HttpOptions(timeout=int(effective_timeout * 1000)),
        )

        try:
            response = await asyncio.wait_for(
                client.aio.models.generate_content(
                    model=effective_model,
                    contents=prompt,
                    config=config,
                ),
                timeout=effective_timeout,
            )
        except (TimeoutError, httpx.TimeoutException) as exc:
            logger.warning(
                "GeminiProvider: request timed out after %.1fs | model=%s",
                effective_timeout,
                effective_model,
            )
            raise GeminiTimeoutError(
                f"Gemini API call timed out after {effective_timeout}s."
            ) from exc
        except (httpx.ConnectError, httpx.NetworkError) as exc:
            err_msg = redact_secrets(str(exc))
            logger.error("GeminiProvider: network/connection error | model=%s | %s", effective_model, err_msg)
            raise GeminiAPIError(
                f"Gemini connection failure: Unable to reach generativelanguage.googleapis.com. {err_msg}",
                status_code=None,
                category=ProviderErrorCategory.NETWORK_ERROR,
                is_retryable=True,
            ) from exc
        except genai_errors.ClientError as exc:
            # 4xx errors — includes auth failures, invalid request, quota
            code = getattr(exc, "code", None)
            err_msg = redact_secrets(getattr(exc, "message", None) or str(exc))
            lowered = err_msg.lower()

            if "api_key_invalid" in lowered or "api key not valid" in lowered or "unregistered" in lowered or code == 403 or (code == 400 and "key" in lowered):
                category = ProviderErrorCategory.AUTHENTICATION_ERROR
                is_retryable = False
                diag_msg = f"Gemini authentication failed: Invalid or expired API key. {err_msg}"
            elif "resource_exhausted" in lowered or "quota" in lowered or code == 429:
                category = ProviderErrorCategory.INSUFFICIENT_QUOTA
                is_retryable = False
                diag_msg = f"Gemini quota exhausted: Rate limit or daily quota reached. {err_msg}"
            elif "not found" in lowered or "models/" in lowered or code == 404:
                category = ProviderErrorCategory.INVALID_MODEL
                is_retryable = False
                diag_msg = f"Gemini model not found: '{effective_model}' is invalid or unavailable. {err_msg}"
            else:
                category = ProviderErrorCategory.INVALID_REQUEST
                is_retryable = False
                diag_msg = f"Gemini API client error ({code}): {err_msg}"

            logger.error(
                "GeminiProvider: client error [%s] | model=%s | %s",
                category.value,
                effective_model,
                err_msg,
            )
            raise GeminiAPIError(
                diag_msg,
                status_code=code,
                category=category,
                is_retryable=is_retryable,
            ) from exc
        except genai_errors.ServerError as exc:
            # 5xx errors
            err_msg = redact_secrets(getattr(exc, "message", None) or str(exc))
            logger.error(
                "GeminiProvider: server error | model=%s | %s",
                effective_model,
                err_msg,
            )
            raise GeminiAPIError(
                f"Gemini API server error: {err_msg}",
                status_code=getattr(exc, "code", None),
                category=ProviderErrorCategory.SERVER_ERROR,
                is_retryable=True,
            ) from exc
        except Exception as exc:
            logger.exception(
                "GeminiProvider: unexpected error | model=%s | %s",
                effective_model,
                type(exc).__name__,
            )
            raise GeminiError(
                f"Unexpected error calling Gemini API: {type(exc).__name__}"
            ) from exc

        if response is None:
            raise GeminiAPIError(
                "Gemini API returned an empty response payload.",
                status_code=None,
                category=ProviderErrorCategory.INVALID_REQUEST,
                is_retryable=False,
            )

        # --- Extract text -------------------------------------------------- #
        text = _extract_text(response)

        # --- Extract token usage (optional fields) -------------------------- #
        # Token Accounting Note:
        # In Gemini 2.5 and 3.x models, usage_metadata reports:
        #   - prompt_token_count (input tokens)
        #   - candidates_token_count (generated output tokens)
        #   - total_token_count (total billed / processed tokens)
        #   - thoughts_token_count (internal reasoning / thinking tokens, if enabled)
        #   - cached_content_token_count (context caching tokens, if used)
        #
        # Because total_token_count includes internal reasoning (thoughts) tokens and
        # cached tokens, prompt_tokens + candidate_tokens is not always equal to total_tokens.
        # We preserve the upstream provider-reported total_token_count exactly as returned,
        # never fabricating or altering the provider count.
        usage = getattr(response, "usage_metadata", None)
        prompt_tokens: int | None = getattr(usage, "prompt_token_count", None)
        candidate_tokens: int | None = getattr(usage, "candidates_token_count", None)
        total_tokens: int | None = getattr(usage, "total_token_count", None)
        thoughts_tokens: int | None = getattr(usage, "thoughts_token_count", None)

        logger.info(
            "GeminiProvider: response received | model=%s prompt_tokens=%s "
            "candidate_tokens=%s total_tokens=%s thoughts_tokens=%s",
            effective_model,
            prompt_tokens,
            candidate_tokens,
            total_tokens,
            thoughts_tokens,
        )

        return GeminiResponse(
            text=text,
            model=effective_model,
            prompt_token_count=prompt_tokens,
            candidates_token_count=candidate_tokens,
            total_token_count=total_tokens,
            reasoning_token_count=thoughts_tokens,
        )


# ---------------------------------------------------------------------------#
# Private helpers                                                              #
# ---------------------------------------------------------------------------#
def _extract_text(response: genai_types.GenerateContentResponse) -> str:
    """Pull the text string from a Gemini SDK response object.

    Raises:
        GeminiError: If no usable text is found in the response.
    """
    # The SDK exposes a convenience .text property that raises if ambiguous.
    try:
        text = response.text
        if text:
            return text
    except (AttributeError, ValueError):
        pass

    # Fallback: walk candidates → parts
    for candidate in getattr(response, "candidates", []) or []:
        content = getattr(candidate, "content", None)
        for part in getattr(content, "parts", []) or []:
            part_text = getattr(part, "text", None)
            if part_text:
                return str(part_text)

    raise GeminiError(
        "Gemini API returned a response with no readable text. "
        "The request may have been blocked by safety filters."
    )
