"""
OpenAI provider service.

Wraps the official ``openai`` async SDK to provide a clean, typed interface
satisfying the :class:`~app.providers.base.BaseProvider` protocol.

Design decisions:
- An ``AsyncOpenAI`` client is lazily created once per provider instance.
- Sockets and sessions are cleanly released via ``close()`` or async context management.
- All SDK-specific exceptions are caught, logged, and converted to typed
  :class:`OpenAIError` subclasses so external callers never depend on SDK internals.
- The API key is securely retrieved via ``SecretStr.get_secret_value()`` only at client
  instantiation time and is never logged, printed, or included in exceptions.
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Final

import openai
from openai import AsyncOpenAI

from app.core.config import Settings, get_settings
from app.core.security import redact_secrets
from app.providers.base import ProviderErrorCategory, ProviderException, ProviderResponse

logger = logging.getLogger(__name__)

_DEFAULT_TIMEOUT_S: Final[float] = 30.0


# --------------------------------------------------------------------------- #
# Typed exceptions                                                            #
# --------------------------------------------------------------------------- #
class OpenAIError(ProviderException):
    """Base class for all OpenAI provider errors."""

    def __init__(
        self,
        message: str,
        category: ProviderErrorCategory = ProviderErrorCategory.UNKNOWN,
        status_code: int | None = None,
        provider: str = "openai",
        is_retryable: bool = False,
    ) -> None:
        super().__init__(
            message=message,
            category=category,
            status_code=status_code,
            provider=provider,
            is_retryable=is_retryable,
        )


class OpenAIConfigError(OpenAIError):
    """Raised when the OpenAI provider is not properly configured."""

    def __init__(self, message: str) -> None:
        super().__init__(
            message=message,
            category=ProviderErrorCategory.NOT_CONFIGURED,
            status_code=None,
            is_retryable=False,
        )


class OpenAITimeoutError(OpenAIError):
    """Raised when an OpenAI API call exceeds the configured timeout."""

    def __init__(self, message: str) -> None:
        super().__init__(
            message=message,
            category=ProviderErrorCategory.TIMEOUT,
            status_code=None,
            is_retryable=True,
        )


class OpenAIAPIError(OpenAIError):
    """Raised when the OpenAI API returns an error response."""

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
            provider="openai",
            is_retryable=is_retryable,
        )


# --------------------------------------------------------------------------- #
# Response dataclass                                                          #
# --------------------------------------------------------------------------- #
@dataclass
class OpenAIResponse(ProviderResponse):
    """Structured result returned by :meth:`OpenAIProvider.generate`."""

    provider: str = field(default="openai")


# --------------------------------------------------------------------------- #
# Provider service                                                            #
# --------------------------------------------------------------------------- #
class OpenAIProvider:
    """Async provider service for the OpenAI API.

    Satisfies the :class:`~app.providers.base.BaseProvider` protocol.
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings: Settings = settings or get_settings()
        self._client: AsyncOpenAI | None = None

    def _get_client(self, timeout: float) -> AsyncOpenAI:
        """Return or lazily create the ``AsyncOpenAI`` client.

        Raises:
            OpenAIConfigError: If ``OPENAI_API_KEY`` is not configured.
        """
        if self._client is not None:
            return self._client

        if self._settings.openai_api_key is None or not self._settings.openai_api_key.get_secret_value().strip():
            raise OpenAIConfigError(
                "OPENAI_API_KEY is not configured or is empty. "
                "Set it in your .env file or as an environment variable."
            )

        api_key = self._settings.openai_api_key.get_secret_value()
        self._client = AsyncOpenAI(
            api_key=api_key,
            timeout=timeout,
        )
        logger.debug(
            "OpenAIProvider: client initialised for model=%s",
            self._settings.openai_model,
        )
        return self._client

    async def close(self) -> None:
        """Release underlying HTTP connections."""
        if self._client is not None:
            try:
                await self._client.close()
            except Exception:
                logger.debug("OpenAIProvider: error during client close (ignored).")
            self._client = None
            logger.debug("OpenAIProvider: client closed.")

    async def __aenter__(self) -> OpenAIProvider:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()

    async def generate(
        self,
        prompt: str,
        *,
        model: str | None = None,
        max_output_tokens: int | None = None,
        timeout: float | None = None,
    ) -> OpenAIResponse:
        """Send a prompt to OpenAI and return a structured response.

        Args:
            prompt: Text prompt to submit.
            model: Optional model override. Defaults to ``settings.openai_model``.
            max_output_tokens: Optional token limit. Defaults to ``settings.openai_max_output_tokens``.
            timeout: Optional timeout in seconds. Defaults to ``settings.openai_timeout``.

        Returns:
            An :class:`OpenAIResponse` with text, model, and token usage.

        Raises:
            OpenAIConfigError: API key not configured.
            OpenAITimeoutError: The request timed out.
            OpenAIAPIError: The OpenAI API returned an error response.
            OpenAIError: Any other client failure.
        """
        effective_model = model or self._settings.openai_model
        effective_max_tokens = max_output_tokens or self._settings.openai_max_output_tokens
        effective_timeout = timeout or self._settings.openai_timeout

        client = self._get_client(timeout=effective_timeout)

        logger.info(
            "OpenAIProvider: generate | model=%s max_tokens=%d timeout=%.1fs",
            effective_model,
            effective_max_tokens,
            effective_timeout,
        )

        try:
            response = await asyncio.wait_for(
                client.chat.completions.create(
                    model=effective_model,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=effective_max_tokens,
                    timeout=effective_timeout,
                ),
                timeout=effective_timeout,
            )
        except (TimeoutError, openai.APITimeoutError) as exc:
            logger.warning(
                "OpenAIProvider: request timed out after %.1fs | model=%s",
                effective_timeout,
                effective_model,
            )
            raise OpenAITimeoutError(
                f"OpenAI API call timed out after {effective_timeout}s."
            ) from exc
        except openai.APIStatusError as exc:
            status_code = exc.status_code
            raw_msg = getattr(exc, "message", None) or str(exc)
            err_code = ""
            err_msg = redact_secrets(raw_msg)
            err_body = getattr(exc, "body", None)
            if isinstance(err_body, dict):
                error_dict = err_body.get("error", {})
                if isinstance(error_dict, dict):
                    err_code = str(error_dict.get("code") or "")
                    err_msg = redact_secrets(str(error_dict.get("message") or raw_msg))

            lowered = (err_msg + " " + err_code).lower()
            if status_code == 401 or "invalid_api_key" in lowered or "incorrect api key" in lowered:
                category = ProviderErrorCategory.AUTHENTICATION_ERROR
                is_retryable = False
                diag_msg = f"OpenAI authentication failed: Invalid or expired API key ({err_msg})."
            elif "insufficient_quota" in lowered or "quota" in lowered or "credit" in lowered or "billing" in lowered:
                category = ProviderErrorCategory.INSUFFICIENT_QUOTA
                is_retryable = False
                diag_msg = f"OpenAI account quota/credit balance exhausted: {err_msg}."
            elif status_code == 429:
                category = ProviderErrorCategory.RATE_LIMIT
                is_retryable = True
                diag_msg = f"OpenAI rate limit exceeded: {err_msg}."
            elif status_code == 404 or "model_not_found" in lowered or "does not exist" in lowered:
                category = ProviderErrorCategory.INVALID_MODEL
                is_retryable = False
                diag_msg = f"OpenAI model not found or unavailable ({effective_model}): {err_msg}."
            elif status_code in (500, 502, 503, 504):
                category = ProviderErrorCategory.SERVER_ERROR
                is_retryable = True
                diag_msg = f"OpenAI server error ({status_code}): {err_msg}."
            else:
                category = ProviderErrorCategory.INVALID_REQUEST
                is_retryable = False
                diag_msg = f"OpenAI API error ({status_code}): {err_msg}."

            logger.error(
                "OpenAIProvider: API error [%s] (status=%s) | model=%s | %s",
                category.value,
                status_code,
                effective_model,
                diag_msg,
            )
            raise OpenAIAPIError(
                diag_msg,
                status_code=status_code,
                category=category,
                is_retryable=is_retryable,
            ) from exc
        except openai.APIConnectionError as exc:
            err_msg = redact_secrets(str(exc))
            logger.error(
                "OpenAIProvider: connection error | model=%s | %s",
                effective_model,
                err_msg,
            )
            raise OpenAIAPIError(
                f"OpenAI connection failure: Unable to reach api.openai.com. {err_msg}",
                status_code=None,
                category=ProviderErrorCategory.NETWORK_ERROR,
                is_retryable=True,
            ) from exc
        except Exception as exc:
            logger.exception(
                "OpenAIProvider: unexpected error | model=%s | %s",
                effective_model,
                type(exc).__name__,
            )
            raise OpenAIError(
                f"Unexpected error calling OpenAI API: {type(exc).__name__}"
            ) from exc

        # Extract and validate text content
        if response is None or not getattr(response, "choices", None):
            raise OpenAIAPIError(
                "OpenAI API returned an empty or invalid response payload (missing choices).",
                status_code=None,
                category=ProviderErrorCategory.INVALID_REQUEST,
                is_retryable=False,
            )
        first_choice = response.choices[0]
        message_obj = getattr(first_choice, "message", None)
        text = (getattr(message_obj, "content", None) or "") if message_obj else ""
        if not text:
            raise OpenAIAPIError(
                "OpenAI API returned a response with empty message content.",
                status_code=None,
                category=ProviderErrorCategory.INVALID_REQUEST,
                is_retryable=False,
            )

        # Extract token usage
        usage = response.usage
        prompt_tokens: int | None = getattr(usage, "prompt_tokens", None) if usage else None
        candidate_tokens: int | None = (
            getattr(usage, "completion_tokens", None) if usage else None
        )
        total_tokens: int | None = getattr(usage, "total_tokens", None) if usage else None
        comp_details = getattr(usage, "completion_tokens_details", None) if usage else None
        reasoning_tokens: int | None = getattr(comp_details, "reasoning_tokens", None) if comp_details else None

        logger.info(
            "OpenAIProvider: response received | model=%s prompt_tokens=%s "
            "candidate_tokens=%s total_tokens=%s reasoning_tokens=%s",
            effective_model,
            prompt_tokens,
            candidate_tokens,
            total_tokens,
            reasoning_tokens,
        )

        return OpenAIResponse(
            text=text,
            model=effective_model,
            prompt_token_count=prompt_tokens,
            candidates_token_count=candidate_tokens,
            total_token_count=total_tokens,
            reasoning_token_count=reasoning_tokens,
        )
