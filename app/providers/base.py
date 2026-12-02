"""
Base provider interface and shared response models.

Defines the common contract that all LLM provider services (Gemini, OpenAI, etc.)
must satisfy, enabling transparent routing and multi-provider orchestration.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Protocol, runtime_checkable


class ProviderErrorCategory(str, Enum):
    """Standardized classifications for LLM provider failures."""

    AUTHENTICATION_ERROR = "authentication_error"
    INSUFFICIENT_QUOTA = "insufficient_quota"
    RATE_LIMIT = "rate_limit"
    INVALID_MODEL = "invalid_model"
    MODEL_UNAVAILABLE = "model_unavailable"
    TIMEOUT = "timeout"
    NETWORK_ERROR = "network_error"
    INVALID_REQUEST = "invalid_request"
    SERVER_ERROR = "server_error"
    NOT_CONFIGURED = "not_configured"
    UNKNOWN = "unknown"


class ProviderException(Exception):
    """Base exception for all LLM provider failures with diagnostic metadata."""

    def __init__(
        self,
        message: str,
        category: ProviderErrorCategory = ProviderErrorCategory.UNKNOWN,
        status_code: int | None = None,
        provider: str = "",
        is_retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.category = category
        self.status_code = status_code
        self.provider = provider
        self.is_retryable = is_retryable


@dataclass
class ProviderResponse:
    """Standardized response returned by any LLM provider."""

    text: str
    model: str
    provider: str = field(default="")
    prompt_token_count: int | None = field(default=None)
    candidates_token_count: int | None = field(default=None)
    total_token_count: int | None = field(default=None)
    reasoning_token_count: int | None = field(default=None)


@runtime_checkable
class BaseProvider(Protocol):
    """Protocol defining the asynchronous LLM provider interface."""

    async def generate(
        self,
        prompt: str,
        *,
        model: str | None = None,
        max_output_tokens: int | None = None,
        timeout: float | None = None,
    ) -> ProviderResponse:
        """Send a prompt to the LLM and return a standardized ProviderResponse.

        Args:
            prompt: Text prompt to submit.
            model: Optional model identifier override.
            max_output_tokens: Optional token limit override.
            timeout: Optional per-request timeout in seconds.

        Returns:
            ProviderResponse with text, model, and token usage counts.
        """
        ...

    async def close(self) -> None:
        """Release underlying network connections/sessions."""
        ...

    async def __aenter__(self) -> BaseProvider:
        ...

    async def __aexit__(self, *args: object) -> None:
        ...
