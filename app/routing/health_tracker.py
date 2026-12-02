"""
Thread-safe provider health tracking and circuit breaking.

Prevents hammering failing providers (exhausted quota, invalid API key) with
repeated requests and enables immediate, intelligent fallback routing.
"""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import Any

from app.providers.base import ProviderErrorCategory

logger = logging.getLogger(__name__)


@dataclass
class ProviderHealthState:
    """State record for a single LLM provider."""

    provider: str
    status: str = "ready"  # ready | unconfigured | quota_exhausted | auth_error | degraded
    last_error_category: str | None = None
    last_error_message: str | None = None
    last_failure_time: float | None = None
    consecutive_failures: int = 0
    cooldown_seconds: float = 60.0


class ProviderHealthTracker:
    """In-memory circuit breaker and health tracker for providers."""

    _instance: ProviderHealthTracker | None = None
    _lock = threading.Lock()

    def __init__(self, cooldown_seconds: float = 60.0) -> None:
        self._cooldown_seconds = cooldown_seconds
        self._state_lock = threading.Lock()
        self._health: dict[str, ProviderHealthState] = {
            "gemini": ProviderHealthState(provider="gemini", cooldown_seconds=cooldown_seconds),
            "openai": ProviderHealthState(provider="openai", cooldown_seconds=cooldown_seconds),
        }

    @classmethod
    def get_instance(cls) -> ProviderHealthTracker:
        """Singleton accessor for application-wide health tracker."""
        with cls._lock:
            if cls._instance is None:
                cls._instance = ProviderHealthTracker()
            return cls._instance

    @classmethod
    def reset_instance(cls) -> None:
        """Reset the singleton instance (useful in test teardown)."""
        with cls._lock:
            cls._instance = ProviderHealthTracker()

    def record_success(self, provider: str) -> None:
        """Record a successful execution, resetting circuit trip flags."""
        with self._state_lock:
            p = provider.lower()
            if p in self._health:
                self._health[p].status = "ready"
                self._health[p].consecutive_failures = 0
                self._health[p].last_error_category = None
                self._health[p].last_error_message = None

    def record_failure(
        self,
        provider: str,
        category: ProviderErrorCategory | str,
        message: str,
    ) -> None:
        """Record a provider failure and trip circuit breaker if fatal."""
        cat_str = category.value if isinstance(category, ProviderErrorCategory) else str(category)
        with self._state_lock:
            p = provider.lower()
            if p not in self._health:
                self._health[p] = ProviderHealthState(provider=p, cooldown_seconds=self._cooldown_seconds)
            h = self._health[p]
            h.consecutive_failures += 1
            h.last_failure_time = time.monotonic()
            h.last_error_category = cat_str
            h.last_error_message = message

            if cat_str == ProviderErrorCategory.AUTHENTICATION_ERROR.value:
                h.status = "auth_error"
                logger.warning("ProviderHealthTracker: %s tripped circuit (auth_error)", p)
            elif cat_str == ProviderErrorCategory.INSUFFICIENT_QUOTA.value:
                h.status = "quota_exhausted"
                logger.warning("ProviderHealthTracker: %s tripped circuit (quota_exhausted)", p)
            elif cat_str == ProviderErrorCategory.NOT_CONFIGURED.value:
                h.status = "unconfigured"
            else:
                h.status = "degraded"

    def is_available(self, provider: str) -> tuple[bool, str | None]:
        """Check if provider is available or in cooldown suspension.

        Returns:
            (is_available, suspension_reason)
        """
        with self._state_lock:
            p = provider.lower()
            h = self._health.get(p)
            if not h:
                return True, None

            if h.status in ("quota_exhausted", "auth_error") and h.last_failure_time is not None:
                elapsed = time.monotonic() - h.last_failure_time
                if elapsed < h.cooldown_seconds:
                    remaining = max(1, int(h.cooldown_seconds - elapsed))
                    return False, (
                        f"circuit open ({h.status}: {h.last_error_message}; cooldown {remaining}s remaining)"
                    )
                # Cooldown elapsed, allow one trial probe request
                h.status = "degraded"
            return True, None

    def get_status(self, provider: str) -> dict[str, Any]:
        """Return diagnostic health snapshot for a provider."""
        with self._state_lock:
            p = provider.lower()
            h = self._health.get(p)
            if not h:
                return {"provider": p, "status": "ready", "consecutive_failures": 0}
            return {
                "provider": h.provider,
                "status": h.status,
                "consecutive_failures": h.consecutive_failures,
                "last_error_category": h.last_error_category,
                "last_error_message": h.last_error_message,
            }
