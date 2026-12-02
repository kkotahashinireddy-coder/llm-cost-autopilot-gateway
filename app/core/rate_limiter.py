"""
Sliding-window rate limiter — Phase 5 (Pipeline).

Provides per-client request-rate enforcement using an in-memory sliding-window
counter.  Requests that exceed the configured limit receive a 429 Too Many
Requests error.

Design:
- Client identity is determined by IP address (extracted from the ``X-Forwarded-For``
  header when behind a proxy, falling back to the direct connection IP).
- Each client has an independent counter bucket.  Buckets older than the window
  are expired lazily on access.
- Global bypass: ``enabled=False`` disables enforcement entirely (useful in tests
  or when the gateway is deployed behind a dedicated rate-limiting proxy).
- Thread/async-safe via ``asyncio.Lock``.
"""
from __future__ import annotations

import asyncio
import logging
import time
from collections import deque
from dataclasses import dataclass, field

from fastapi import Request

logger = logging.getLogger(__name__)

_DEFAULT_MAX_REQUESTS: int = 60     # requests per window
_DEFAULT_WINDOW_SECONDS: float = 60.0  # 1-minute sliding window


@dataclass
class _ClientBucket:
    """Sliding-window bucket for one client."""

    timestamps: deque[float] = field(default_factory=deque)


class RateLimiter:
    """In-memory sliding-window rate limiter.

    Args:
        max_requests: Maximum number of requests allowed within *window_seconds*.
        window_seconds: Length of the sliding time window in seconds.
        enabled: Set ``False`` to bypass rate limiting (e.g., in tests).
    """

    def __init__(
        self,
        max_requests: int = _DEFAULT_MAX_REQUESTS,
        window_seconds: float = _DEFAULT_WINDOW_SECONDS,
        enabled: bool = True,
    ) -> None:
        self._max_requests = max_requests
        self._window = window_seconds
        self._enabled = enabled
        self._buckets: dict[str, _ClientBucket] = {}
        self._lock = asyncio.Lock()

    # ------------------------------------------------------------------ #
    # Public API                                                           #
    # ------------------------------------------------------------------ #

    async def check(self, client_id: str) -> tuple[bool, int, float]:
        """Check whether *client_id* is within rate-limit.

        Returns:
            A three-tuple ``(allowed, remaining, retry_after_seconds)`` where:
            - *allowed* is ``True`` when the request may proceed.
            - *remaining* is the number of requests left in the current window.
            - *retry_after_seconds* is 0 when *allowed*, otherwise the seconds
              until the oldest in-window request expires and a slot opens up.
        """
        if not self._enabled:
            return True, self._max_requests, 0.0

        async with self._lock:
            now = time.monotonic()
            bucket = self._buckets.setdefault(client_id, _ClientBucket())

            # Evict timestamps outside the window
            cutoff = now - self._window
            while bucket.timestamps and bucket.timestamps[0] <= cutoff:
                bucket.timestamps.popleft()

            count = len(bucket.timestamps)
            if count >= self._max_requests:
                # Oldest timestamp in window; that many seconds until a slot frees
                retry_after = max(0.0, bucket.timestamps[0] - cutoff)
                logger.warning(
                    "Rate limit exceeded: client=%s count=%d limit=%d retry_after=%.1fs",
                    client_id,
                    count,
                    self._max_requests,
                    retry_after,
                )
                return False, 0, retry_after

            bucket.timestamps.append(now)
            remaining = self._max_requests - count - 1
            return True, remaining, 0.0

    async def reset(self, client_id: str) -> None:
        """Remove all recorded requests for *client_id* (for testing)."""
        async with self._lock:
            self._buckets.pop(client_id, None)

    async def clear(self) -> None:
        """Remove all client buckets."""
        async with self._lock:
            self._buckets.clear()

    def stats(self) -> dict[str, int | float | bool]:
        """Return rate-limiter configuration and current active-client count."""
        return {
            "enabled": self._enabled,
            "max_requests": self._max_requests,
            "window_seconds": self._window,
            "active_clients": len(self._buckets),
        }


# --------------------------------------------------------------------------- #
# Helpers                                                                      #
# --------------------------------------------------------------------------- #

def get_client_id(
    request: Request,
    trusted_proxies: set[str] | list[str] | None = None,
) -> str:
    """Extract a verified client identifier from an HTTP request.

    Security & Trusted Proxy Handling:
    - If ``request.client`` exists and its host is in ``trusted_proxies``,
      the ``X-Forwarded-For`` header is trusted and the client IP is extracted.
    - If ``request.client`` is not a trusted proxy, ``X-Forwarded-For`` is
      strictly ignored to prevent client IP spoofing and rate-limit evasion.
    - If ``trusted_proxies`` is not explicitly provided, defaults to loopback
      and local test client origins: {"127.0.0.1", "::1", "localhost", "testclient"}.
    """
    if trusted_proxies is None:
        trusted_set = {"127.0.0.1", "::1", "localhost", "testclient"}
    else:
        trusted_set = set(trusted_proxies)

    direct_ip = request.client.host if request.client else None
    forwarded_for = request.headers.get("x-forwarded-for")

    if forwarded_for and (direct_ip is None or direct_ip in trusted_set):
        # Trusted proxy path: extract leftmost client IP
        client_ip = forwarded_for.split(",")[0].strip()
        if client_ip:
            return client_ip

    if direct_ip:
        return direct_ip

    return "unknown"


# --------------------------------------------------------------------------- #
# Module-level singleton                                                       #
# --------------------------------------------------------------------------- #
_limiter_instance: RateLimiter | None = None


def get_rate_limiter(
    *,
    max_requests: int = _DEFAULT_MAX_REQUESTS,
    window_seconds: float = _DEFAULT_WINDOW_SECONDS,
    enabled: bool = True,
) -> RateLimiter:
    """Return the module-level ``RateLimiter`` singleton.

    The first call creates the instance; subsequent calls return the existing
    instance regardless of supplied arguments.
    """
    global _limiter_instance  # noqa: PLW0603
    if _limiter_instance is None:
        _limiter_instance = RateLimiter(
            max_requests=max_requests,
            window_seconds=window_seconds,
            enabled=enabled,
        )
        logger.info(
            "RateLimiter initialised: max=%d window=%.0fs",
            max_requests,
            window_seconds,
        )
    return _limiter_instance


def reset_rate_limiter() -> None:
    """Reset the module-level rate-limiter singleton (for testing only)."""
    global _limiter_instance  # noqa: PLW0603
    _limiter_instance = None
