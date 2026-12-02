"""
Response cache for the LLM Cost Autopilot Gateway — Phase 5 / Phase 8.

Provides a TTL + LRU in-memory cache with an optional Redis backend:
- Normalized SHA-256 digest cache keys (never stores or exposes raw prompts in keys).
- Configurable TTL and max in-memory capacity.
- Never caches None or failed/error payloads.
- Tracks cache hits, misses, evictions, hit rate, and active backend.
- Gracefully degrades to the in-memory LRU cache whenever Redis is disabled,
  not installed, or unreachable.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel

from app.core.security import redact_secrets

try:
    import redis.asyncio as aioredis
except ImportError:  # pragma: no cover - optional dependency fallback
    aioredis = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

_DEFAULT_TTL_SECONDS: float = 300.0  # 5 minutes
_DEFAULT_MAX_SIZE: int = 256


@dataclass
class _CacheEntry:
    """A single cached response with its expiry timestamp and access tracking."""

    payload: Any
    expires_at: float  # monotonic clock seconds
    last_accessed: float = field(default_factory=time.monotonic)


class ResponseCache:
    """Thread-safe, TTL + LRU cache with optional Redis backing and safe fallback."""

    def __init__(
        self,
        ttl_seconds: float = _DEFAULT_TTL_SECONDS,
        max_size: int = _DEFAULT_MAX_SIZE,
        *,
        redis_enabled: bool = False,
        redis_url: str | None = None,
        redis_key_prefix: str = "gateway:cache:",
        redis_connect_timeout_seconds: float = 1.0,
        redis_client: Any | None = None,
    ) -> None:
        self._ttl = ttl_seconds
        self._max_size = max_size
        self._store: dict[str, _CacheEntry] = {}
        self._lock: asyncio.Lock = asyncio.Lock()
        self._hits: int = 0
        self._misses: int = 0
        self._evictions: int = 0

        self._redis_enabled = redis_enabled
        self._redis_url = redis_url or "redis://localhost:6379/0"
        self._redis_key_prefix = redis_key_prefix
        self._redis_connect_timeout = redis_connect_timeout_seconds
        self._redis_client: Any | None = redis_client
        self._redis_available: bool = bool(redis_client is not None)
        self._redis_last_error: str | None = None

    def _get_redis(self) -> Any | None:
        """Lazily build the optional async Redis client when enabled."""
        if not self._redis_enabled:
            return None
        if self._redis_client is not None:
            return self._redis_client
        if aioredis is None:
            self._redis_available = False
            self._redis_last_error = "redis package not installed"
            return None
        try:
            self._redis_client = aioredis.from_url(
                self._redis_url,
                socket_connect_timeout=self._redis_connect_timeout,
                socket_timeout=self._redis_connect_timeout,
                decode_responses=True,
            )
            self._redis_available = True
            return self._redis_client
        except Exception as exc:
            self._redis_available = False
            self._redis_last_error = redact_secrets(str(exc))
            logger.warning("Redis cache client initialization failed; using memory: %s", self._redis_last_error)
            return None

    def _redis_key(self, key: str) -> str:
        return f"{self._redis_key_prefix}{key}"

    @staticmethod
    def _is_valid_cacheable_payload(payload: Any) -> bool:
        """Reject None or error/failed responses from entering the cache."""
        if payload is None:
            return False
        return not (
            isinstance(payload, dict)
            and (payload.get("status") == "error" or "error" in payload)
        )

    @staticmethod
    def make_key(
        prompt: str,
        model_override: str | None = None,
        max_output_tokens: int | None = None,
        enable_fallback: bool = True,
        routing_strategy: str | None = None,
        classifier_model: str | None = None,
    ) -> str:
        """Return a deterministic SHA-256 digest cache key without exposing raw prompt text."""
        data: dict[str, Any] = {
            "enable_fallback": enable_fallback,
            "max_output_tokens": max_output_tokens,
            "model_override": model_override,
            "prompt": prompt,
        }
        if routing_strategy is not None:
            data["routing_strategy"] = routing_strategy
        if classifier_model is not None:
            data["classifier_model"] = classifier_model

        payload = json.dumps(data, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(payload.encode()).hexdigest()[:32]

    async def get(self, key: str) -> Any | None:
        """Return the cached payload for *key*, or ``None`` on miss/expiry."""
        client = self._get_redis()
        if client is not None:
            try:
                raw = await client.get(self._redis_key(key))
                self._redis_available = True
                self._redis_last_error = None
                if raw is not None:
                    self._hits += 1
                    logger.debug("Redis Cache HIT  key=%s", key)
                    return json.loads(raw) if isinstance(raw, str) else raw
                self._misses += 1
                return None
            except Exception as exc:
                self._redis_available = False
                self._redis_last_error = redact_secrets(str(exc))
                logger.warning(
                    "Redis GET failed (%s); falling back to in-memory cache.",
                    self._redis_last_error,
                )

        async with self._lock:
            entry = self._store.get(key)
            if entry is None:
                self._misses += 1
                return None
            now = time.monotonic()
            if now >= entry.expires_at:
                del self._store[key]
                self._misses += 1
                return None
            self._hits += 1
            entry.last_accessed = now
            logger.debug("Cache HIT  key=%s", key)
            return entry.payload

    async def set(self, key: str, payload: Any) -> None:
        """Store *payload* under *key* with configured TTL, skipping invalid responses."""
        if not self._is_valid_cacheable_payload(payload):
            logger.debug("Cache SET skipped invalid/error payload for key=%s", key)
            return

        client = self._get_redis()
        if client is not None:
            try:
                serializable = (
                    payload.model_dump(mode="json")
                    if isinstance(payload, BaseModel)
                    else payload
                )
                encoded = json.dumps(serializable, ensure_ascii=False)
                ttl_int = max(1, int(self._ttl))
                await client.setex(self._redis_key(key), ttl_int, encoded)
                self._redis_available = True
                self._redis_last_error = None
                logger.debug("Redis Cache SET key=%s ttl=%ds", key, ttl_int)
            except Exception as exc:
                self._redis_available = False
                self._redis_last_error = redact_secrets(str(exc))
                logger.warning(
                    "Redis SET failed (%s); storing in in-memory fallback.",
                    self._redis_last_error,
                )

        async with self._lock:
            now = time.monotonic()
            expired = [k for k, v in self._store.items() if now >= v.expires_at]
            for k in expired:
                del self._store[k]
                self._evictions += 1

            if key not in self._store and len(self._store) >= self._max_size:
                victim = min(self._store, key=lambda k: self._store[k].last_accessed)
                del self._store[victim]
                self._evictions += 1
                logger.debug("Cache EVICT key=%s (LRU)", victim)

            self._store[key] = _CacheEntry(
                payload=payload,
                expires_at=now + self._ttl,
                last_accessed=now,
            )
            logger.debug("Cache SET   key=%s ttl=%.0fs", key, self._ttl)

    async def invalidate(self, key: str) -> bool:
        """Remove a specific key. Returns ``True`` if the key existed."""
        removed_redis = False
        client = self._get_redis()
        if client is not None:
            try:
                res = await client.delete(self._redis_key(key))
                removed_redis = bool(res)
            except Exception as exc:
                self._redis_available = False
                self._redis_last_error = redact_secrets(str(exc))

        async with self._lock:
            existed = key in self._store
            self._store.pop(key, None)
            return existed or removed_redis

    async def clear(self) -> int:
        """Evict all entries. Returns the number of entries removed."""
        client = self._get_redis()
        redis_removed = 0
        if client is not None:
            try:
                keys = [k async for k in client.scan_iter(match=f"{self._redis_key_prefix}*")]
                if keys:
                    redis_removed = int(await client.delete(*keys))
            except Exception as exc:
                self._redis_available = False
                self._redis_last_error = redact_secrets(str(exc))
                logger.warning("Redis CLEAR failed (%s); clearing local memory.", self._redis_last_error)

        async with self._lock:
            count = len(self._store)
            self._store.clear()
            total_removed = max(count, redis_removed)
            self._evictions += total_removed
            logger.info("Cache CLEAR  removed=%d entries", total_removed)
            return total_removed

    async def ping_redis(self) -> bool | None:
        """Return True/False when Redis is enabled, or None when Redis is disabled."""
        if not self._redis_enabled:
            return None
        client = self._get_redis()
        if client is None:
            return False
        try:
            ok = bool(await client.ping())
            self._redis_available = ok
            if ok:
                self._redis_last_error = None
            return ok
        except Exception as exc:
            self._redis_available = False
            self._redis_last_error = redact_secrets(str(exc))
            return False

    @property
    def size(self) -> int:
        """Current number of entries in local store."""
        return len(self._store)

    def stats(self) -> dict[str, int | float | bool | str | None]:
        """Return cache performance statistics including optional Redis status."""
        total = self._hits + self._misses
        hit_rate = self._hits / total if total else 0.0
        if not self._redis_enabled:
            backend = "memory"
        elif self._redis_available:
            backend = "redis"
        else:
            backend = "memory_fallback"

        return {
            "hits": self._hits,
            "misses": self._misses,
            "evictions": self._evictions,
            "size": self.size,
            "hit_rate": round(hit_rate, 4),
            "ttl_seconds": self._ttl,
            "max_size": self._max_size,
            "backend": backend,
            "redis_enabled": self._redis_enabled,
            "redis_available": self._redis_available,
        }


# --------------------------------------------------------------------------- #
# Module-level singleton (shared across the application process)              #
# --------------------------------------------------------------------------- #
_cache_instance: ResponseCache | None = None
_instance_lock = asyncio.Lock()


def get_response_cache(
    *,
    ttl_seconds: float = _DEFAULT_TTL_SECONDS,
    max_size: int = _DEFAULT_MAX_SIZE,
    redis_enabled: bool = False,
    redis_url: str | None = None,
    redis_key_prefix: str = "gateway:cache:",
    redis_connect_timeout_seconds: float = 1.0,
) -> ResponseCache:
    """Return the module-level ``ResponseCache`` singleton."""
    global _cache_instance  # noqa: PLW0603
    if _cache_instance is None:
        _cache_instance = ResponseCache(
            ttl_seconds=ttl_seconds,
            max_size=max_size,
            redis_enabled=redis_enabled,
            redis_url=redis_url,
            redis_key_prefix=redis_key_prefix,
            redis_connect_timeout_seconds=redis_connect_timeout_seconds,
        )
        logger.info(
            "ResponseCache initialised: ttl=%.0fs max_size=%d redis_enabled=%s",
            ttl_seconds,
            max_size,
            redis_enabled,
        )
    return _cache_instance


def reset_response_cache() -> None:
    """Reset the module-level cache singleton (for testing only)."""
    global _cache_instance  # noqa: PLW0603
    _cache_instance = None
