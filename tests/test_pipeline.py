"""
Phase 5 — Pipeline tests.

Covers:
- ResponseCache: get/set/expiry/eviction/clear/stats
- RateLimiter: allow/deny/window/reset/disabled
- GET /pipeline/status
- GET /pipeline/cache/stats
- DELETE /pipeline/cache
- GET /pipeline/rate-limiter/stats
- POST /pipeline/generate — cache miss (mocked gateway)
- POST /pipeline/generate — cache hit
- POST /pipeline/generate — rate limit enforced
- POST /pipeline/generate — invalid model override → 422
- POST /pipeline/generate — all providers failed → 502
- POST /pipeline/generate — bypass_rate_limit flag
- POST /pipeline/generate — use_cache=False skips cache
"""
from __future__ import annotations

import asyncio
import time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from app.core.cache import ResponseCache, reset_response_cache
from app.core.rate_limiter import RateLimiter, get_client_id, reset_rate_limiter
from app.routing.cost_estimator import CostEstimate
from app.routing.gateway import AllProvidersFailedError, GatewayExecutionResult

# --------------------------------------------------------------------------- #
# Helpers                                                                      #
# --------------------------------------------------------------------------- #

def _make_gateway_result(**overrides: object) -> GatewayExecutionResult:
    """Return a minimal GatewayExecutionResult with optional field overrides."""
    defaults: dict[str, object] = {
        "text": "Hello from mock LLM.",
        "provider": "gemini",
        "model": "gemini-3.5-flash",
        "prompt_tokens": 10,
        "candidate_tokens": 20,
        "total_tokens": 30,
        "latency_ms": 123.4,
        "complexity_level": "SIMPLE",
        "complexity_score": 0.1,
        "decision_reason": "simple prompt, cheap model",
        "fallback_used": False,
        "original_provider": "gemini",
        "fallback_reason": None,
        "estimated_cost": CostEstimate(
            estimated_input_tokens=10,
            estimated_output_tokens=20,
            estimated_input_cost=0.000001,
            estimated_output_cost=0.000002,
            estimated_total_cost=0.000003,
            provider="gemini",
            model="gemini-3.5-flash",
            currency="USD",
            is_estimate=True,
        ),
        "request_id": "test-req-id",
        "actual_cost": None,
        "reasoning_tokens": None,
    }
    defaults.update(overrides)
    return GatewayExecutionResult(**defaults)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- #
# Fixtures                                                                     #
# --------------------------------------------------------------------------- #

@pytest.fixture(autouse=True)
def reset_singletons() -> None:
    """Reset cache and rate-limiter singletons before every test."""
    reset_response_cache()
    reset_rate_limiter()
    yield
    reset_response_cache()
    reset_rate_limiter()


@pytest.fixture()
def client() -> TestClient:
    """Return a TestClient against the full FastAPI application."""
    from app.main import app
    return TestClient(app)


# --------------------------------------------------------------------------- #
# ResponseCache unit tests                                                     #
# --------------------------------------------------------------------------- #

class TestResponseCache:
    def test_make_key_deterministic(self) -> None:
        k1 = ResponseCache.make_key("hello", model_override=None, max_output_tokens=None)
        k2 = ResponseCache.make_key("hello", model_override=None, max_output_tokens=None)
        assert k1 == k2
        assert len(k1) == 32

    def test_make_key_differs_on_params(self) -> None:
        k1 = ResponseCache.make_key("hello")
        k2 = ResponseCache.make_key("hello", model_override="gpt-4o")
        k3 = ResponseCache.make_key("hello", max_output_tokens=512)
        k4 = ResponseCache.make_key("hello", enable_fallback=False)
        assert k1 != k2
        assert k1 != k3
        assert k1 != k4
        assert k2 != k3

    def test_get_miss_returns_none(self) -> None:
        cache = ResponseCache(ttl_seconds=10)
        result = asyncio.get_event_loop().run_until_complete(cache.get("nonexistent"))
        assert result is None

    def test_set_and_get(self) -> None:
        cache = ResponseCache(ttl_seconds=10)
        loop = asyncio.get_event_loop()
        loop.run_until_complete(cache.set("k1", {"answer": 42}))
        result = loop.run_until_complete(cache.get("k1"))
        assert result == {"answer": 42}

    def test_expired_entry_returns_none(self) -> None:
        cache = ResponseCache(ttl_seconds=0.01)  # 10 ms TTL
        loop = asyncio.get_event_loop()
        loop.run_until_complete(cache.set("key", "data"))
        time.sleep(0.05)
        result = loop.run_until_complete(cache.get("key"))
        assert result is None

    def test_eviction_at_max_size(self) -> None:
        cache = ResponseCache(ttl_seconds=60, max_size=3)
        loop = asyncio.get_event_loop()
        for i in range(3):
            loop.run_until_complete(cache.set(f"k{i}", i))
        assert cache.size == 3
        # Adding a 4th entry should evict the least recently used one
        loop.run_until_complete(cache.set("k3", 3))
        assert cache.size == 3

    def test_lru_eviction_preserves_recently_accessed_entry(self) -> None:
        """Accessing an older item should refresh its LRU standing so it is not evicted."""
        cache = ResponseCache(ttl_seconds=60, max_size=3)
        loop = asyncio.get_event_loop()
        loop.run_until_complete(cache.set("k0", "val0"))
        time.sleep(0.01)
        loop.run_until_complete(cache.set("k1", "val1"))
        time.sleep(0.01)
        loop.run_until_complete(cache.set("k2", "val2"))

        # Access k0 to make it recently used
        time.sleep(0.01)
        res = loop.run_until_complete(cache.get("k0"))
        assert res == "val0"

        # Now add k3: k1 (the least recently used) should be evicted, NOT k0
        time.sleep(0.01)
        loop.run_until_complete(cache.set("k3", "val3"))

        assert loop.run_until_complete(cache.get("k0")) == "val0"  # kept
        assert loop.run_until_complete(cache.get("k1")) is None   # evicted
        assert loop.run_until_complete(cache.get("k2")) == "val2"  # kept
        assert loop.run_until_complete(cache.get("k3")) == "val3"  # kept

    def test_clear_removes_all(self) -> None:
        cache = ResponseCache(ttl_seconds=60)
        loop = asyncio.get_event_loop()
        loop.run_until_complete(cache.set("a", 1))
        loop.run_until_complete(cache.set("b", 2))
        removed = loop.run_until_complete(cache.clear())
        assert removed == 2
        assert cache.size == 0

    def test_invalidate_specific_key(self) -> None:
        cache = ResponseCache(ttl_seconds=60)
        loop = asyncio.get_event_loop()
        loop.run_until_complete(cache.set("a", 1))
        existed = loop.run_until_complete(cache.invalidate("a"))
        assert existed is True
        existed = loop.run_until_complete(cache.invalidate("missing"))
        assert existed is False

    def test_stats_accuracy(self) -> None:
        cache = ResponseCache(ttl_seconds=60)
        loop = asyncio.get_event_loop()
        loop.run_until_complete(cache.set("k", "v"))
        loop.run_until_complete(cache.get("k"))  # hit
        loop.run_until_complete(cache.get("nope"))  # miss
        s = cache.stats()
        assert s["hits"] == 1
        assert s["misses"] == 1
        assert s["hit_rate"] == 0.5
        assert s["size"] == 1


# --------------------------------------------------------------------------- #
# RateLimiter unit tests                                                       #
# --------------------------------------------------------------------------- #

class TestRateLimiter:
    def test_allows_within_limit(self) -> None:
        limiter = RateLimiter(max_requests=5, window_seconds=60)
        loop = asyncio.get_event_loop()
        allowed, remaining, retry = loop.run_until_complete(limiter.check("client1"))
        assert allowed is True
        assert remaining == 4
        assert retry == 0.0

    def test_denies_when_limit_exceeded(self) -> None:
        limiter = RateLimiter(max_requests=2, window_seconds=60)
        loop = asyncio.get_event_loop()
        loop.run_until_complete(limiter.check("c"))
        loop.run_until_complete(limiter.check("c"))
        allowed, remaining, retry = loop.run_until_complete(limiter.check("c"))
        assert allowed is False
        assert remaining == 0
        assert retry > 0

    def test_window_expiry_resets_counter(self) -> None:
        limiter = RateLimiter(max_requests=1, window_seconds=0.05)
        loop = asyncio.get_event_loop()
        loop.run_until_complete(limiter.check("c"))  # consume quota
        time.sleep(0.1)  # wait for window to expire
        allowed, _, _ = loop.run_until_complete(limiter.check("c"))
        assert allowed is True

    def test_disabled_always_allows(self) -> None:
        limiter = RateLimiter(max_requests=1, window_seconds=60, enabled=False)
        loop = asyncio.get_event_loop()
        for _ in range(10):
            allowed, _, _ = loop.run_until_complete(limiter.check("c"))
            assert allowed is True

    def test_reset_clears_client(self) -> None:
        limiter = RateLimiter(max_requests=1, window_seconds=60)
        loop = asyncio.get_event_loop()
        loop.run_until_complete(limiter.check("c"))
        loop.run_until_complete(limiter.reset("c"))
        allowed, _, _ = loop.run_until_complete(limiter.check("c"))
        assert allowed is True

    def test_independent_clients(self) -> None:
        limiter = RateLimiter(max_requests=1, window_seconds=60)
        loop = asyncio.get_event_loop()
        loop.run_until_complete(limiter.check("alice"))
        allowed, _, _ = loop.run_until_complete(limiter.check("bob"))
        assert allowed is True

    def test_stats_shape(self) -> None:
        limiter = RateLimiter(max_requests=10, window_seconds=30, enabled=True)
        s = limiter.stats()
        assert s["enabled"] is True
        assert s["max_requests"] == 10
        assert s["window_seconds"] == 30
        assert "active_clients" in s


# --------------------------------------------------------------------------- #
# get_client_id helper                                                         #
# --------------------------------------------------------------------------- #

def test_get_client_id_x_forwarded_for() -> None:
    request = MagicMock()
    request.headers = {"x-forwarded-for": "10.0.0.1, 10.0.0.2"}
    request.client = None
    assert get_client_id(request) == "10.0.0.1"


def test_get_client_id_fallback_to_client() -> None:
    request = MagicMock()
    request.headers = {}
    request.client = MagicMock()
    request.client.host = "192.168.1.5"
    assert get_client_id(request) == "192.168.1.5"


def test_get_client_id_trusted_proxy() -> None:
    request = MagicMock()
    request.headers = {"x-forwarded-for": "203.0.113.195, 10.0.0.1"}
    request.client = MagicMock()
    request.client.host = "127.0.0.1"
    assert get_client_id(request, trusted_proxies={"127.0.0.1"}) == "203.0.113.195"


def test_get_client_id_untrusted_direct_client_ignores_spoofed_header() -> None:
    request = MagicMock()
    request.headers = {"x-forwarded-for": "1.2.3.4"}
    request.client = MagicMock()
    request.client.host = "198.51.100.55"  # Direct connection from non-proxy client
    # Direct IP must be returned; spoofed header is ignored
    assert get_client_id(request, trusted_proxies={"127.0.0.1"}) == "198.51.100.55"


def test_get_client_id_unknown() -> None:
    request = MagicMock()
    request.headers = {}
    request.client = None
    assert get_client_id(request) == "unknown"


# --------------------------------------------------------------------------- #
# Pipeline API endpoint tests                                                  #
# --------------------------------------------------------------------------- #

class TestPipelineEndpoints:
    """Integration tests using FastAPI TestClient with mocked gateway."""

    _GENERATE_PATH = "/pipeline/generate"
    _STATUS_PATH = "/pipeline/status"
    _CACHE_STATS_PATH = "/pipeline/cache/stats"
    _FLUSH_CACHE_PATH = "/pipeline/cache"
    _RL_STATS_PATH = "/pipeline/rate-limiter/stats"

    def test_status_endpoint(self, client: TestClient) -> None:
        resp = client.get(self._STATUS_PATH)
        assert resp.status_code == 200
        body = resp.json()
        assert "cache" in body
        assert "rate_limiter" in body
        assert "hits" in body["cache"]
        assert "max_requests" in body["rate_limiter"]

    def test_cache_stats_endpoint(self, client: TestClient) -> None:
        resp = client.get(self._CACHE_STATS_PATH)
        assert resp.status_code == 200
        body = resp.json()
        assert body["hits"] == 0
        assert body["misses"] == 0
        assert body["size"] == 0

    def test_flush_cache_endpoint(self, client: TestClient) -> None:
        resp = client.delete(self._FLUSH_CACHE_PATH)
        assert resp.status_code == 200
        assert resp.json()["removed"] == 0

    def test_flush_cache_with_admin_key_protection(self, client: TestClient) -> None:
        from pydantic import SecretStr

        from app.core.config import get_settings

        settings = get_settings()
        original_key = settings.pipeline_admin_api_key
        try:
            settings.pipeline_admin_api_key = SecretStr("secret-admin-123")

            # 1. Missing auth header -> 401
            resp = client.delete(self._FLUSH_CACHE_PATH)
            assert resp.status_code == 401
            assert resp.json()["detail"]["error"] == "unauthorized"

            # 2. Wrong auth header -> 401
            resp = client.delete(self._FLUSH_CACHE_PATH, headers={"X-Admin-Key": "wrong"})
            assert resp.status_code == 401

            # 3. Valid X-Admin-Key -> 200
            resp = client.delete(
                self._FLUSH_CACHE_PATH, headers={"X-Admin-Key": "secret-admin-123"}
            )
            assert resp.status_code == 200
            assert resp.json()["removed"] == 0

            # 4. Valid Authorization: Bearer -> 200
            resp = client.delete(
                self._FLUSH_CACHE_PATH,
                headers={"Authorization": "Bearer secret-admin-123"},
            )
            assert resp.status_code == 200
        finally:
            settings.pipeline_admin_api_key = original_key

    def test_rate_limiter_stats_endpoint(self, client: TestClient) -> None:
        resp = client.get(self._RL_STATS_PATH)
        assert resp.status_code == 200
        body = resp.json()
        assert "enabled" in body
        assert "max_requests" in body
        assert "window_seconds" in body

    @patch("app.api.pipeline.GatewayOrchestrator")
    def test_generate_cache_miss_then_hit(
        self, mock_orchestrator_cls: MagicMock, client: TestClient
    ) -> None:
        """First call hits the gateway; second identical call is served from cache."""
        mock_orchestrator = MagicMock()
        mock_orchestrator.execute = AsyncMock(return_value=_make_gateway_result())
        mock_orchestrator_cls.return_value = mock_orchestrator

        payload = {"prompt": "What is 1+1?", "use_cache": True}

        # First call — cache miss
        resp1 = client.post(self._GENERATE_PATH, json=payload)
        assert resp1.status_code == 200
        body1 = resp1.json()
        assert body1["pipeline"]["cache_hit"] is False
        assert body1["text"] == "Hello from mock LLM."
        assert mock_orchestrator.execute.call_count == 1

        # Second call — should be a cache hit with a fresh unique request_id
        resp2 = client.post(self._GENERATE_PATH, json=payload)
        assert resp2.status_code == 200
        body2 = resp2.json()
        assert body2["pipeline"]["cache_hit"] is True
        assert body1["request_id"] != body2["request_id"]
        assert len(body2["request_id"]) > 0
        # Gateway must NOT have been called a second time
        assert mock_orchestrator.execute.call_count == 1

    @patch("app.api.pipeline.GatewayOrchestrator")
    def test_generate_use_cache_false_always_calls_gateway(
        self, mock_orchestrator_cls: MagicMock, client: TestClient
    ) -> None:
        mock_orchestrator = MagicMock()
        mock_orchestrator.execute = AsyncMock(return_value=_make_gateway_result())
        mock_orchestrator_cls.return_value = mock_orchestrator

        payload = {"prompt": "Skip cache please.", "use_cache": False}
        client.post(self._GENERATE_PATH, json=payload)
        client.post(self._GENERATE_PATH, json=payload)
        assert mock_orchestrator.execute.call_count == 2

    @patch("app.api.pipeline.GatewayOrchestrator")
    def test_generate_different_prompts_separate_cache_entries(
        self, mock_orchestrator_cls: MagicMock, client: TestClient
    ) -> None:
        mock_orchestrator = MagicMock()
        mock_orchestrator.execute = AsyncMock(return_value=_make_gateway_result())
        mock_orchestrator_cls.return_value = mock_orchestrator

        client.post(self._GENERATE_PATH, json={"prompt": "prompt A", "use_cache": True})
        client.post(self._GENERATE_PATH, json={"prompt": "prompt B", "use_cache": True})
        assert mock_orchestrator.execute.call_count == 2

    @patch("app.api.pipeline.GatewayOrchestrator")
    def test_generate_returns_pipeline_metadata(
        self, mock_orchestrator_cls: MagicMock, client: TestClient
    ) -> None:
        mock_orchestrator = MagicMock()
        mock_orchestrator.execute = AsyncMock(return_value=_make_gateway_result())
        mock_orchestrator_cls.return_value = mock_orchestrator

        resp = client.post(self._GENERATE_PATH, json={"prompt": "Tell me a joke."})
        assert resp.status_code == 200
        body = resp.json()
        assert "pipeline" in body
        pipeline = body["pipeline"]
        assert isinstance(pipeline["cache_hit"], bool)
        assert isinstance(pipeline["cache_key"], str)
        assert len(pipeline["cache_key"]) == 32
        assert isinstance(pipeline["rate_limit_remaining"], int)

    @patch("app.api.pipeline.GatewayOrchestrator")
    def test_generate_invalid_model_override_returns_422(
        self, mock_orchestrator_cls: MagicMock, client: TestClient
    ) -> None:
        from app.routing.router import InvalidModelOverrideError

        mock_orchestrator = MagicMock()
        mock_orchestrator.execute = AsyncMock(
            side_effect=InvalidModelOverrideError("bad model")
        )
        mock_orchestrator_cls.return_value = mock_orchestrator

        resp = client.post(
            self._GENERATE_PATH,
            json={"prompt": "test", "model_override": "bad-model"},
        )
        assert resp.status_code == 422
        assert resp.json()["detail"]["error"] == "invalid_model_override"

    @patch("app.api.pipeline.GatewayOrchestrator")
    def test_generate_all_providers_failed_returns_502(
        self, mock_orchestrator_cls: MagicMock, client: TestClient
    ) -> None:
        mock_orchestrator = MagicMock()
        mock_orchestrator.execute = AsyncMock(
            side_effect=AllProvidersFailedError(
                "both failed",
                primary_provider="gemini",
                primary_error="quota",
                fallback_provider="openai",
                fallback_error="credits",
            )
        )
        mock_orchestrator_cls.return_value = mock_orchestrator

        resp = client.post(self._GENERATE_PATH, json={"prompt": "test"})
        assert resp.status_code == 502
        assert resp.json()["detail"]["error"] == "all_providers_failed"

    def test_generate_rate_limit_enforced(self, client: TestClient) -> None:
        """With a 1-request window, the second request should be rate-limited."""
        import app.core.rate_limiter as rl_mod

        # Inject a fresh strict limiter
        strict_limiter = RateLimiter(max_requests=1, window_seconds=60, enabled=True)
        rl_mod._limiter_instance = strict_limiter  # noqa: SLF001

        with patch("app.api.pipeline.GatewayOrchestrator") as mock_cls:
            mock_inst = MagicMock()
            mock_inst.execute = AsyncMock(return_value=_make_gateway_result())
            mock_cls.return_value = mock_inst

            resp1 = client.post(self._GENERATE_PATH, json={"prompt": "first"})
            assert resp1.status_code == 200

            resp2 = client.post(self._GENERATE_PATH, json={"prompt": "second"})
            assert resp2.status_code == 429
            detail = resp2.json()["detail"]
            assert detail["error"] == "rate_limit_exceeded"
            assert "retry_after_seconds" in detail

    @patch("app.api.pipeline.GatewayOrchestrator")
    def test_generate_bypass_rate_limit(
        self, mock_orchestrator_cls: MagicMock, client: TestClient
    ) -> None:
        import app.core.rate_limiter as rl_mod

        # Exhaust quota
        strict_limiter = RateLimiter(max_requests=1, window_seconds=60, enabled=True)
        rl_mod._limiter_instance = strict_limiter  # noqa: SLF001

        mock_orchestrator = MagicMock()
        mock_orchestrator.execute = AsyncMock(return_value=_make_gateway_result())
        mock_orchestrator_cls.return_value = mock_orchestrator

        # Exhaust 1 slot
        client.post(self._GENERATE_PATH, json={"prompt": "first", "bypass_rate_limit": False})

        # With bypass=True the second request must still succeed
        resp = client.post(
            self._GENERATE_PATH,
            json={"prompt": "second", "bypass_rate_limit": True},
        )
        assert resp.status_code == 200

    @patch("app.api.pipeline.GatewayOrchestrator")
    def test_flush_cache_then_gateway_called_again(
        self, mock_orchestrator_cls: MagicMock, client: TestClient
    ) -> None:
        mock_orchestrator = MagicMock()
        mock_orchestrator.execute = AsyncMock(return_value=_make_gateway_result())
        mock_orchestrator_cls.return_value = mock_orchestrator

        payload = {"prompt": "cache me", "use_cache": True}
        client.post(self._GENERATE_PATH, json=payload)  # fills cache
        client.delete(self._FLUSH_CACHE_PATH)  # flush
        client.post(self._GENERATE_PATH, json=payload)  # should re-hit gateway
        assert mock_orchestrator.execute.call_count == 2

    @patch("app.api.pipeline.GatewayOrchestrator")
    def test_cache_stats_reflect_usage(
        self, mock_orchestrator_cls: MagicMock, client: TestClient
    ) -> None:
        mock_orchestrator = MagicMock()
        mock_orchestrator.execute = AsyncMock(return_value=_make_gateway_result())
        mock_orchestrator_cls.return_value = mock_orchestrator

        payload = {"prompt": "count me", "use_cache": True}
        client.post(self._GENERATE_PATH, json=payload)  # miss
        client.post(self._GENERATE_PATH, json=payload)  # hit

        resp = client.get(self._CACHE_STATS_PATH)
        body = resp.json()
        assert body["hits"] == 1
        assert body["misses"] == 1
        assert body["hit_rate"] == 0.5

    @patch("app.api.pipeline.GatewayOrchestrator")
    def test_generate_model_override_different_cache_key(
        self, mock_orchestrator_cls: MagicMock, client: TestClient
    ) -> None:
        """Requests with different model_override must NOT share cache entries."""
        mock_orchestrator = MagicMock()
        mock_orchestrator.execute = AsyncMock(return_value=_make_gateway_result())
        mock_orchestrator_cls.return_value = mock_orchestrator

        base = {"prompt": "shared prompt", "use_cache": True}
        client.post(self._GENERATE_PATH, json=base)
        client.post(self._GENERATE_PATH, json={**base, "model_override": "gpt-4o"})
        # Different model_override → different key → gateway called twice
        assert mock_orchestrator.execute.call_count == 2
