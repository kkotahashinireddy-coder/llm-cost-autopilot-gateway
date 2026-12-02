"""
Phase 8 — Production Readiness, Reliability, Redis Cache, Security, Observability & Docker Tests.
"""
from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import yaml
from fastapi import status
from fastapi.testclient import TestClient

from app.core.cache import ResponseCache, reset_response_cache
from app.core.config import Settings, get_settings
from app.core.logging_config import CorrelationIdFilter, SecretRedactionFilter
from app.core.observability import get_metrics_registry, reset_metrics_registry
from app.core.rate_limiter import reset_rate_limiter
from app.core.security import correlation_id_ctx, redact_secrets, sanitize_correlation_id
from app.main import app, create_app
from app.providers.base import ProviderResponse
from app.providers.gemini import GeminiAPIError, GeminiProvider, GeminiTimeoutError
from app.providers.openai import OpenAIAPIError, OpenAIProvider, OpenAITimeoutError
from app.routing.gateway import AllProvidersFailedError, GatewayOrchestrator
from app.routing.ml_router import reset_ml_router
from app.storage.database import UsageRepository


@pytest.fixture(autouse=True)
def _reset_phase8_singletons() -> None:
    reset_metrics_registry()
    reset_response_cache()
    reset_rate_limiter()
    reset_ml_router()
    get_settings.cache_clear()
    yield
    reset_metrics_registry()
    reset_response_cache()
    reset_rate_limiter()
    reset_ml_router()
    get_settings.cache_clear()


def _make_settings(db_path: Path, **overrides: object) -> Settings:
    defaults: dict[str, object] = {
        "database_path": str(db_path),
        "gemini_api_key": "AIzaFakeGeminiTestKey1234567890abcd",
        "gemini_model": "gemini-3.5-flash",
        "openai_api_key": "sk-testFakeOpenAIKey1234567890abcd",
        "openai_model": "gpt-4o-mini",
        "ml_routing_enabled": True,
        "provider_max_retries": 2,
        "provider_retry_base_delay_seconds": 0.0,
        "provider_retry_max_delay_seconds": 0.0,
        "environment": "testing",
    }
    defaults.update(overrides)
    return Settings(**defaults)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- #
# Part 1: Provider Timeouts, Invalid Responses, Retries & Fallback             #
# --------------------------------------------------------------------------- #

class TestReliabilityAndRetries:
    @pytest.mark.asyncio
    async def test_gemini_enforces_async_timeout(self, tmp_path: Path) -> None:
        settings = _make_settings(tmp_path / "t_gem.db", gemini_timeout=0.05)
        provider = GeminiProvider(settings=settings)

        async def slow_call(**_: object) -> object:
            await asyncio.sleep(0.5)
            return MagicMock()

        mock_client = MagicMock()
        mock_client.aio.models.generate_content = slow_call
        with patch.object(provider, "_get_client", return_value=mock_client), pytest.raises(
            GeminiTimeoutError, match="timed out"
        ):
            await provider.generate("Hello")

    @pytest.mark.asyncio
    async def test_openai_enforces_async_timeout_and_rejects_empty_response(
        self, tmp_path: Path
    ) -> None:
        settings = _make_settings(tmp_path / "t_oai.db", openai_timeout=0.05)
        provider = OpenAIProvider(settings=settings)

        async def slow_call(**_: object) -> object:
            await asyncio.sleep(0.5)
            return MagicMock()

        mock_client = MagicMock()
        mock_client.chat.completions.create = slow_call
        with patch.object(provider, "_get_client", return_value=mock_client), pytest.raises(
            OpenAITimeoutError, match="timed out"
        ):
            await provider.generate("Hello")

        # Invalid empty choices payload must raise OpenAIAPIError cleanly
        empty_resp = MagicMock()
        empty_resp.choices = []
        mock_client.chat.completions.create = AsyncMock(return_value=empty_resp)
        with patch.object(provider, "_get_client", return_value=mock_client), pytest.raises(
            OpenAIAPIError, match="empty or invalid response"
        ):
            await provider.generate("Hello")

    @pytest.mark.asyncio
    async def test_gateway_retries_transient_error_then_succeeds(self, tmp_path: Path) -> None:
        db_path = tmp_path / "retry_ok.db"
        settings = _make_settings(
            db_path,
            provider_max_retries=2,
            provider_retry_base_delay_seconds=0.0,
        )
        orchestrator = GatewayOrchestrator(settings=settings, repository=UsageRepository(str(db_path)))

        success_resp = ProviderResponse(
            text="Recovered on 3rd try",
            model="gemini-3.5-flash",
            provider="gemini",
            prompt_token_count=10,
            candidates_token_count=10,
            total_token_count=20,
        )
        mock_p = AsyncMock()
        mock_p.generate = AsyncMock(
            side_effect=[
                GeminiTimeoutError("Timed out #1"),
                GeminiTimeoutError("Timed out #2"),
                success_resp,
            ]
        )

        with patch.object(orchestrator, "_get_provider") as mock_get:
            mock_get.return_value.__aenter__ = AsyncMock(return_value=mock_p)
            mock_get.return_value.__aexit__ = AsyncMock(return_value=False)
            result = await orchestrator.execute("What is 2+2?")

        assert result.text == "Recovered on 3rd try"
        assert result.retry_count == 2
        assert result.fallback_used is False
        assert mock_p.generate.call_count == 3
        snap = get_metrics_registry().snapshot()
        assert snap["reliability"]["retry_count"] == 2
        assert snap["reliability"]["timeout_count"] == 2

    @pytest.mark.asyncio
    async def test_gateway_respects_max_retries_and_does_not_duplicate_fallback_call(
        self, tmp_path: Path
    ) -> None:
        db_path = tmp_path / "retry_fb.db"
        settings = _make_settings(
            db_path,
            provider_max_retries=2,
            provider_retry_base_delay_seconds=0.0,
        )
        orchestrator = GatewayOrchestrator(settings=settings, repository=UsageRepository(str(db_path)))

        primary_p = AsyncMock()
        primary_p.generate = AsyncMock(side_effect=GeminiTimeoutError("Always timeout"))

        fallback_p = AsyncMock()
        fallback_p.generate = AsyncMock(side_effect=OpenAIAPIError("Transient 500", status_code=500, is_retryable=True))

        def factory(name: str) -> MagicMock:
            cm = MagicMock()
            cm.__aenter__ = AsyncMock(return_value=primary_p if name == "gemini" else fallback_p)
            cm.__aexit__ = AsyncMock(return_value=False)
            return cm

        with patch.object(orchestrator, "_get_provider", side_effect=factory), pytest.raises(
            AllProvidersFailedError
        ):
            await orchestrator.execute("What is 2+2?")

        # Primary: 1 initial + 2 retries = 3 calls; Fallback: strictly 1 call (never duplicated)
        assert primary_p.generate.call_count == 3
        assert fallback_p.generate.call_count == 1

    @pytest.mark.asyncio
    async def test_non_retryable_auth_error_fails_over_without_retrying(self, tmp_path: Path) -> None:
        db_path = tmp_path / "no_retry_auth.db"
        settings = _make_settings(db_path, provider_max_retries=3)
        orchestrator = GatewayOrchestrator(settings=settings, repository=UsageRepository(str(db_path)))

        primary_p = AsyncMock()
        primary_p.generate = AsyncMock(
            side_effect=GeminiAPIError("Invalid API key", status_code=403, is_retryable=False)
        )
        fallback_p = AsyncMock()
        fallback_p.generate = AsyncMock(
            return_value=ProviderResponse(
                text="Fallback ok",
                model="gpt-4o-mini",
                provider="openai",
                prompt_token_count=5,
                candidates_token_count=5,
                total_token_count=10,
            )
        )

        def factory(name: str) -> MagicMock:
            cm = MagicMock()
            cm.__aenter__ = AsyncMock(return_value=primary_p if name == "gemini" else fallback_p)
            cm.__aexit__ = AsyncMock(return_value=False)
            return cm

        with patch.object(orchestrator, "_get_provider", side_effect=factory):
            res = await orchestrator.execute("What is 2+2?")

        assert primary_p.generate.call_count == 1
        assert fallback_p.generate.call_count == 1
        assert res.fallback_used is True


# --------------------------------------------------------------------------- #
# Part 2 & 5: Optional Redis Cache, Unavailable Fallback & Cost Accounting     #
# --------------------------------------------------------------------------- #

class TestRedisCacheAndCostAccounting:
    @pytest.mark.asyncio
    async def test_redis_cache_hit_and_miss_with_mock_client(self) -> None:
        store: dict[str, str] = {}

        mock_redis = AsyncMock()
        mock_redis.get = AsyncMock(side_effect=lambda k: store.get(k))

        async def _setex(k: str, _ttl: int, val: str) -> None:
            store[k] = val

        mock_redis.setex = AsyncMock(side_effect=_setex)
        mock_redis.ping = AsyncMock(return_value=True)

        cache = ResponseCache(
            ttl_seconds=60,
            max_size=10,
            redis_enabled=True,
            redis_key_prefix="gw:test:",
            redis_client=mock_redis,
        )
        key = ResponseCache.make_key("Secret prompt text should not be in redis key")
        assert "Secret prompt" not in key

        assert await cache.get(key) is None
        await cache.set(key, {"text": "Cached reply", "status": "ok"})
        # Reject invalid/error responses from cache
        await cache.set("err-key", {"error": "failed", "status": "error"})
        assert "gw:test:err-key" not in store

        hit = await cache.get(key)
        assert hit == {"text": "Cached reply", "status": "ok"}
        stats = cache.stats()
        assert stats["backend"] == "redis"
        assert stats["hits"] == 1
        assert stats["misses"] == 1
        assert await cache.ping_redis() is True

    @pytest.mark.asyncio
    async def test_redis_unavailable_gracefully_falls_back_to_memory(self) -> None:
        broken_redis = AsyncMock()
        broken_redis.get = AsyncMock(side_effect=ConnectionError("redis://:supersecret@localhost:6379 down"))
        broken_redis.setex = AsyncMock(side_effect=ConnectionError("Connection refused"))
        broken_redis.ping = AsyncMock(side_effect=ConnectionError("Connection refused"))

        cache = ResponseCache(
            ttl_seconds=60,
            max_size=10,
            redis_enabled=True,
            redis_client=broken_redis,
        )
        key = ResponseCache.make_key("Fallback test prompt")
        await cache.set(key, {"text": "Stored in local LRU"})
        val = await cache.get(key)

        assert val == {"text": "Stored in local LRU"}
        stats = cache.stats()
        assert stats["backend"] == "memory_fallback"
        assert stats["redis_available"] is False
        assert await cache.ping_redis() is False

    def test_pipeline_cache_hit_zeros_token_usage_and_actual_cost(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "pipe_cost.db"))
        monkeypatch.setenv("GEMINI_API_KEY", "test-gem")
        monkeypatch.setenv("OPENAI_API_KEY", "test-oai")
        get_settings.cache_clear()

        client = TestClient(app)
        fake_resp = ProviderResponse(
            text="Cached response",
            model="gemini-3.5-flash",
            provider="gemini",
            prompt_token_count=100,
            candidates_token_count=200,
            total_token_count=300,
        )

        with patch("app.routing.gateway.GeminiProvider") as MockGemini:
            g_inst = AsyncMock()
            g_inst.generate = AsyncMock(return_value=fake_resp)
            MockGemini.return_value.__aenter__ = AsyncMock(return_value=g_inst)
            MockGemini.return_value.__aexit__ = AsyncMock(return_value=False)

            r1 = client.post("/pipeline/generate", json={"prompt": "What is 2+2?"})
            r2 = client.post("/pipeline/generate", json={"prompt": "What is 2+2?"})

        assert r1.status_code == 200 and r2.status_code == 200
        d1, d2 = r1.json(), r2.json()
        assert d1["pipeline"]["cache_hit"] is False
        assert d1["usage"]["total_tokens"] == 300
        assert d1["cost"]["actual_total_cost"] > 0

        assert d2["pipeline"]["cache_hit"] is True
        assert d2["usage"]["total_tokens"] == 0
        assert d2["cost"]["actual_total_cost"] == 0.0

        metrics = client.get("/monitoring/metrics").json()["metrics"]
        assert metrics["cache"]["hits"] == 1
        assert metrics["cache"]["misses"] == 1
        assert metrics["cache"]["avoided_estimated_cost_usd"] > 0


# --------------------------------------------------------------------------- #
# Part 3 & 4: Security, Redaction, Request Size, CORS, Correlation & Monitor   #
# --------------------------------------------------------------------------- #

class TestSecurityAndObservability:
    def test_secret_redaction_patterns_and_log_filter(self) -> None:
        raw = (
            "Failed auth AIzaSyA1234567890abcdefg12345 and "
            "sk-proj-secretOpenAIKey987654321 and Bearer mySecretToken123 "
            "connecting to redis://:pass1234@redis:6379/0"
        )
        cleaned = redact_secrets(raw)
        assert "AIzaSyA1234567890" not in cleaned
        assert "sk-proj-secretOpenAIKey" not in cleaned
        assert "mySecretToken123" not in cleaned
        assert "pass1234" not in cleaned

        record = logging.LogRecord(
            name="test",
            level=logging.ERROR,
            pathname=__file__,
            lineno=1,
            msg="Key leaked: %s",
            args=("sk-testSecretKeyValue999999",),
            exc_info=None,
        )
        token = correlation_id_ctx.set("corr-abc-123")
        try:
            CorrelationIdFilter().filter(record)
            SecretRedactionFilter().filter(record)
            assert record.correlation_id == "corr-abc-123"
            assert "sk-testSecretKeyValue999999" not in str(record.args)
        finally:
            correlation_id_ctx.reset(token)

    def test_correlation_id_and_payload_size_limit_middleware(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "mw.db"))
        monkeypatch.setenv("MAX_REQUEST_BODY_BYTES", "1024")
        get_settings.cache_clear()

        local_app = create_app()
        client = TestClient(local_app)

        # Valid incoming correlation ID preserved
        resp = client.get("/health", headers={"X-Correlation-ID": "trace-xyz-42"})
        assert resp.status_code == status.HTTP_200_OK
        assert resp.headers["X-Correlation-ID"] == "trace-xyz-42"
        assert resp.headers["X-Content-Type-Options"] == "nosniff"
        assert resp.headers["X-Frame-Options"] == "DENY"

        # Unsafe correlation ID replaced
        assert sanitize_correlation_id("bad\nid\nheader") is None
        resp_gen = client.get("/health", headers={"X-Correlation-ID": "bad header value!"})
        assert resp_gen.headers["X-Correlation-ID"] != "bad header value!"
        assert len(resp_gen.headers["X-Correlation-ID"]) >= 8

        # Oversized request rejected with 413
        oversized = {"prompt": "A" * 2048}
        r413 = client.post("/routing/analyze", json=oversized)
        assert r413.status_code == 413
        assert r413.json()["detail"]["error"] == "payload_too_large"
        assert "X-Correlation-ID" in r413.headers

    def test_monitoring_endpoints_return_metrics_health_and_readiness(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "mon.db"))
        monkeypatch.setenv("GEMINI_API_KEY", "AIzaDummyTestKey1234567890123456")
        get_settings.cache_clear()

        client = TestClient(app)

        fake_resp = ProviderResponse(
            text="ML routed answer",
            model="gemini-3.5-flash",
            provider="gemini",
            prompt_token_count=12,
            candidates_token_count=18,
            total_token_count=30,
        )
        with patch("app.routing.gateway.GeminiProvider") as MockGemini:
            g_inst = AsyncMock()
            g_inst.generate = AsyncMock(return_value=fake_resp)
            MockGemini.return_value.__aenter__ = AsyncMock(return_value=g_inst)
            MockGemini.return_value.__aexit__ = AsyncMock(return_value=False)

            r = client.post("/routing/generate", json={"prompt": "What is the capital of France?"})
            assert r.status_code == 200

        m_resp = client.get("/monitoring/metrics")
        assert m_resp.status_code == 200
        mdata = m_resp.json()["metrics"]
        assert mdata["requests"]["total"] == 1
        assert mdata["requests"]["successful"] == 1
        assert mdata["routing"]["strategy_counts"]["ml"] == 1
        assert mdata["routing"]["selected_model_distribution"]["gemini-3.5-flash"] == 1
        assert mdata["tokens"]["total_tokens"] == 30
        assert mdata["cost"]["estimated_total_cost_usd"] > 0
        assert mdata["cost"]["actual_reported_cost_usd"] > 0
        assert mdata["latency"]["routing"]["count"] == 1
        assert mdata["latency"]["provider_overall"]["count"] == 1

        h_resp = client.get("/monitoring/health")
        assert h_resp.status_code == 200
        hdata = h_resp.json()
        assert hdata["status"] == "healthy"
        assert hdata["checks"]["database"]["healthy"] is True
        assert hdata["checks"]["ml_routing"]["healthy"] is True

        r_resp = client.get("/monitoring/readiness")
        assert r_resp.status_code == 200
        assert r_resp.json()["status"] == "ready"


# --------------------------------------------------------------------------- #
# Part 6: Docker & Deployment Configuration Validation                         #
# --------------------------------------------------------------------------- #

class TestDockerConfiguration:
    def test_dockerfile_dockerignore_and_compose_validity(self) -> None:
        root = Path(__file__).resolve().parent.parent
        dockerfile = root / "Dockerfile"
        dockerignore = root / ".dockerignore"
        compose_file = root / "docker-compose.yml"

        assert dockerfile.is_file()
        assert dockerignore.is_file()
        assert compose_file.is_file()

        df_text = dockerfile.read_text(encoding="utf-8")
        assert "USER appuser" in df_text
        assert "HEALTHCHECK" in df_text
        assert "uvicorn" in df_text
        assert "/app/data" in df_text
        assert "AIza" not in df_text and "sk-" not in df_text

        di_text = dockerignore.read_text(encoding="utf-8")
        assert ".env" in di_text
        assert "*.db" in di_text
        assert ".venv/" in di_text

        compose_data = yaml.safe_load(compose_file.read_text(encoding="utf-8"))
        assert "services" in compose_data
        assert "gateway" in compose_data["services"]
        assert "redis" in compose_data["services"]
        assert "gateway_data" in compose_data.get("volumes", {})
        assert "healthcheck" in compose_data["services"]["gateway"]
        assert "with-redis" in compose_data["services"]["redis"].get("profiles", [])
