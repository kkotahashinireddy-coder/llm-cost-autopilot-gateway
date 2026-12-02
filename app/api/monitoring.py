"""
Production observability and monitoring endpoints — Phase 8.

Endpoints under ``/monitoring/*`` (complementing ``/analytics/*``,
``/pipeline/*``, and ``/evaluation/*`` without duplicating them):
    GET /monitoring/metrics    — Real-time runtime telemetry snapshot.
    GET /monitoring/health     — Comprehensive dependency readiness probe.
    GET /monitoring/readiness  — Lightweight container readiness check.
"""
from __future__ import annotations

import logging
import sqlite3
from typing import Any

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from app.core.cache import get_response_cache
from app.core.config import get_settings
from app.core.observability import get_metrics_registry
from app.core.rate_limiter import get_rate_limiter
from app.routing.health_tracker import ProviderHealthTracker
from app.routing.ml_router import get_ml_router

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/monitoring", tags=["monitoring"])


@router.get(
    "/metrics",
    summary="Runtime gateway observability metrics",
    description=(
        "Returns real-time operational telemetry: request counts, routing vs. "
        "provider latency, ML vs. heuristic usage, model distribution, cache "
        "hit/miss counts, fallbacks, timeouts, retries, tokens, and costs."
    ),
    responses={
        200: {
            "description": "Runtime gateway telemetry snapshot",
            "content": {
                "application/json": {
                    "example": {
                        "service": "LLM Cost Autopilot Gateway",
                        "version": "0.1.0",
                        "environment": "development",
                        "metrics": {
                            "uptime_seconds": 124.5,
                            "requests": {"total": 12, "successful": 12, "failed": 0},
                            "routing": {
                                "strategy_counts": {"ml": 10, "heuristic": 2, "model_override": 0},
                                "selected_model_distribution": {"gemini-3.5-flash": 7, "gpt-4o": 5},
                            },
                            "cache": {"hits": 3, "misses": 9, "hit_rate": 0.25},
                        },
                    }
                }
            },
        }
    },
)
async def get_monitoring_metrics() -> dict[str, Any]:
    """Return runtime observability snapshot."""
    settings = get_settings()
    metrics = get_metrics_registry().snapshot()
    cache_stats = get_response_cache(
        ttl_seconds=settings.pipeline_cache_ttl_seconds,
        max_size=settings.pipeline_cache_max_size,
        redis_enabled=settings.redis_enabled,
        redis_url=settings.redis_url,
        redis_key_prefix=settings.redis_key_prefix,
        redis_connect_timeout_seconds=settings.redis_connect_timeout_seconds,
    ).stats()
    limiter_stats = get_rate_limiter(
        max_requests=settings.pipeline_rate_limit_max_requests,
        window_seconds=settings.pipeline_rate_limit_window_seconds,
        enabled=settings.pipeline_rate_limit_enabled,
    ).stats()

    return {
        "service": settings.app_name,
        "version": settings.app_version,
        "environment": settings.environment,
        "metrics": metrics,
        "cache_backend": cache_stats,
        "rate_limiter": limiter_stats,
    }


@router.get(
    "/health",
    summary="Production dependency health check",
    description=(
        "Inspects SQLite database connectivity, ML router artifacts, optional "
        "Redis cache connectivity, and provider circuit-breaker states."
    ),
    responses={
        200: {
            "description": "Gateway dependency health breakdown",
            "content": {
                "application/json": {
                    "example": {
                        "status": "healthy",
                        "environment": "development",
                        "checks": {
                            "database": {"healthy": True, "path": "gateway.db"},
                            "ml_routing": {"enabled": True, "healthy": True, "active_model": "gradient_boosting"},
                            "cache": {"backend": "memory", "redis_enabled": False, "redis_reachable": None},
                        },
                    }
                }
            },
        }
    },
)
async def monitoring_health() -> JSONResponse:
    """Return deep dependency health status for production monitoring."""
    settings = get_settings()

    # 1. SQLite check
    db_ok = False
    try:
        with sqlite3.connect(settings.database_path, timeout=5.0) as conn:
            res = conn.execute("PRAGMA quick_check;").fetchone()
            db_ok = bool(res and res[0] == "ok")
    except Exception as exc:
        logger.warning("Monitoring health SQLite check failed: %s", exc)
        db_ok = False

    # 2. ML artifacts check
    ml_router = get_ml_router()
    await ml_router.ensure_loaded()
    ml_info = ml_router.get_models_info()
    ml_ok = (not ml_router.is_enabled) or (
        bool(ml_info["pipeline_loaded"])
        and any(m["is_loaded"] for m in ml_info["models"])
        and not ml_info["config_error"]
    )

    # 3. Optional Redis check
    cache = get_response_cache(
        ttl_seconds=settings.pipeline_cache_ttl_seconds,
        max_size=settings.pipeline_cache_max_size,
        redis_enabled=settings.redis_enabled,
        redis_url=settings.redis_url,
        redis_key_prefix=settings.redis_key_prefix,
        redis_connect_timeout_seconds=settings.redis_connect_timeout_seconds,
    )
    redis_ping = await cache.ping_redis()

    # 4. Providers & circuit breakers
    tracker = ProviderHealthTracker.get_instance()
    overall_status = "healthy" if db_ok and ml_ok else "degraded"
    http_code = 200 if db_ok else 503

    return JSONResponse(
        status_code=http_code,
        content={
            "status": overall_status,
            "environment": settings.environment,
            "checks": {
                "database": {"healthy": db_ok, "path": settings.database_path},
                "ml_routing": {
                    "enabled": ml_router.is_enabled,
                    "healthy": ml_ok,
                    "active_model": ml_info["active_model"],
                    "config_error": ml_info["config_error"],
                },
                "cache": {
                    "backend": cache.stats()["backend"],
                    "redis_enabled": settings.redis_enabled,
                    "redis_reachable": redis_ping,
                },
                "providers": {
                    "gemini": {
                        "configured": settings.is_gemini_configured,
                        **tracker.get_status("gemini"),
                    },
                    "openai": {
                        "configured": settings.is_openai_configured,
                        **tracker.get_status("openai"),
                    },
                },
            },
        },
    )


@router.get(
    "/readiness",
    summary="Container readiness probe",
    description="Lightweight readiness probe verifying database connectivity.",
    responses={
        200: {
            "description": "Service is ready to accept traffic",
            "content": {"application/json": {"example": {"status": "ready"}}},
        }
    },
)
async def readiness_probe() -> JSONResponse:
    """Return HTTP 200 when core service dependencies are ready."""
    settings = get_settings()
    try:
        with sqlite3.connect(settings.database_path, timeout=3.0) as conn:
            conn.execute("SELECT 1;").fetchone()
        return JSONResponse(status_code=200, content={"status": "ready"})
    except Exception:
        return JSONResponse(status_code=503, content={"status": "not_ready"})
