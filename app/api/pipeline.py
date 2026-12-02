"""
Phase 5 — Pipeline API router.

Endpoints:

    POST /pipeline/generate
        Full request pipeline: rate-limit check → cache lookup → gateway
        execution → cache store → response.

    GET  /pipeline/status
        Combined cache + rate-limiter status snapshot.

    GET  /pipeline/cache/stats
        Cache performance metrics (hits, misses, hit_rate, etc.).

    DELETE /pipeline/cache
        Flush all cached responses (admin/testing use).

    GET  /pipeline/rate-limiter/stats
        Rate-limiter configuration and active client count.
"""
from __future__ import annotations

import logging
import time
import uuid

from fastapi import APIRouter, HTTPException, Request, status

from app.api.pipeline_schemas import (
    CacheStatsResponse,
    PipelineGenerateRequest,
    PipelineGenerateResponse,
    PipelineMetadata,
    PipelineStatusResponse,
    RateLimiterStatsResponse,
)
from app.api.schemas import (
    ComplexitySummary,
    CostSummary,
    RoutingInfo,
    TokenUsage,
)
from app.core.cache import ResponseCache, get_response_cache
from app.core.config import get_settings
from app.core.observability import get_metrics_registry
from app.core.rate_limiter import RateLimiter, get_client_id, get_rate_limiter
from app.core.security import verify_admin_api_key
from app.routing.gateway import AllProvidersFailedError, GatewayError, GatewayOrchestrator
from app.routing.router import InvalidModelOverrideError

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/pipeline", tags=["pipeline"])


# --------------------------------------------------------------------------- #
# Helpers — resolve singletons lazily so tests can inject custom instances    #
# --------------------------------------------------------------------------- #

def _cache() -> ResponseCache:
    settings = get_settings()
    return get_response_cache(
        ttl_seconds=settings.pipeline_cache_ttl_seconds,
        max_size=settings.pipeline_cache_max_size,
        redis_enabled=settings.redis_enabled,
        redis_url=settings.redis_url,
        redis_key_prefix=settings.redis_key_prefix,
        redis_connect_timeout_seconds=settings.redis_connect_timeout_seconds,
    )


def _limiter() -> RateLimiter:
    settings = get_settings()
    return get_rate_limiter(
        max_requests=settings.pipeline_rate_limit_max_requests,
        window_seconds=settings.pipeline_rate_limit_window_seconds,
        enabled=settings.pipeline_rate_limit_enabled,
    )


# --------------------------------------------------------------------------- #
# POST /pipeline/generate                                                      #
# --------------------------------------------------------------------------- #

@router.post(
    "/generate",
    response_model=PipelineGenerateResponse,
    status_code=status.HTTP_200_OK,
    summary="Pipeline: generate with caching and rate limiting",
    description=(
        "Full request pipeline:\n\n"
        "1. **Rate-limit check** — rejects requests exceeding the per-client "
        "sliding-window limit with HTTP 429.\n"
        "2. **Cache lookup** — returns a previously cached response instantly "
        "when ``use_cache=true`` and an identical request was made within the "
        "cache TTL window.\n"
        "3. **Gateway execution** — routes prompt to the optimal LLM provider "
        "with automatic fallback.\n"
        "4. **Cache store** — saves successful responses for future cache hits."
    ),
)
async def pipeline_generate(
    body: PipelineGenerateRequest,
    request: Request,
) -> PipelineGenerateResponse:
    """Execute the full request pipeline: rate-limit → cache → gateway → cache store."""
    settings = get_settings()
    client_id = get_client_id(request, settings.trusted_proxies)
    cache = _cache()
    limiter = _limiter()

    # ------------------------------------------------------------------ #
    # Step 1: Rate-limit check                                            #
    # ------------------------------------------------------------------ #
    if not body.bypass_rate_limit:
        allowed, remaining, retry_after = await limiter.check(client_id)
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail={
                    "error": "rate_limit_exceeded",
                    "message": (
                        f"Rate limit exceeded. Retry after {retry_after:.1f} seconds."
                    ),
                    "retry_after_seconds": retry_after,
                },
                headers={"Retry-After": str(int(retry_after) + 1)},
            )
    else:
        remaining = limiter._max_requests  # noqa: SLF001

    # ------------------------------------------------------------------ #
    # Step 2: Cache lookup                                                #
    # ------------------------------------------------------------------ #
    cache_key = ResponseCache.make_key(
        body.prompt,
        model_override=body.model_override,
        max_output_tokens=body.max_output_tokens,
        enable_fallback=body.enable_fallback,
    )

    metrics = get_metrics_registry()
    cache_t0 = time.perf_counter()
    raw_cached: PipelineGenerateResponse | dict[str, object] | None = None
    if body.use_cache:
        raw_cached = await cache.get(cache_key)

    if raw_cached is not None:
        cached = (
            PipelineGenerateResponse.model_validate(raw_cached)
            if isinstance(raw_cached, dict)
            else raw_cached
        )
        cache_latency_ms = round((time.perf_counter() - cache_t0) * 1000.0, 2)
        avoided_cost = (
            cached.cost.actual_total_cost
            if cached.cost.actual_total_cost is not None
            else cached.cost.estimated_total_cost
        )
        metrics.record_cache_hit(avoided_estimated_cost_usd=avoided_cost)
        logger.info(
            "Pipeline CACHE HIT  key=%s client=%s avoided_cost=$%.6f",
            cache_key,
            client_id,
            avoided_cost,
        )
        # Cache hits consume zero upstream tokens and incur $0.00 actual provider cost
        zero_cost = cached.cost.model_copy(
            update={
                "actual_input_cost": 0.0,
                "actual_output_cost": 0.0,
                "actual_total_cost": 0.0,
            }
        )
        zero_usage = TokenUsage(
            prompt_tokens=0,
            candidate_tokens=0,
            total_tokens=0,
            reasoning_tokens=0,
        )
        return cached.model_copy(
            update={
                "request_id": str(uuid.uuid4()),
                "latency_ms": cache_latency_ms,
                "cost": zero_cost,
                "usage": zero_usage,
                "pipeline": PipelineMetadata(
                    cache_hit=True,
                    cache_key=cache_key,
                    rate_limit_remaining=remaining,
                ),
            }
        )

    metrics.record_cache_miss()

    # ------------------------------------------------------------------ #
    # Step 3: Gateway execution                                           #
    # ------------------------------------------------------------------ #
    logger.info(
        "Pipeline CACHE MISS key=%s client=%s model_override=%s",
        cache_key,
        client_id,
        body.model_override,
    )

    orchestrator = GatewayOrchestrator()
    try:
        result = await orchestrator.execute(
            body.prompt,
            model_override=body.model_override,
            max_output_tokens=body.max_output_tokens,
            enable_fallback=body.enable_fallback,
        )
    except InvalidModelOverrideError as exc:
        logger.warning("Pipeline invalid model_override: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={"error": "invalid_model_override", "message": str(exc)},
        ) from exc
    except AllProvidersFailedError as exc:
        logger.error("Pipeline all providers failed: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail={
                "error": "all_providers_failed",
                "message": (
                    f"All providers failed. "
                    f"Primary ({exc.primary_provider}): {exc.primary_error}. "
                    f"Fallback ({exc.fallback_provider}): {exc.fallback_error}."
                ),
            },
        ) from exc
    except GatewayError as exc:
        logger.error("Pipeline gateway error: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail={"error": "gateway_error", "message": str(exc)},
        ) from exc
    except Exception as exc:
        logger.error("Pipeline unexpected error: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail={"error": "provider_error", "message": str(exc)},
        ) from exc

    # ------------------------------------------------------------------ #
    # Step 4: Build response object                                       #
    # ------------------------------------------------------------------ #
    response = PipelineGenerateResponse(
        text=result.text,
        provider=result.provider,
        model=result.model,
        complexity=ComplexitySummary(
            level=result.complexity_level,
            score=result.complexity_score,
        ),
        routing=RoutingInfo(
            reason=result.decision_reason,
            fallback_used=result.fallback_used,
            original_provider=result.original_provider,
            fallback_reason=result.fallback_reason,
            routing_strategy=result.routing_strategy,
            selected_classifier=result.selected_classifier,
            heuristic_fallback_used=result.heuristic_fallback_used,
            is_demo_mock=result.is_demo_mock,
        ),
        cost=CostSummary(
            estimated_input_cost=result.estimated_cost.estimated_input_cost,
            estimated_output_cost=result.estimated_cost.estimated_output_cost,
            estimated_total_cost=result.estimated_cost.estimated_total_cost,
            actual_input_cost=(
                result.actual_cost.estimated_input_cost if result.actual_cost else None
            ),
            actual_output_cost=(
                result.actual_cost.estimated_output_cost if result.actual_cost else None
            ),
            actual_total_cost=(
                result.actual_cost.estimated_total_cost if result.actual_cost else None
            ),
            cost_basis="actual_tokens" if result.actual_cost else "estimated_tokens",
            pricing_provider=(
                result.actual_cost.provider if result.actual_cost else result.provider
            ),
            pricing_model=(
                result.actual_cost.model if result.actual_cost else result.model
            ),
            currency=result.estimated_cost.currency,
            is_estimate=result.estimated_cost.is_estimate,
        ),
        usage=TokenUsage(
            prompt_tokens=result.prompt_tokens,
            candidate_tokens=result.candidate_tokens,
            total_tokens=result.total_tokens,
            reasoning_tokens=result.reasoning_tokens,
        ),
        latency_ms=result.latency_ms,
        request_id=result.request_id,
        pipeline=PipelineMetadata(
            cache_hit=False,
            cache_key=cache_key,
            rate_limit_remaining=remaining,
        ),
    )

    # ------------------------------------------------------------------ #
    # Step 5: Persist in cache                                            #
    # ------------------------------------------------------------------ #
    if body.use_cache:
        await cache.set(cache_key, response)

    return response


# --------------------------------------------------------------------------- #
# GET /pipeline/status                                                         #
# --------------------------------------------------------------------------- #

@router.get(
    "/status",
    response_model=PipelineStatusResponse,
    summary="Pipeline status",
    description="Returns a combined snapshot of cache performance and rate-limiter configuration.",
)
async def pipeline_status() -> PipelineStatusResponse:
    """Return combined cache + rate-limiter status."""
    cache_stats = _cache().stats()
    limiter_stats = _limiter().stats()

    return PipelineStatusResponse(
        cache=CacheStatsResponse.model_validate(cache_stats),
        rate_limiter=RateLimiterStatsResponse.model_validate(limiter_stats),
    )


# --------------------------------------------------------------------------- #
# GET /pipeline/cache/stats                                                    #
# --------------------------------------------------------------------------- #

@router.get(
    "/cache/stats",
    response_model=CacheStatsResponse,
    summary="Cache performance statistics",
    description="Returns hit/miss/eviction counts, current cache size, and hit rate.",
)
async def cache_stats() -> CacheStatsResponse:
    """Return current cache performance metrics."""
    return CacheStatsResponse.model_validate(_cache().stats())


# --------------------------------------------------------------------------- #
# DELETE /pipeline/cache                                                       #
# --------------------------------------------------------------------------- #

@router.delete(
    "/cache",
    summary="Flush response cache",
    description="Removes all cached LLM responses. Requires admin authorization when configured.",
)
async def flush_cache(request: Request) -> dict[str, int]:
    """Evict all entries from the response cache.

    If ``PIPELINE_ADMIN_API_KEY`` is configured, the request must supply
    a matching ``X-Admin-Key`` or ``Authorization: Bearer <key>`` header.
    """
    settings = get_settings()
    verify_admin_api_key(request, settings)

    removed = await _cache().clear()
    return {"removed": removed}


# --------------------------------------------------------------------------- #
# GET /pipeline/rate-limiter/stats                                             #
# --------------------------------------------------------------------------- #

@router.get(
    "/rate-limiter/stats",
    response_model=RateLimiterStatsResponse,
    summary="Rate-limiter statistics",
    description="Returns rate-limiter configuration and active tracked client count.",
)
async def rate_limiter_stats() -> RateLimiterStatsResponse:
    """Return rate-limiter config and client tracking snapshot."""
    return RateLimiterStatsResponse.model_validate(_limiter().stats())
