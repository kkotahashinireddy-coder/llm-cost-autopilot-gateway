"""
Phase 5 — Pipeline: request/response pipeline with caching and rate limiting.

New schemas added in this module:

- ``PipelineGenerateRequest``  — extended request with pipeline controls.
- ``PipelineGenerateResponse`` — routing response annotated with pipeline metadata.
- ``CacheStats``               — cache performance snapshot.
- ``RateLimiterStats``         — rate-limiter configuration snapshot.
- ``PipelineStatusResponse``   — combined pipeline health status.
"""
from __future__ import annotations

from pydantic import BaseModel, Field

from app.api.schemas import (  # noqa: F401 — re-exported for convenience
    ComplexitySummary,
    CostSummary,
    RoutingInfo,
    TokenUsage,
)


class PipelineGenerateRequest(BaseModel):
    """Request body for POST /pipeline/generate.

    Extends the standard routing request with pipeline-layer options:
    *use_cache* toggles result caching and *bypass_rate_limit* allows trusted
    internal callers to skip rate-limit enforcement.
    """

    prompt: str = Field(
        ...,
        min_length=1,
        max_length=64_000,
        description="The prompt to route and generate a response for.",
        examples=["Explain what an API is in simple words."],
    )
    max_output_tokens: int | None = Field(
        default=None,
        gt=0,
        le=65_536,
        description="Optional maximum token limit for the LLM response.",
    )
    model_override: str | None = Field(
        default=None,
        description="Optional model override to bypass automatic routing.",
    )
    enable_fallback: bool = Field(
        default=True,
        description="Whether to attempt automatic provider fallback on failure.",
    )
    use_cache: bool = Field(
        default=True,
        description=(
            "When True (default), identical requests within the cache TTL "
            "are served from cache without calling external APIs."
        ),
    )
    bypass_rate_limit: bool = Field(
        default=False,
        description="Skip rate-limit check for this request (trusted internal use only).",
    )


class PipelineMetadata(BaseModel):
    """Pipeline-specific metadata appended to every pipeline response."""

    cache_hit: bool = Field(
        ...,
        description="True when the response was served from cache; False on a live call.",
    )
    cache_key: str | None = Field(
        default=None,
        description="Deterministic cache key for this request (SHA-256 prefix).",
    )
    rate_limit_remaining: int = Field(
        ...,
        description="Remaining requests allowed for this client in the current window.",
    )


class PipelineGenerateResponse(BaseModel):
    """Full pipeline response: routing result + pipeline layer metadata."""

    text: str = Field(..., description="Generated text response from the LLM.")
    provider: str = Field(..., description="Provider that produced the response.")
    model: str = Field(..., description="Model that produced the response.")
    complexity: ComplexitySummary = Field(..., description="Prompt complexity breakdown.")
    routing: RoutingInfo = Field(..., description="Routing transparency details.")
    cost: CostSummary = Field(..., description="Cost breakdown (estimate vs actual).")
    usage: TokenUsage = Field(..., description="Token usage reported by the provider.")
    latency_ms: float = Field(..., description="End-to-end execution latency in ms.")
    request_id: str = Field(default="", description="Unique request tracking ID.")
    pipeline: PipelineMetadata = Field(..., description="Pipeline layer metadata.")


class CacheStatsResponse(BaseModel):
    """Cache performance snapshot for GET /pipeline/cache/stats."""

    hits: int = Field(..., description="Number of successful cache lookups.")
    misses: int = Field(..., description="Number of cache misses.")
    evictions: int = Field(..., description="Number of entries evicted from cache.")
    size: int = Field(..., description="Current number of entries in cache.")
    hit_rate: float = Field(..., description="Cache hit ratio (0.0–1.0).")
    ttl_seconds: float = Field(..., description="Configured entry TTL in seconds.")
    max_size: int = Field(..., description="Maximum number of entries allowed.")
    backend: str = Field(default="memory", description="Active cache backend: memory | redis | memory_fallback.")
    redis_enabled: bool = Field(default=False, description="Whether optional Redis cache is enabled.")
    redis_available: bool = Field(default=False, description="Whether Redis backend is reachable.")


class RateLimiterStatsResponse(BaseModel):
    """Rate-limiter configuration snapshot for GET /pipeline/rate-limiter/stats."""

    enabled: bool = Field(..., description="Whether rate limiting is active.")
    max_requests: int = Field(..., description="Request limit per window per client.")
    window_seconds: float = Field(..., description="Sliding window duration in seconds.")
    active_clients: int = Field(..., description="Number of clients tracked.")


class PipelineStatusResponse(BaseModel):
    """Combined pipeline status for GET /pipeline/status."""

    cache: CacheStatsResponse
    rate_limiter: RateLimiterStatsResponse
