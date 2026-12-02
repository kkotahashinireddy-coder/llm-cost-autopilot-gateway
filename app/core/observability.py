"""
In-process runtime observability and metrics registry — Phase 8.

Tracks thread-safe operational telemetry complementing persistent SQLite usage
analytics:
- Total / successful / failed requests
- Separate routing latency and upstream provider latency distributions
- ML vs. heuristic vs. model_override routing strategy counts
- Selected model distribution
- Cache hits, misses, and estimated cost avoided by cache hits
- Provider fallback, heuristic fallback, timeout, and retry counts
- Provider-reported token counts and separated estimated vs. actual cost
"""
from __future__ import annotations

import threading
import time
from typing import Any


def _percentile(values: list[float], pct: float) -> float:
    """Return percentile of *values* (0.0 when empty)."""
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round((pct / 100.0) * (len(ordered) - 1))))
    return round(ordered[idx], 3)


def _summarize_latencies(values: list[float]) -> dict[str, float | int]:
    """Return count, avg, median, p95, and max latency summary in ms."""
    if not values:
        return {"count": 0, "avg_ms": 0.0, "median_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0}
    return {
        "count": len(values),
        "avg_ms": round(sum(values) / len(values), 3),
        "median_ms": _percentile(values, 50.0),
        "p95_ms": _percentile(values, 95.0),
        "max_ms": round(max(values), 3),
    }


class MetricsRegistry:
    """Thread-safe application-wide runtime telemetry collector."""

    _MAX_LATENCY_SAMPLES = 2000

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._started_at: float = time.monotonic()
        self.reset()

    def reset(self) -> None:
        """Reset all counters and latency histograms."""
        with self._lock:
            self._started_at = time.monotonic()
            self._total_requests = 0
            self._successful_requests = 0
            self._failed_requests = 0
            self._routing_latencies_ms: list[float] = []
            self._provider_latencies_ms: list[float] = []
            self._per_provider_latencies_ms: dict[str, list[float]] = {}
            self._routing_strategy_counts: dict[str, int] = {
                "ml": 0,
                "heuristic": 0,
                "model_override": 0,
            }
            self._selected_model_counts: dict[str, int] = {}
            self._cache_hits = 0
            self._cache_misses = 0
            self._cache_avoided_estimated_cost_usd = 0.0
            self._provider_fallback_count = 0
            self._heuristic_fallback_count = 0
            self._timeout_count = 0
            self._retry_count = 0
            self._timeouts_by_provider: dict[str, int] = {}
            self._retries_by_provider: dict[str, int] = {}
            self._prompt_tokens = 0
            self._candidate_tokens = 0
            self._reasoning_tokens = 0
            self._total_tokens = 0
            self._estimated_cost_usd = 0.0
            self._actual_reported_cost_usd = 0.0
            self._actual_cost_recorded_count = 0

    def _append_latency(self, bucket: list[float], value: float) -> None:
        if len(bucket) >= self._MAX_LATENCY_SAMPLES:
            del bucket[: self._MAX_LATENCY_SAMPLES // 2]
        bucket.append(max(0.0, value))

    def record_retry(self, provider: str) -> None:
        """Increment retry counter for *provider*."""
        with self._lock:
            p = provider.lower()
            self._retry_count += 1
            self._retries_by_provider[p] = self._retries_by_provider.get(p, 0) + 1

    def record_timeout(self, provider: str) -> None:
        """Increment timeout counter for *provider*."""
        with self._lock:
            p = provider.lower()
            self._timeout_count += 1
            self._timeouts_by_provider[p] = self._timeouts_by_provider.get(p, 0) + 1

    def record_cache_hit(self, *, avoided_estimated_cost_usd: float = 0.0) -> None:
        """Record a pipeline cache hit and the upstream estimated cost avoided."""
        with self._lock:
            self._total_requests += 1
            self._successful_requests += 1
            self._cache_hits += 1
            self._cache_avoided_estimated_cost_usd += max(0.0, avoided_estimated_cost_usd)

    def record_cache_miss(self) -> None:
        """Record a pipeline cache miss."""
        with self._lock:
            self._cache_misses += 1

    def record_gateway_execution(
        self,
        *,
        success: bool,
        routing_strategy: str,
        selected_model: str,
        final_provider: str,
        routing_latency_ms: float,
        provider_latency_ms: float,
        provider_fallback_used: bool,
        heuristic_fallback_used: bool,
        estimated_cost_usd: float,
        actual_cost_usd: float | None = None,
        prompt_tokens: int | None = None,
        candidate_tokens: int | None = None,
        reasoning_tokens: int | None = None,
        total_tokens: int | None = None,
    ) -> None:
        """Record telemetry for a gateway orchestration execution."""
        with self._lock:
            self._total_requests += 1
            if success:
                self._successful_requests += 1
            else:
                self._failed_requests += 1

            self._append_latency(self._routing_latencies_ms, routing_latency_ms)
            self._append_latency(self._provider_latencies_ms, provider_latency_ms)
            prov_bucket = self._per_provider_latencies_ms.setdefault(
                final_provider.lower(), []
            )
            self._append_latency(prov_bucket, provider_latency_ms)

            strat = routing_strategy or "heuristic"
            self._routing_strategy_counts[strat] = (
                self._routing_strategy_counts.get(strat, 0) + 1
            )
            if selected_model:
                self._selected_model_counts[selected_model] = (
                    self._selected_model_counts.get(selected_model, 0) + 1
                )

            if provider_fallback_used:
                self._provider_fallback_count += 1
            if heuristic_fallback_used:
                self._heuristic_fallback_count += 1

            if prompt_tokens is not None:
                self._prompt_tokens += max(0, prompt_tokens)
            if candidate_tokens is not None:
                self._candidate_tokens += max(0, candidate_tokens)
            if reasoning_tokens is not None:
                self._reasoning_tokens += max(0, reasoning_tokens)
            if total_tokens is not None:
                self._total_tokens += max(0, total_tokens)

            self._estimated_cost_usd += max(0.0, estimated_cost_usd)
            if actual_cost_usd is not None:
                self._actual_reported_cost_usd += max(0.0, actual_cost_usd)
                self._actual_cost_recorded_count += 1

    def snapshot(self) -> dict[str, Any]:
        """Return a JSON-serializable snapshot of all tracked runtime metrics."""
        with self._lock:
            cache_total = self._cache_hits + self._cache_misses
            cache_hit_rate = round(self._cache_hits / cache_total, 4) if cache_total > 0 else 0.0
            gw_execs = self._successful_requests + self._failed_requests - self._cache_hits
            fallback_rate = (
                round(self._provider_fallback_count / gw_execs, 4) if gw_execs > 0 else 0.0
            )
            return {
                "uptime_seconds": round(time.monotonic() - self._started_at, 2),
                "requests": {
                    "total": self._total_requests,
                    "successful": self._successful_requests,
                    "failed": self._failed_requests,
                    "gateway_executions": max(0, gw_execs),
                },
                "latency": {
                    "routing": _summarize_latencies(self._routing_latencies_ms),
                    "provider_overall": _summarize_latencies(self._provider_latencies_ms),
                    "provider_by_name": {
                        name: _summarize_latencies(vals)
                        for name, vals in self._per_provider_latencies_ms.items()
                    },
                },
                "routing": {
                    "strategy_counts": dict(self._routing_strategy_counts),
                    "selected_model_distribution": dict(self._selected_model_counts),
                    "heuristic_fallback_count": self._heuristic_fallback_count,
                },
                "cache": {
                    "hits": self._cache_hits,
                    "misses": self._cache_misses,
                    "hit_rate": cache_hit_rate,
                    "avoided_estimated_cost_usd": round(
                        self._cache_avoided_estimated_cost_usd, 6
                    ),
                },
                "reliability": {
                    "provider_fallback_count": self._provider_fallback_count,
                    "provider_fallback_frequency": fallback_rate,
                    "timeout_count": self._timeout_count,
                    "retry_count": self._retry_count,
                    "timeouts_by_provider": dict(self._timeouts_by_provider),
                    "retries_by_provider": dict(self._retries_by_provider),
                },
                "tokens": {
                    "prompt_tokens": self._prompt_tokens,
                    "candidate_tokens": self._candidate_tokens,
                    "reasoning_tokens": self._reasoning_tokens,
                    "total_tokens": self._total_tokens,
                },
                "cost": {
                    "estimated_total_cost_usd": round(self._estimated_cost_usd, 6),
                    "actual_reported_cost_usd": (
                        round(self._actual_reported_cost_usd, 6)
                        if self._actual_cost_recorded_count > 0
                        else None
                    ),
                    "actual_cost_samples": self._actual_cost_recorded_count,
                },
            }


_registry_instance: MetricsRegistry | None = None


def get_metrics_registry() -> MetricsRegistry:
    """Return the process-wide MetricsRegistry singleton."""
    global _registry_instance  # noqa: PLW0603
    if _registry_instance is None:
        _registry_instance = MetricsRegistry()
    return _registry_instance


def reset_metrics_registry() -> None:
    """Reset the MetricsRegistry singleton (useful in tests)."""
    global _registry_instance  # noqa: PLW0603
    if _registry_instance is not None:
        _registry_instance.reset()
    else:
        _registry_instance = MetricsRegistry()
