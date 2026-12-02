"""
Gateway execution orchestrator with automatic fallback.

Coordinates prompt complexity analysis, intelligent routing, execution across
standardized BaseProvider implementations, and safe fallback if the primary fails.
"""
from __future__ import annotations

import asyncio
import logging
import time
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime

from app.core.config import Settings, get_settings
from app.core.observability import get_metrics_registry
from app.core.security import collect_configured_secrets, redact_secrets
from app.providers.base import BaseProvider, ProviderErrorCategory, ProviderResponse
from app.providers.demo import DemoProvider
from app.providers.gemini import (
    GeminiAPIError,
    GeminiConfigError,
    GeminiProvider,
    GeminiTimeoutError,
)
from app.providers.openai import (
    OpenAIAPIError,
    OpenAIConfigError,
    OpenAIProvider,
    OpenAITimeoutError,
)
from app.routing.analyzer import PromptAnalyzer
from app.routing.cost_estimator import CostEstimate, CostEstimator
from app.routing.health_tracker import ProviderHealthTracker
from app.routing.ml_router import MLPredictionResult, MLRouter, get_ml_router
from app.routing.router import ProviderRouter, RoutingDecision
from app.storage.database import UsageRecord, UsageRepository

logger = logging.getLogger(__name__)

# Recoverable exceptions that trigger automatic fallback to the alternative provider
RECOVERABLE_ERRORS = (
    GeminiAPIError,
    GeminiTimeoutError,
    GeminiConfigError,
    OpenAIAPIError,
    OpenAITimeoutError,
    OpenAIConfigError,
)


class GatewayError(Exception):
    """Base error for gateway execution issues."""


class AllProvidersFailedError(GatewayError):
    """Raised when both primary and fallback providers fail."""

    def __init__(
        self,
        message: str,
        primary_provider: str,
        primary_error: str,
        fallback_provider: str | None = None,
        fallback_error: str | None = None,
    ) -> None:
        super().__init__(message)
        self.primary_provider = primary_provider
        self.primary_error = primary_error
        self.fallback_provider = fallback_provider
        self.fallback_error = fallback_error


@dataclass(frozen=True)
class GatewayExecutionResult:
    """End-to-end execution result returned by the Gateway."""

    text: str
    provider: str
    model: str
    prompt_tokens: int | None
    candidate_tokens: int | None
    total_tokens: int | None
    latency_ms: float
    complexity_level: str
    complexity_score: float
    decision_reason: str
    fallback_used: bool
    original_provider: str
    fallback_reason: str | None
    estimated_cost: CostEstimate
    request_id: str = ""
    actual_cost: CostEstimate | None = None
    reasoning_tokens: int | None = None
    routing_strategy: str = "heuristic"
    selected_classifier: str | None = None
    heuristic_fallback_used: bool = False
    ml_prediction: MLPredictionResult | None = None
    routing_latency_ms: float = 0.0
    provider_latency_ms: float = 0.0
    retry_count: int = 0
    is_demo_mock: bool = False


class GatewayOrchestrator:
    """Executes requests using the intelligent router with transparent fallback and usage tracking."""

    def __init__(
        self,
        settings: Settings | None = None,
        router: ProviderRouter | None = None,
        repository: UsageRepository | None = None,
        ml_router: MLRouter | None = None,
    ) -> None:
        self._custom_settings = settings
        self._settings = settings or get_settings()
        self._router = router or ProviderRouter(self._settings)
        self._repo = repository or UsageRepository(self._settings.database_path)
        self._custom_ml_router = ml_router

    def _resolve_ml_router(self) -> MLRouter:
        """Return injected/custom MLRouter or the application singleton."""
        if self._custom_ml_router is not None:
            return self._custom_ml_router
        if self._custom_settings is not None:
            return MLRouter(settings=self._custom_settings)
        return get_ml_router()

    def _get_provider(self, provider_name: str) -> BaseProvider:
        """Instantiate the concrete provider implementation by name."""
        if provider_name.lower() == "gemini":
            return GeminiProvider(self._settings)
        if provider_name.lower() == "openai":
            return OpenAIProvider(self._settings)
        raise GatewayError(f"Unsupported provider: '{provider_name}'")

    def _redact(self, message: str) -> str:
        """Sanitize error messages using configured secret values and token patterns."""
        return redact_secrets(message, extra_secrets=collect_configured_secrets(self._settings))

    async def _call_provider_with_retry(
        self,
        provider_name: str,
        prompt: str,
        *,
        model: str,
        max_output_tokens: int | None,
        max_retries: int,
    ) -> tuple[ProviderResponse, int]:
        """Execute a provider call with bounded exponential backoff on retryable errors.

        Non-retryable errors (auth failures, quota exhaustion, invalid model, config errors)
        are raised immediately so failover occurs without wasting retries.
        """
        metrics = get_metrics_registry()
        bounded_retries = max(0, min(int(max_retries), 5))
        base_delay = max(0.0, float(getattr(self._settings, "provider_retry_base_delay_seconds", 0.1)))
        max_delay = max(base_delay, float(getattr(self._settings, "provider_retry_max_delay_seconds", 2.0)))

        retries_used = 0
        for attempt in range(bounded_retries + 1):
            try:
                async with self._get_provider(provider_name) as provider:
                    resp = await provider.generate(
                        prompt,
                        model=model,
                        max_output_tokens=max_output_tokens,
                    )
                return resp, retries_used
            except RECOVERABLE_ERRORS as exc:
                cat = getattr(exc, "category", None)
                cat_val = cat.value if isinstance(cat, ProviderErrorCategory) else str(cat)
                if cat_val == ProviderErrorCategory.TIMEOUT.value or "timeout" in type(exc).__name__.lower():
                    metrics.record_timeout(provider_name)

                is_retryable = bool(getattr(exc, "is_retryable", False))
                if not is_retryable or attempt >= bounded_retries:
                    raise

                retries_used += 1
                metrics.record_retry(provider_name)
                delay = min(max_delay, base_delay * (2**attempt))
                logger.warning(
                    "Gateway: retryable error on '%s' (%s), retry %d/%d in %.2fs",
                    provider_name,
                    type(exc).__name__,
                    retries_used,
                    bounded_retries,
                    delay,
                )
                if delay > 0:
                    await asyncio.sleep(delay)

        raise GatewayError(f"Exhausted retries calling provider '{provider_name}'.")

    async def execute(
        self,
        prompt: str,
        *,
        model_override: str | None = None,
        max_output_tokens: int | None = None,
        enable_fallback: bool = True,
        classifier_model: str | None = None,
        routing_strategy_override: str | None = None,
        demo_mode: bool | None = None,
    ) -> GatewayExecutionResult:
        """Route, execute, and fallback if necessary.

        Args:
            prompt: User prompt text.
            model_override: Optional manual model override.
            max_output_tokens: Optional token output limit.
            enable_fallback: Whether to attempt alternative provider on recoverable failure.
            classifier_model: Optional ML classifier override when ML routing is active.
            routing_strategy_override: Force ``"ml"`` or ``"heuristic"`` regardless of default.

        Returns:
            GatewayExecutionResult containing generated text, routing reasoning, and metadata.
        """
        ml_prediction: MLPredictionResult | None = None
        use_ml = (
            routing_strategy_override == "ml"
            if routing_strategy_override is not None
            else bool(getattr(self._settings, "ml_routing_enabled", True))
        )

        # Step 1 & 2: Resolve routing decision via explicit override, MLRouter, or heuristic
        routing_start = time.perf_counter()
        if model_override is not None:
            analysis = PromptAnalyzer.analyze(prompt)
            decision: RoutingDecision = self._router.route(
                prompt=prompt,
                complexity=analysis,
                max_output_tokens=max_output_tokens,
                model_override=model_override,
            )
            primary_model = model_override.strip()
        elif use_ml:
            ml_router = self._resolve_ml_router()
            ml_prediction = await ml_router.predict(prompt, model_name=classifier_model)
            decision = self._router.route_from_ml_prediction(
                prompt=prompt,
                prediction=ml_prediction,
                max_output_tokens=max_output_tokens,
                ml_enabled=ml_router.is_enabled,
                configured_classifier=(
                    classifier_model or ml_router.configured_classifier or ml_router.active_model_name
                ),
            )
            primary_model = decision.selected_model
        else:
            analysis = PromptAnalyzer.analyze(prompt)
            decision = self._router.route(
                prompt=prompt,
                complexity=analysis,
                max_output_tokens=max_output_tokens,
            )
            primary_model = decision.selected_model
        routing_latency_ms = round((time.perf_counter() - routing_start) * 1000.0, 3)

        primary_provider = decision.selected_provider
        # Defense-in-depth: validate provider/model compatibility before sending any API call
        ProviderRouter.validate_provider_model(
            primary_provider,
            primary_model,
            settings=self._settings,
        )

        alt_provider = decision.alternative_provider
        alt_model = decision.alternative_model
        if alt_provider and alt_model:
            ProviderRouter.validate_provider_model(
                alt_provider,
                alt_model,
                settings=self._settings,
            )

        start_time = time.monotonic()
        provider_start = time.perf_counter()
        fallback_used = False
        fallback_reason: str | None = None
        succeeded_provider = primary_provider
        succeeded_model = primary_model
        provider_resp: ProviderResponse | None = None
        retries_used = 0
        health_tracker = ProviderHealthTracker.get_instance()
        metrics = get_metrics_registry()
        visited_providers: set[str] = set()
        max_primary_retries = int(getattr(self._settings, "provider_max_retries", 2))
        is_demo = (
            demo_mode
            if demo_mode is not None
            else bool(getattr(self._settings, "demo_mode", False))
        )

        # Safe Demonstration Mode: execute DemoProvider without external network calls
        if is_demo:
            async with DemoProvider(primary_provider, primary_model) as demo_prov:
                provider_resp = await demo_prov.generate(
                    prompt,
                    model=primary_model,
                    max_output_tokens=max_output_tokens,
                )

        # Step 3: Check circuit availability of primary provider
        primary_avail, primary_unavail_reason = (
            (True, None) if is_demo else health_tracker.is_available(primary_provider)
        )
        if not primary_avail and enable_fallback and alt_provider and alt_provider != primary_provider:
            alt_avail, _ = health_tracker.is_available(alt_provider)
            if alt_avail:
                logger.info(
                    "Gateway: primary '%s' suspended (%s); automatically routing directly to alternative '%s'",
                    primary_provider,
                    primary_unavail_reason,
                    alt_provider,
                )
                visited_providers.add(primary_provider)
                visited_providers.add(alt_provider)
                try:
                    # Single clean attempt on fallback to avoid duplicating expensive provider calls
                    provider_resp, _ = await self._call_provider_with_retry(
                        alt_provider,
                        prompt,
                        model=alt_model or "",
                        max_output_tokens=max_output_tokens,
                        max_retries=0,
                    )
                    health_tracker.record_success(alt_provider)
                    fallback_used = True
                    succeeded_provider = alt_provider
                    succeeded_model = alt_model or ""
                    fallback_reason = (
                        f"Primary provider '{primary_provider}' is temporarily suspended ({primary_unavail_reason}). "
                        f"Directly routed to '{alt_provider}'."
                    )
                except RECOVERABLE_ERRORS as alt_exc:
                    alt_err_msg = self._redact(str(alt_exc))
                    health_tracker.record_failure(
                        alt_provider,
                        getattr(alt_exc, "category", "provider_error"),
                        alt_err_msg,
                    )
                    provider_latency_ms = round((time.perf_counter() - provider_start) * 1000.0, 2)
                    metrics.record_gateway_execution(
                        success=False,
                        routing_strategy=decision.routing_strategy,
                        selected_model=primary_model,
                        final_provider=alt_provider,
                        routing_latency_ms=routing_latency_ms,
                        provider_latency_ms=provider_latency_ms,
                        provider_fallback_used=True,
                        heuristic_fallback_used=decision.heuristic_fallback_used,
                        estimated_cost_usd=0.0,
                    )
                    raise AllProvidersFailedError(
                        message=(
                            f"All providers failed to fulfill request. "
                            f"Primary ('{primary_provider}'): {primary_unavail_reason}. "
                            f"Fallback ('{alt_provider}'): {alt_err_msg}."
                        ),
                        primary_provider=primary_provider,
                        primary_error=primary_unavail_reason or "suspended",
                        fallback_provider=alt_provider,
                        fallback_error=alt_err_msg,
                    ) from alt_exc

        # Attempt primary provider if not already bypassed
        if provider_resp is None:
            visited_providers.add(primary_provider)
            try:
                logger.info("Gateway: attempting primary provider %s (%s)", primary_provider, primary_model)
                provider_resp, retries_used = await self._call_provider_with_retry(
                    primary_provider,
                    prompt,
                    model=primary_model,
                    max_output_tokens=max_output_tokens,
                    max_retries=max_primary_retries,
                )
                health_tracker.record_success(primary_provider)
            except RECOVERABLE_ERRORS as primary_exc:
                primary_err_msg = self._redact(str(primary_exc))
                primary_cat = getattr(primary_exc, "category", "provider_error")
                health_tracker.record_failure(primary_provider, primary_cat, primary_err_msg)
                logger.warning(
                    "Gateway: primary provider '%s' failed (%s): %s",
                    primary_provider,
                    type(primary_exc).__name__,
                    primary_err_msg,
                )

                # Step 4: Safe automatic fallback if enabled (single attempt on fallback)
                if enable_fallback and alt_provider and alt_provider not in visited_providers:
                    visited_providers.add(alt_provider)
                    logger.info(
                        "Gateway: initiating automatic fallback to '%s' (%s)",
                        alt_provider,
                        alt_model,
                    )
                    try:
                        provider_resp, _ = await self._call_provider_with_retry(
                            alt_provider,
                            prompt,
                            model=alt_model or "",
                            max_output_tokens=max_output_tokens,
                            max_retries=0,
                        )
                        health_tracker.record_success(alt_provider)
                        fallback_used = True
                        succeeded_provider = alt_provider
                        succeeded_model = alt_model or ""
                        fallback_reason = (
                            f"Primary provider '{primary_provider}' failed with: {primary_err_msg}. "
                            f"Automatically switched to '{alt_provider}'."
                        )
                    except RECOVERABLE_ERRORS as alt_exc:
                        alt_err_msg = self._redact(str(alt_exc))
                        alt_cat = getattr(alt_exc, "category", "provider_error")
                        health_tracker.record_failure(alt_provider, alt_cat, alt_err_msg)
                        logger.error(
                            "Gateway: alternative fallback provider '%s' also failed: %s",
                            alt_provider,
                            alt_err_msg,
                        )
                        provider_latency_ms = round((time.perf_counter() - provider_start) * 1000.0, 2)
                        self._repo.record_usage(
                            UsageRecord(
                                request_id=str(uuid.uuid4()),
                                timestamp=datetime.now(UTC).isoformat(),
                                prompt_tokens=decision.estimated_cost.estimated_input_tokens,
                                candidate_tokens=0,
                                total_tokens=decision.estimated_cost.estimated_input_tokens,
                                estimated_input_cost=0.0,
                                estimated_output_cost=0.0,
                                estimated_total_cost=0.0,
                                latency_ms=round((time.monotonic() - start_time) * 1000.0, 2),
                                complexity_level=decision.complexity_level,
                                complexity_score=decision.complexity_score,
                                selected_provider=primary_provider,
                                selected_model=primary_model,
                                final_provider=alt_provider,
                                final_model=alt_model or "",
                                fallback_used=True,
                                fallback_reason=f"Both failed: {primary_err_msg}; {alt_err_msg}",
                                status="error",
                                error_category="all_providers_failed",
                                routing_strategy=decision.routing_strategy,
                                selected_classifier=decision.selected_classifier,
                                heuristic_fallback_used=decision.heuristic_fallback_used,
                            )
                        )
                        metrics.record_gateway_execution(
                            success=False,
                            routing_strategy=decision.routing_strategy,
                            selected_model=primary_model,
                            final_provider=alt_provider,
                            routing_latency_ms=routing_latency_ms,
                            provider_latency_ms=provider_latency_ms,
                            provider_fallback_used=True,
                            heuristic_fallback_used=decision.heuristic_fallback_used,
                            estimated_cost_usd=0.0,
                        )
                        raise AllProvidersFailedError(
                            message=(
                                f"All providers failed to fulfill request. "
                                f"Primary ('{primary_provider}'): {primary_err_msg}. "
                                f"Fallback ('{alt_provider}'): {alt_err_msg}."
                            ),
                            primary_provider=primary_provider,
                            primary_error=primary_err_msg,
                            fallback_provider=alt_provider,
                            fallback_error=alt_err_msg,
                        ) from alt_exc
                else:
                    # Fallback disabled or no alternative provider available -> $0.0 incurred cost
                    provider_latency_ms = round((time.perf_counter() - provider_start) * 1000.0, 2)
                    self._repo.record_usage(
                        UsageRecord(
                            request_id=str(uuid.uuid4()),
                            timestamp=datetime.now(UTC).isoformat(),
                            prompt_tokens=decision.estimated_cost.estimated_input_tokens,
                            candidate_tokens=0,
                            total_tokens=decision.estimated_cost.estimated_input_tokens,
                            estimated_input_cost=0.0,
                            estimated_output_cost=0.0,
                            estimated_total_cost=0.0,
                            actual_input_cost=None,
                            actual_output_cost=None,
                            actual_total_cost=None,
                            cost_basis="estimated_tokens",
                            pricing_provider=primary_provider,
                            pricing_model=primary_model,
                            latency_ms=round((time.monotonic() - start_time) * 1000.0, 2),
                            complexity_level=decision.complexity_level,
                            complexity_score=decision.complexity_score,
                            selected_provider=primary_provider,
                            selected_model=primary_model,
                            final_provider=primary_provider,
                            final_model=primary_model,
                            fallback_used=False,
                            fallback_reason=primary_err_msg,
                            status="error",
                            error_category=type(primary_exc).__name__,
                            routing_strategy=decision.routing_strategy,
                            selected_classifier=decision.selected_classifier,
                            heuristic_fallback_used=decision.heuristic_fallback_used,
                        )
                    )
                    metrics.record_gateway_execution(
                        success=False,
                        routing_strategy=decision.routing_strategy,
                        selected_model=primary_model,
                        final_provider=primary_provider,
                        routing_latency_ms=routing_latency_ms,
                        provider_latency_ms=provider_latency_ms,
                        provider_fallback_used=False,
                        heuristic_fallback_used=decision.heuristic_fallback_used,
                        estimated_cost_usd=0.0,
                    )
                    raise

        provider_latency_ms = round((time.perf_counter() - provider_start) * 1000.0, 2)
        latency_ms = round((time.monotonic() - start_time) * 1000.0, 2)
        request_id = str(uuid.uuid4())
        timestamp_now = datetime.now(UTC).isoformat()

        has_actual_tokens = (
            not is_demo
            and provider_resp is not None
            and (
                provider_resp.prompt_token_count is not None
                or provider_resp.candidates_token_count is not None
            )
        )
        prompt_toks = (provider_resp.prompt_token_count or 0) if provider_resp else 0
        cand_toks = (provider_resp.candidates_token_count or 0) if provider_resp else 0
        reasoning_toks = (provider_resp.reasoning_token_count or 0) if provider_resp else 0
        total_toks = (
            (provider_resp.total_token_count or (prompt_toks + cand_toks + reasoning_toks))
            if provider_resp
            else 0
        )

        # Distinguish post-call actual calculated cost (using final provider/model & returned tokens)
        # from pre-call routing estimate; fall back to final provider's heuristic pricing if no tokens returned.
        actual_cost: CostEstimate | None = None
        if has_actual_tokens:
            billable_output_tokens = cand_toks + reasoning_toks
            actual_cost = CostEstimator.calculate_cost_from_tokens(
                provider=succeeded_provider,
                model=succeeded_model,
                input_tokens=prompt_toks,
                output_tokens=billable_output_tokens,
            )
            cost_basis = "actual_tokens"
            pricing_provider = succeeded_provider
            pricing_model = succeeded_model
        elif fallback_used:
            actual_cost = decision.alternative_cost or CostEstimator.calculate_cost(
                provider=succeeded_provider,
                model=succeeded_model,
                prompt=prompt,
                complexity=decision.complexity_level,
                max_output_tokens=max_output_tokens,
            )
            cost_basis = "estimated_tokens"
            pricing_provider = succeeded_provider
            pricing_model = succeeded_model
        else:
            cost_basis = "estimated_tokens"
            pricing_provider = succeeded_provider
            pricing_model = succeeded_model

        # Persist privacy-safe usage record (never stores prompt text or AI completion).
        # Stores pre-call routing estimate and post-call actual cost in separate, distinct fields.
        record = UsageRecord(
            request_id=request_id,
            timestamp=timestamp_now,
            prompt_tokens=prompt_toks,
            candidate_tokens=cand_toks,
            total_tokens=total_toks,
            reasoning_tokens=reasoning_toks,
            estimated_input_cost=decision.estimated_cost.estimated_input_cost,
            estimated_output_cost=decision.estimated_cost.estimated_output_cost,
            estimated_total_cost=decision.estimated_cost.estimated_total_cost,
            actual_input_cost=actual_cost.estimated_input_cost if actual_cost else None,
            actual_output_cost=actual_cost.estimated_output_cost if actual_cost else None,
            actual_total_cost=actual_cost.estimated_total_cost if actual_cost else None,
            cost_basis=cost_basis,
            pricing_provider=pricing_provider,
            pricing_model=pricing_model,
            latency_ms=latency_ms,
            complexity_level=decision.complexity_level,
            complexity_score=decision.complexity_score,
            selected_provider=primary_provider,
            selected_model=primary_model,
            final_provider=succeeded_provider,
            final_model=succeeded_model,
            fallback_used=fallback_used,
            fallback_reason=fallback_reason,
            status="success",
            error_category=None,
            currency=decision.estimated_cost.currency,
            routing_strategy=decision.routing_strategy,
            selected_classifier=decision.selected_classifier,
            heuristic_fallback_used=decision.heuristic_fallback_used,
        )
        self._repo.record_usage(record)
        metrics.record_gateway_execution(
            success=True,
            routing_strategy=decision.routing_strategy,
            selected_model=succeeded_model,
            final_provider=succeeded_provider,
            routing_latency_ms=routing_latency_ms,
            provider_latency_ms=provider_latency_ms,
            provider_fallback_used=fallback_used,
            heuristic_fallback_used=decision.heuristic_fallback_used,
            estimated_cost_usd=decision.estimated_cost.estimated_total_cost,
            actual_cost_usd=actual_cost.estimated_total_cost if actual_cost else None,
            prompt_tokens=provider_resp.prompt_token_count if provider_resp else None,
            candidate_tokens=provider_resp.candidates_token_count if provider_resp else None,
            reasoning_tokens=provider_resp.reasoning_token_count if provider_resp else None,
            total_tokens=provider_resp.total_token_count if provider_resp else None,
        )

        return GatewayExecutionResult(
            text=provider_resp.text if provider_resp else "",
            provider=succeeded_provider,
            model=succeeded_model,
            prompt_tokens=provider_resp.prompt_token_count if provider_resp else None,
            candidate_tokens=provider_resp.candidates_token_count if provider_resp else None,
            total_tokens=provider_resp.total_token_count if provider_resp else None,
            latency_ms=latency_ms,
            complexity_level=decision.complexity_level,
            complexity_score=decision.complexity_score,
            decision_reason=decision.reason,
            fallback_used=fallback_used,
            original_provider=primary_provider,
            fallback_reason=fallback_reason,
            estimated_cost=decision.estimated_cost,
            request_id=request_id,
            actual_cost=actual_cost,
            reasoning_tokens=provider_resp.reasoning_token_count if provider_resp else None,
            routing_strategy=decision.routing_strategy,
            selected_classifier=decision.selected_classifier,
            heuristic_fallback_used=decision.heuristic_fallback_used,
            ml_prediction=ml_prediction,
            routing_latency_ms=routing_latency_ms,
            provider_latency_ms=provider_latency_ms,
            retry_count=retries_used,
            is_demo_mock=is_demo,
        )
