"""
API router for routing and analysis endpoints — Phase 3.
"""
from __future__ import annotations

import logging
from typing import Annotated

from fastapi import APIRouter, Body, HTTPException, status

from app.api.schemas import (
    AnalyzePromptRequest,
    AnalyzePromptResponse,
    ComplexitySummary,
    CostSummary,
    RoutingGenerateRequest,
    RoutingGenerateResponse,
    RoutingInfo,
    TokenUsage,
)
from app.routing.analyzer import PromptAnalyzer
from app.routing.gateway import AllProvidersFailedError, GatewayError, GatewayOrchestrator
from app.routing.router import InvalidModelOverrideError

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/routing", tags=["routing"])


@router.post(
    "/analyze",
    response_model=AnalyzePromptResponse,
    status_code=status.HTTP_200_OK,
    summary="Analyze prompt complexity",
    description=(
        "Deterministically evaluates prompt workload complexity and returns "
        "SIMPLE, MEDIUM, or COMPLEX rating with supporting reasons and measurable metrics."
    ),
)
async def analyze_prompt(body: AnalyzePromptRequest) -> AnalyzePromptResponse:
    """Analyze incoming prompt complexity without calling external LLM APIs."""
    logger.info("POST /routing/analyze | length=%d chars", len(body.prompt))
    result = PromptAnalyzer.analyze(body.prompt)
    return AnalyzePromptResponse(
        level=result.level.value,
        score=result.score,
        reasons=result.reasons,
        word_count=result.word_count,
        char_count=result.char_count,
        signals=result.signals,
    )


@router.post(
    "/generate",
    response_model=RoutingGenerateResponse,
    status_code=status.HTTP_200_OK,
    summary="Intelligently route and generate response",
    description=(
        "Analyzes prompt complexity, estimates costs across supported providers, "
        "automatically routes to the optimal model, and safely falls back to the "
        "alternative provider if the primary encounters a temporary failure."
    ),
)
async def routing_generate(
    body: Annotated[
        RoutingGenerateRequest,
        Body(
            openapi_examples={
                "ml_routed_complex": {
                    "summary": "Automatic ML / Gateway Routing",
                    "value": {
                        "prompt": "Compare TCP and UDP protocols with real-world latency trade-offs.",
                        "enable_fallback": True,
                    },
                },
                "manual_model_override": {
                    "summary": "Explicit Model Override",
                    "value": {
                        "prompt": "Summarize quantum tunneling in one sentence.",
                        "model_override": "gemini-3.5-flash",
                        "max_output_tokens": 128,
                    },
                },
            }
        ),
    ],
) -> RoutingGenerateResponse:
    """Intelligently route prompt, execute across providers, and handle automatic fallback."""
    logger.info(
        "POST /routing/generate | length=%d model_override=%s fallback=%s",
        len(body.prompt),
        body.model_override,
        body.enable_fallback,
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
        logger.warning("Invalid model_override in /routing/generate: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={
                "error": "invalid_model_override",
                "message": str(exc),
            },
        ) from exc
    except AllProvidersFailedError as exc:
        logger.error("Gateway: all providers failed: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail={
                "error": "all_providers_failed",
                "message": (
                    f"All providers failed to fulfill request. "
                    f"Primary ({exc.primary_provider}): {exc.primary_error}. "
                    f"Fallback ({exc.fallback_provider}): {exc.fallback_error}."
                ),
            },
        ) from exc
    except GatewayError as exc:
        logger.error("Gateway error: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail={
                "error": "gateway_error",
                "message": str(exc),
            },
        ) from exc
    except Exception as exc:
        logger.error("Gateway execution error: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail={
                "error": "provider_error",
                "message": str(exc),
            },
        ) from exc

    return RoutingGenerateResponse(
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
    )
