"""
Safe Demonstration Mode router (/demo/*) — Phase 9.

Allows recruiters, interviewers, and evaluators to test end-to-end routing
decisions, cost estimation, usage persistence, and observability without real
API credentials or spending provider quota.
"""
from __future__ import annotations

import logging
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Body, status
from pydantic import BaseModel, Field

from app.api.schemas import (
    ComplexitySummary,
    CostSummary,
    RoutingInfo,
    TokenUsage,
)
from app.core.config import get_settings
from app.routing.gateway import GatewayOrchestrator

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/demo", tags=["demo"])


class DemoGenerateRequest(BaseModel):
    """Request body for POST /demo/generate."""

    prompt: str = Field(
        ...,
        min_length=1,
        max_length=64_000,
        description="Prompt to classify, route, and simulate safely.",
    )
    routing_strategy: Literal["auto", "ml", "heuristic"] = Field(
        default="auto",
        description="Use 'auto' (config default), 'ml', or 'heuristic'.",
    )
    classifier_model: str | None = Field(
        default=None,
        description="Optional ML classifier ('gradient_boosting', 'random_forest', 'logistic_regression').",
    )
    max_output_tokens: int | None = Field(default=None, gt=0, le=65_536)


class DemoGenerateResponse(BaseModel):
    """Response body for POST /demo/generate."""

    demo_mode: bool = Field(
        default=True,
        description="Always True on /demo/generate to distinguish mock responses from live calls.",
    )
    execution_mode: str = Field(default="demo_mock")
    text: str
    provider: str
    model: str
    complexity: ComplexitySummary
    routing: RoutingInfo
    cost: CostSummary
    usage: TokenUsage
    latency_ms: float
    routing_latency_ms: float
    request_id: str


@router.get(
    "/status",
    summary="Demonstration mode status",
    description="Reports whether global DEMO_MODE is active and whether live provider keys are configured.",
)
async def demo_status() -> dict[str, Any]:
    """Return safe demonstration mode configuration status."""
    settings = get_settings()
    return {
        "demo_mode_global": settings.demo_mode,
        "demo_endpoint": "/demo/generate",
        "live_credentials_configured": {
            "gemini": settings.is_gemini_configured,
            "openai": settings.is_openai_configured,
        },
        "ml_routing_enabled": settings.ml_routing_enabled,
        "note": (
            "POST /demo/generate executes real ML/heuristic routing and cost "
            "estimation with simulated mock completions (zero API credits used)."
        ),
    }


@router.post(
    "/generate",
    response_model=DemoGenerateResponse,
    status_code=status.HTTP_200_OK,
    summary="Execute safe simulated routing demonstration (no API keys required)",
    description=(
        "Runs real ML or heuristic prompt classification, provider/model selection, "
        "cost estimation, SQLite persistence, and metrics recording using an offline "
        "simulated mock provider. Mock outputs are clearly labeled and separated from real calls."
    ),
)
async def demo_generate(
    body: Annotated[
        DemoGenerateRequest,
        Body(
            openapi_examples={
                "ml_complex_prompt": {
                    "summary": "ML Routing — Complex Architecture Prompt",
                    "value": {
                        "prompt": (
                            "Design a distributed, highly available event-driven architecture "
                            "using Apache Kafka and CQRS with formal consensus guarantees."
                        ),
                        "routing_strategy": "ml",
                        "classifier_model": "logistic_regression",
                    },
                },
                "heuristic_simple_prompt": {
                    "summary": "Heuristic Routing — Simple Factual Prompt",
                    "value": {
                        "prompt": "What is the capital of France?",
                        "routing_strategy": "heuristic",
                    },
                },
            }
        ),
    ],
) -> DemoGenerateResponse:
    """Safely demonstrate end-to-end gateway routing without calling external APIs."""
    strategy_override = None if body.routing_strategy == "auto" else body.routing_strategy
    orchestrator = GatewayOrchestrator()
    result = await orchestrator.execute(
        body.prompt,
        max_output_tokens=body.max_output_tokens,
        classifier_model=body.classifier_model,
        routing_strategy_override=strategy_override,
        demo_mode=True,
    )

    return DemoGenerateResponse(
        demo_mode=True,
        execution_mode="demo_mock",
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
            is_demo_mock=True,
        ),
        cost=CostSummary(
            estimated_input_cost=result.estimated_cost.estimated_input_cost,
            estimated_output_cost=result.estimated_cost.estimated_output_cost,
            estimated_total_cost=result.estimated_cost.estimated_total_cost,
            actual_input_cost=None,
            actual_output_cost=None,
            actual_total_cost=None,
            cost_basis="estimated_tokens",
            pricing_provider=result.provider,
            pricing_model=result.model,
            currency=result.estimated_cost.currency,
            is_estimate=True,
        ),
        usage=TokenUsage(
            prompt_tokens=result.prompt_tokens,
            candidate_tokens=result.candidate_tokens,
            total_tokens=result.total_tokens,
            reasoning_tokens=result.reasoning_tokens,
        ),
        latency_ms=result.latency_ms,
        routing_latency_ms=result.routing_latency_ms,
        request_id=result.request_id,
    )
