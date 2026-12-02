"""
API router for Analytics, Savings Tracking, and Budget Monitoring (Phase 4).
"""
from __future__ import annotations

import logging
from typing import Literal

from fastapi import APIRouter, Query, status

from app.analytics.service import AnalyticsService
from app.api.schemas import (
    AnalyticsSummaryResponse,
    BudgetStatusResponse,
    ComplexityDistributionResponse,
    ModelsAnalyticsResponse,
    ProvidersAnalyticsResponse,
    SavingsAnalyticsResponse,
    UsageHistoryResponse,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/analytics", tags=["analytics"])


@router.get(
    "/summary",
    response_model=AnalyticsSummaryResponse,
    status_code=status.HTTP_200_OK,
    summary="Get aggregated usage & cost summary",
    description="Returns aggregate request counts, tokens, estimated total cost, and average latency.",
)
async def get_summary(
    time_range: str = Query(
        default="all",
        description="Time filter: 'today', '7d', '30d', or 'all'",
    ),
) -> AnalyticsSummaryResponse:
    """Retrieve summary metrics across all recorded requests."""
    service = AnalyticsService()
    return AnalyticsSummaryResponse(**service.get_summary(time_range=time_range))


@router.get(
    "/providers",
    response_model=ProvidersAnalyticsResponse,
    status_code=status.HTTP_200_OK,
    summary="Get per-provider analytics",
    description="Returns request volume, success rates, total tokens, costs, and latency grouped by provider.",
)
async def get_providers(
    time_range: str = Query(
        default="all",
        description="Time filter: 'today', '7d', '30d', or 'all'",
    ),
) -> ProvidersAnalyticsResponse:
    """Retrieve per-provider usage and cost breakdown."""
    service = AnalyticsService()
    return ProvidersAnalyticsResponse(**service.get_providers_analytics(time_range=time_range))


@router.get(
    "/models",
    response_model=ModelsAnalyticsResponse,
    status_code=status.HTTP_200_OK,
    summary="Get per-model cost & routing strategy analytics",
    description="Returns cost and request volume grouped by final model and routing strategy.",
)
async def get_models_analytics(
    time_range: str = Query(
        default="all",
        description="Time filter: 'today', '7d', '30d', or 'all'",
    ),
) -> ModelsAnalyticsResponse:
    """Retrieve per-model cost and routing strategy breakdown."""
    service = AnalyticsService()
    return ModelsAnalyticsResponse(**service.get_models_analytics(time_range=time_range))


@router.get(
    "/complexity",
    response_model=ComplexityDistributionResponse,
    status_code=status.HTTP_200_OK,
    summary="Get prompt complexity distribution",
    description="Returns counts and percentage distribution of SIMPLE, MEDIUM, and COMPLEX requests.",
)
async def get_complexity(
    time_range: str = Query(
        default="all",
        description="Time filter: 'today', '7d', '30d', or 'all'",
    ),
) -> ComplexityDistributionResponse:
    """Retrieve workload complexity distribution statistics."""
    service = AnalyticsService()
    return ComplexityDistributionResponse(
        **service.get_complexity_distribution(time_range=time_range)
    )


@router.get(
    "/savings",
    response_model=SavingsAnalyticsResponse,
    status_code=status.HTTP_200_OK,
    summary="Get cost savings analysis",
    description="Compares actual routed costs against a single-provider baseline model (e.g. gpt-4o).",
)
async def get_savings(
    baseline_model: str | None = Query(
        default=None,
        description="Optional baseline model to compare against (defaults to configured baseline, e.g. gpt-4o).",
    ),
    time_range: str = Query(
        default="all",
        description="Time filter: 'today', '7d', '30d', or 'all'",
    ),
) -> SavingsAnalyticsResponse:
    """Calculate potential savings realized by intelligent routing."""
    service = AnalyticsService()
    return SavingsAnalyticsResponse(
        **service.get_savings(baseline_model=baseline_model, time_range=time_range)
    )


@router.get(
    "/budget",
    response_model=BudgetStatusResponse,
    status_code=status.HTTP_200_OK,
    summary="Get spending budget health status",
    description="Evaluates daily and monthly spend against configured limits and flags warning thresholds.",
)
async def get_budget() -> BudgetStatusResponse:
    """Retrieve current daily and monthly budget status and threshold alerts."""
    service = AnalyticsService()
    return BudgetStatusResponse(**service.get_budget_status())


@router.get(
    "/history",
    response_model=UsageHistoryResponse,
    status_code=status.HTTP_200_OK,
    summary="Get historical usage records",
    description="Returns paginated, privacy-preserving request logs with optional provider, status, or date filtering.",
)
async def get_history(
    limit: int = Query(default=50, ge=1, le=200, description="Page size"),
    offset: int = Query(default=0, ge=0, description="Offset for pagination"),
    provider: str | None = Query(default=None, description="Filter by provider ('gemini' or 'openai')"),
    status_filter: Literal["success", "error"] | None = Query(
        default=None, alias="status", description="Filter by status ('success' or 'error')"
    ),
    time_range: str = Query(default="all", description="Time filter: 'today', '7d', '30d', or 'all'"),
) -> UsageHistoryResponse:
    """Retrieve paginated usage records."""
    service = AnalyticsService()
    return UsageHistoryResponse(
        **service.get_history(
            limit=limit,
            offset=offset,
            provider=provider,
            status=status_filter,
            time_range=time_range,
        )
    )
