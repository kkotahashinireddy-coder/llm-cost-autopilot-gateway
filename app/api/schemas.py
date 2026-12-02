"""
Pydantic response schemas for the root, health, and provider endpoints.
"""
from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class RootResponse(BaseModel):
    """Response body for GET /."""

    name: str = Field(..., description="Application name.")
    version: str = Field(..., description="Application version.")
    description: str = Field(..., description="Short description of the service.")
    docs_url: str = Field(..., description="URL of the interactive API documentation.")
    health_url: str = Field(..., description="URL of the health-check endpoint.")


class HealthStatus(BaseModel):
    """Response body for GET /health."""

    status: Literal["ok", "degraded", "unhealthy"] = Field(
        ...,
        description="Current operational status of the service.",
    )
    environment: str = Field(..., description="Deployment environment.")
    version: str = Field(..., description="Application version.")
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(tz=UTC),
        description="UTC timestamp of the health-check response.",
    )


# --------------------------------------------------------------------------- #
# Gemini provider schemas                                                      #
# --------------------------------------------------------------------------- #
class GenerateRequest(BaseModel):
    """Request body for POST /providers/gemini/generate."""

    prompt: str = Field(
        ...,
        min_length=1,
        max_length=32_000,
        description="The text prompt to send to Gemini.",
        examples=["Explain quantum entanglement in one sentence."],
    )
    model: str | None = Field(
        default=None,
        description=(
            "Gemini model identifier. Defaults to the value of "
            "``GEMINI_MODEL`` in settings (gemini-3.5-flash)."
        ),
        examples=["gemini-3.5-flash", "gemini-3.8-flash"],
    )
    max_output_tokens: int | None = Field(
        default=None,
        gt=0,
        le=65_536,
        description="Cap on output tokens. Defaults to ``GEMINI_MAX_OUTPUT_TOKENS``.",
    )


class TokenUsage(BaseModel):
    """Token consumption breakdown from Gemini."""

    prompt_tokens: int | None = Field(default=None)
    candidate_tokens: int | None = Field(default=None)
    total_tokens: int | None = Field(default=None)
    reasoning_tokens: int | None = Field(default=None)


class GenerateResponse(BaseModel):
    """Successful response body for POST /providers/gemini/generate."""

    text: str = Field(..., description="Generated text from Gemini.")
    model: str = Field(..., description="Model that produced the response.")
    usage: TokenUsage = Field(..., description="Token usage for this request.")
    latency_ms: float = Field(..., description="End-to-end latency in milliseconds.")


# --------------------------------------------------------------------------- #
# Routing & Analyzer schemas (Phase 3)                                        #
# --------------------------------------------------------------------------- #
class AnalyzePromptRequest(BaseModel):
    """Request body for POST /routing/analyze."""

    prompt: str = Field(
        ...,
        description="The prompt to evaluate for complexity.",
        examples=["What is 2 + 2? Explain in one simple sentence."],
    )


class AnalyzePromptResponse(BaseModel):
    """Response body for POST /routing/analyze."""

    level: str = Field(..., description="Complexity classification: SIMPLE, MEDIUM, or COMPLEX.")
    score: float = Field(..., description="Normalized complexity score between 0.0 and 1.0.")
    reasons: list[str] = Field(default_factory=list, description="Reasoning signals detected.")
    word_count: int = Field(..., description="Total word count.")
    char_count: int = Field(..., description="Total character count.")
    signals: dict[str, Any] = Field(default_factory=dict, description="Detailed signal breakdown.")


class RoutingGenerateRequest(BaseModel):
    """Request body for POST /routing/generate."""

    prompt: str = Field(
        ...,
        min_length=1,
        max_length=64_000,
        description="The prompt to analyze and automatically route to the optimal provider.",
        examples=["Explain what an API is in simple words."],
    )
    max_output_tokens: int | None = Field(
        default=None,
        gt=0,
        le=65_536,
        description="Optional maximum token limit for the response.",
    )
    model_override: str | None = Field(
        default=None,
        description="Optional model override to bypass automatic model selection.",
    )
    enable_fallback: bool = Field(
        default=True,
        description="Whether to attempt automatic fallback if the chosen provider fails.",
    )


class ComplexitySummary(BaseModel):
    """Complexity summary embedded in routing response."""

    level: str = Field(..., description="Complexity tier: SIMPLE, MEDIUM, or COMPLEX.")
    score: float = Field(..., description="Complexity score between 0.0 and 1.0.")


class RoutingInfo(BaseModel):
    """Routing explanation and fallback audit metadata."""

    reason: str = Field(..., description="Explanation for why this provider was chosen.")
    fallback_used: bool = Field(..., description="Whether a fallback provider was needed.")
    original_provider: str = Field(..., description="The primary provider initially selected.")
    fallback_reason: str | None = Field(
        default=None,
        description="Reason for fallback if an automatic switch occurred.",
    )
    routing_strategy: str = Field(
        default="heuristic",
        description="Routing strategy used ('ml', 'heuristic', or 'model_override').",
    )
    selected_classifier: str | None = Field(
        default=None,
        description="ML classifier name used for classification, if applicable.",
    )
    heuristic_fallback_used: bool = Field(
        default=False,
        description="Whether ML routing fell back to rule-based PromptAnalyzer.",
    )
    is_demo_mock: bool = Field(
        default=False,
        description="True when executed in safe demonstration mode using simulated mock output.",
    )


class CostSummary(BaseModel):
    """Deterministic cost breakdown: pre-call estimate vs. post-call actual calculated cost."""

    estimated_input_cost: float = Field(..., description="Pre-call estimated cost for prompt input tokens.")
    estimated_output_cost: float = Field(..., description="Pre-call estimated cost for completion output tokens.")
    estimated_total_cost: float = Field(..., description="Pre-call estimated total cost.")
    actual_input_cost: float | None = Field(
        default=None,
        description="Post-call calculated input cost using final provider/model and returned prompt tokens.",
    )
    actual_output_cost: float | None = Field(
        default=None,
        description="Post-call calculated output cost using final provider/model and returned completion tokens.",
    )
    actual_total_cost: float | None = Field(
        default=None,
        description="Post-call calculated total cost using final provider/model and returned token usage.",
    )
    cost_basis: Literal["actual_tokens", "estimated_tokens"] = Field(
        default="estimated_tokens",
        description="Whether actual cost was computed from returned provider tokens or fell back to estimates.",
    )
    pricing_provider: str | None = Field(
        default=None,
        description="Provider whose rate card was used for final cost calculation.",
    )
    pricing_model: str | None = Field(
        default=None,
        description="Model whose rate card was used for final cost calculation.",
    )
    currency: str = Field(default="USD", description="Currency code (USD).")
    is_estimate: bool = Field(default=True, description="Flag indicating pre-call fields and rate cards are estimates.")


class RoutingGenerateResponse(BaseModel):
    """Complete response returned by POST /routing/generate."""

    text: str = Field(..., description="Generated text response from the LLM.")
    provider: str = Field(..., description="The provider that produced the final response.")
    model: str = Field(..., description="The model that produced the final response.")
    complexity: ComplexitySummary = Field(..., description="Prompt complexity breakdown.")
    routing: RoutingInfo = Field(..., description="Routing and fallback transparency details.")
    cost: CostSummary = Field(..., description="Estimated cost breakdown.")
    usage: TokenUsage = Field(..., description="Token usage reported by the provider.")
    latency_ms: float = Field(..., description="Total end-to-end execution latency in ms.")
    request_id: str = Field(default="", description="Unique tracking identifier for the request.")


# --------------------------------------------------------------------------- #
# Analytics & Cost History Schemas (Phase 4)                                  #
# --------------------------------------------------------------------------- #
class AnalyticsSummaryResponse(BaseModel):
    """Response body for GET /analytics/summary."""

    time_range: str = Field(..., description="Time window analyzed.")
    total_requests: int = Field(..., description="Total number of requests received.")
    successful_requests: int = Field(..., description="Number of successful requests.")
    failed_requests: int = Field(..., description="Number of failed requests.")
    total_tokens: int = Field(..., description="Total tokens consumed.")
    estimated_total_cost: float = Field(..., description="Total estimated cost in USD.")
    avg_latency_ms: float = Field(..., description="Average latency in milliseconds.")
    avg_cost_per_request: float = Field(..., description="Average cost per request in USD.")
    fallback_count: int = Field(..., description="Total times automatic fallback was invoked.")


class ProviderMetric(BaseModel):
    """Per-provider aggregated usage metric."""

    provider: str
    request_count: int
    success_count: int
    success_rate_percent: float
    total_tokens: int
    total_cost: float
    avg_latency_ms: float


class ProvidersAnalyticsResponse(BaseModel):
    """Response body for GET /analytics/providers."""

    time_range: str
    providers: list[ProviderMetric]


class ModelMetric(BaseModel):
    """Per-model aggregated usage & cost metric."""

    provider: str
    model: str
    request_count: int
    success_count: int
    total_tokens: int
    total_cost: float
    avg_latency_ms: float


class RoutingStrategyMetric(BaseModel):
    """Aggregated usage count per routing strategy."""

    routing_strategy: str
    request_count: int
    heuristic_fallback_count: int


class ModelsAnalyticsResponse(BaseModel):
    """Response body for GET /analytics/models."""

    time_range: str
    models: list[ModelMetric]
    routing_strategies: list[RoutingStrategyMetric]


class ComplexityDistributionResponse(BaseModel):
    """Response body for GET /analytics/complexity."""

    time_range: str
    counts: dict[str, int]
    percentages: dict[str, float]
    total_classified: int


class SavingsAnalyticsResponse(BaseModel):
    """Response body for GET /analytics/savings."""

    time_range: str
    baseline_provider: str
    baseline_model: str
    requests_analyzed: int
    actual_routed_cost: float
    baseline_cost: float
    savings_amount: float
    savings_percentage: float
    routed_to_lower_cost_count: int
    routed_to_capable_tier_count: int
    is_estimate: bool
    disclaimer: str


class UsageHistoryItem(BaseModel):
    """A single historical usage record."""

    model_config = ConfigDict(from_attributes=True)

    request_id: str
    timestamp: str
    prompt_tokens: int
    candidate_tokens: int
    total_tokens: int
    reasoning_tokens: int = 0
    estimated_input_cost: float
    estimated_output_cost: float
    estimated_total_cost: float
    actual_input_cost: float | None = None
    actual_output_cost: float | None = None
    actual_total_cost: float | None = None
    cost_basis: str = "estimated_tokens"
    pricing_provider: str | None = None
    pricing_model: str | None = None
    latency_ms: float
    complexity_level: str
    complexity_score: float
    selected_provider: str
    selected_model: str
    final_provider: str
    final_model: str
    fallback_used: bool
    status: str
    fallback_reason: str | None = None
    error_category: str | None = None
    currency: str = "USD"
    routing_strategy: str = "heuristic"
    selected_classifier: str | None = None
    heuristic_fallback_used: bool = False


class UsageHistoryResponse(BaseModel):
    """Response body for GET /analytics/history."""

    total: int
    limit: int
    offset: int
    records: list[UsageHistoryItem]


class BudgetPeriodStatus(BaseModel):
    """Status for a single budget period (daily or monthly)."""

    budget_usd: float
    spent_usd: float
    remaining_usd: float
    percentage_used: float


class BudgetStatusResponse(BaseModel):
    """Response body for GET /analytics/budget."""

    status: str = Field(..., description="NORMAL | WARNING | CRITICAL | EXCEEDED")
    explanation: str = Field(..., description="Human-readable explanation of budget health.")
    daily: BudgetPeriodStatus
    monthly: BudgetPeriodStatus
    thresholds: dict[str, float]
