"""
Pydantic schemas for Phase 7 Evaluation & Strategy Comparison endpoints.
"""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class EvaluationHealthResponse(BaseModel):
    """Response body for GET /evaluation/health."""

    status: str = Field(..., description="Overall readiness: healthy | degraded.")
    dataset_name: str
    dataset_samples: int
    overlap_with_training_zero: bool
    ml_pipeline_loaded: bool
    loaded_ml_models: list[str]
    stored_runs_count: int
    latest_run_id: str | None = None
    gemini_configured: bool
    openai_configured: bool


class EvaluationRunRequest(BaseModel):
    """Request body for POST /evaluation/run."""

    mode: Literal["offline", "live"] = Field(
        default="offline",
        description=(
            "Execution mode: 'offline' uses local routing + deterministic rate-card "
            "cost estimation with zero external API calls; 'live' invokes configured "
            "providers and records actual token costs when available."
        ),
    )
    strategies: list[str] | None = Field(
        default=None,
        description=(
            "Optional list of strategies to evaluate. Defaults to all 6 strategies: "
            "always_cheap, always_strong, heuristic, gradient_boosting, "
            "random_forest, logistic_regression."
        ),
    )
    persist: bool = Field(
        default=True,
        description="Whether to persist evaluation results into SQLite.",
    )
    export_json: bool = Field(
        default=True,
        description="Whether to write machine-readable JSON results to disk.",
    )
    shuffle: bool = Field(
        default=False,
        description="Whether to reproducibly shuffle evaluation order using fixed seed.",
    )
    max_live_samples: int | None = Field(
        default=None,
        gt=0,
        le=36,
        description="Optional cap on samples evaluated when mode='live'.",
    )


class EvaluationRunResponse(BaseModel):
    """Response body for POST /evaluation/run."""

    run_id: str
    created_at: str
    execution_mode: str
    baseline_strategy: str
    dataset_metadata: dict[str, Any]
    summary: dict[str, Any]
    comparison: list[dict[str, Any]]
    json_report_path: str | None = None


class EvaluationSummaryResponse(BaseModel):
    """Response body for GET /evaluation/summary."""

    run_id: str
    created_at: str
    execution_mode: str
    dataset_name: str
    sample_count: int
    baseline_strategy: str
    summary: dict[str, Any]
    json_report_path: str | None = None
    recent_runs: list[dict[str, Any]] = Field(default_factory=list)


class EvaluationComparisonResponse(BaseModel):
    """Response body for GET /evaluation/comparison."""

    run_id: str
    created_at: str
    execution_mode: str
    baseline_strategy: str
    sample_count: int
    comparison: list[dict[str, Any]]
    strategies: dict[str, Any]


class EvaluationDetailsResponse(BaseModel):
    """Response body for GET /evaluation/results."""

    run_id: str
    created_at: str
    execution_mode: str
    sample_count: int
    strategy_filter: str | None = None
    strategies: dict[str, Any]
    details: dict[str, list[dict[str, Any]]]
