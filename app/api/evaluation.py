"""
API router for Phase 7 Evaluation & Strategy Comparison (/evaluation/*).

Endpoints:
    GET  /evaluation/health      — Evaluation dataset, ML model, and DB readiness.
    POST /evaluation/run         — Execute comparative evaluation and store results.
    GET  /evaluation/summary     — Latest stored evaluation summary + recent run list.
    GET  /evaluation/comparison  — Strategy-by-strategy metric comparison.
    GET  /evaluation/results     — Detailed per-strategy & per-sample results.
"""
from __future__ import annotations

import logging
from typing import Annotated

from fastapi import APIRouter, Body, HTTPException, Query, Request, status

from app.api.evaluation_schemas import (
    EvaluationComparisonResponse,
    EvaluationDetailsResponse,
    EvaluationHealthResponse,
    EvaluationRunRequest,
    EvaluationRunResponse,
    EvaluationSummaryResponse,
)
from app.core.config import get_settings
from app.core.security import verify_admin_api_key
from app.evaluation.dataset import (
    DATASET_METADATA,
    get_evaluation_dataset,
    verify_no_training_overlap,
)
from app.evaluation.evaluator import ALL_STRATEGIES, EvaluationEngine
from app.evaluation.repository import EvaluationRepository
from app.routing.ml_router import get_ml_router

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/evaluation", tags=["evaluation"])


@router.get(
    "/health",
    response_model=EvaluationHealthResponse,
    summary="Evaluation subsystem health",
    description="Checks evaluation dataset integrity, zero training overlap, ML artifacts, and SQLite storage.",
)
async def evaluation_health() -> EvaluationHealthResponse:
    """Return health and readiness metadata for the evaluation subsystem."""
    settings = get_settings()
    samples = get_evaluation_dataset()
    overlap_ok, _ = verify_no_training_overlap(samples)

    ml_router = get_ml_router()
    await ml_router.ensure_loaded()
    info = ml_router.get_models_info()
    loaded_models = [m["name"] for m in info["models"] if m["is_loaded"]]

    repo = EvaluationRepository(settings.database_path)
    runs = repo.list_runs(limit=100)
    latest_id = runs[0]["run_id"] if runs else None

    status_str = (
        "healthy"
        if overlap_ok and info["pipeline_loaded"] and len(loaded_models) > 0
        else "degraded"
    )
    return EvaluationHealthResponse(
        status=status_str,
        dataset_name=str(DATASET_METADATA["name"]),
        dataset_samples=len(samples),
        overlap_with_training_zero=overlap_ok,
        ml_pipeline_loaded=bool(info["pipeline_loaded"]),
        loaded_ml_models=loaded_models,
        stored_runs_count=len(runs),
        latest_run_id=latest_id,
        gemini_configured=settings.is_gemini_configured,
        openai_configured=settings.is_openai_configured,
    )


@router.post(
    "/run",
    response_model=EvaluationRunResponse,
    status_code=status.HTTP_200_OK,
    summary="Run strategy comparison evaluation",
    description=(
        "Evaluates always_cheap, always_strong, heuristic, gradient_boosting, "
        "random_forest, and logistic_regression on the independent Phase 7 dataset. "
        "Requires X-Admin-Key or Bearer token when PIPELINE_ADMIN_API_KEY is configured."
    ),
)
async def run_evaluation(
    body: Annotated[
        EvaluationRunRequest,
        Body(
            openapi_examples={
                "offline_six_strategy": {
                    "summary": "Offline Six-Strategy Evaluation",
                    "value": {
                        "mode": "offline",
                        "persist": True,
                        "export_json": True,
                    },
                }
            }
        ),
    ],
    request: Request,
) -> EvaluationRunResponse:
    """Trigger an offline or live comparative routing evaluation."""
    verify_admin_api_key(request, get_settings())
    if body.strategies:
        invalid = [s for s in body.strategies if s not in ALL_STRATEGIES]
        if invalid:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={
                    "error": "invalid_strategy",
                    "message": f"Unsupported strategy names: {invalid}. Valid options: {list(ALL_STRATEGIES)}.",
                },
            )

    settings = get_settings()
    engine = EvaluationEngine(settings=settings, ml_router=get_ml_router())
    try:
        payload = await engine.run_evaluation(
            mode=body.mode,
            strategies=body.strategies,
            persist=body.persist,
            export_json=body.export_json,
            shuffle=body.shuffle,
            max_live_samples=body.max_live_samples,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": "evaluation_error", "message": str(exc)},
        ) from exc

    return EvaluationRunResponse(
        run_id=payload["run_id"],
        created_at=payload["created_at"],
        execution_mode=payload["execution_mode"],
        baseline_strategy=payload["baseline_strategy"],
        dataset_metadata=payload["dataset_metadata"],
        summary=payload["summary"],
        comparison=payload["comparison"],
        json_report_path=payload["json_report_path"],
    )


@router.get(
    "/summary",
    response_model=EvaluationSummaryResponse,
    summary="Latest evaluation summary",
    description="Returns summary metadata for the latest (or specified) stored evaluation run.",
)
async def get_evaluation_summary(
    run_id: str | None = Query(default=None, description="Optional run_id; defaults to latest run."),
) -> EvaluationSummaryResponse:
    """Return latest stored evaluation summary."""
    settings = get_settings()
    repo = EvaluationRepository(settings.database_path)
    run = repo.get_run(run_id=run_id)
    if run is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={
                "error": "evaluation_not_found",
                "message": "No evaluation run found. Execute POST /evaluation/run first.",
            },
        )
    return EvaluationSummaryResponse(
        run_id=run["run_id"],
        created_at=run["created_at"],
        execution_mode=run["execution_mode"],
        dataset_name=run["dataset_name"],
        sample_count=run["sample_count"],
        baseline_strategy=run["baseline_strategy"],
        summary=run["summary"],
        json_report_path=run["json_report_path"],
        recent_runs=repo.list_runs(limit=10),
    )


@router.get(
    "/comparison",
    response_model=EvaluationComparisonResponse,
    summary="Strategy comparison matrix",
    description="Returns side-by-side accuracy, latency, fallback, cost, and savings metrics per strategy.",
)
async def get_evaluation_comparison(
    run_id: str | None = Query(default=None, description="Optional run_id; defaults to latest run."),
) -> EvaluationComparisonResponse:
    """Return strategy comparison metrics for the latest or specified evaluation run."""
    settings = get_settings()
    repo = EvaluationRepository(settings.database_path)
    run = repo.get_run(run_id=run_id)
    if run is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={
                "error": "evaluation_not_found",
                "message": "No evaluation run found. Execute POST /evaluation/run first.",
            },
        )
    return EvaluationComparisonResponse(
        run_id=run["run_id"],
        created_at=run["created_at"],
        execution_mode=run["execution_mode"],
        baseline_strategy=run["baseline_strategy"],
        sample_count=run["sample_count"],
        comparison=run["comparison"],
        strategies=run["strategies"],
    )


@router.get(
    "/results",
    response_model=EvaluationDetailsResponse,
    summary="Detailed evaluation results",
    description="Returns full per-strategy summaries and per-sample decisions for a stored evaluation run.",
)
async def get_evaluation_results(
    run_id: str | None = Query(default=None, description="Optional run_id; defaults to latest run."),
    strategy: str | None = Query(default=None, description="Optional strategy filter."),
) -> EvaluationDetailsResponse:
    """Return detailed evaluation results from SQLite."""
    settings = get_settings()
    repo = EvaluationRepository(settings.database_path)
    run = repo.get_run(run_id=run_id)
    if run is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={
                "error": "evaluation_not_found",
                "message": "No evaluation run found. Execute POST /evaluation/run first.",
            },
        )

    strategies = run["strategies"]
    details = run["details"]
    if strategy is not None:
        if strategy not in details:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={
                    "error": "strategy_not_found",
                    "message": f"Strategy '{strategy}' not present in run '{run['run_id']}'.",
                },
            )
        strategies = {strategy: strategies[strategy]}
        details = {strategy: details[strategy]}

    return EvaluationDetailsResponse(
        run_id=run["run_id"],
        created_at=run["created_at"],
        execution_mode=run["execution_mode"],
        sample_count=run["sample_count"],
        strategy_filter=strategy,
        strategies=strategies,
        details=details,
    )
