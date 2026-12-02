"""
Phase 7 — Evaluation package for routing strategies, cost/savings, and latency.
"""
from app.evaluation.dataset import (
    DATASET_METADATA,
    EVALUATION_SEED,
    EvaluationSample,
    get_evaluation_dataset,
    verify_no_training_overlap,
)
from app.evaluation.evaluator import ALL_STRATEGIES, EvaluationEngine
from app.evaluation.repository import EvaluationRepository

__all__ = [
    "ALL_STRATEGIES",
    "DATASET_METADATA",
    "EVALUATION_SEED",
    "EvaluationEngine",
    "EvaluationRepository",
    "EvaluationSample",
    "get_evaluation_dataset",
    "verify_no_training_overlap",
]
