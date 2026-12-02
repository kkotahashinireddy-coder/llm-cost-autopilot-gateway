"""
Pydantic schemas for Machine Learning Intelligent Routing — Phase 6.
"""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from app.api.schemas import (
    ComplexitySummary,
    CostSummary,
    RoutingInfo,
    TokenUsage,
)


class MLPredictRequest(BaseModel):
    """Request body for POST /routing/ml/predict."""

    prompt: str = Field(
        ...,
        min_length=1,
        max_length=64_000,
        description="Prompt text to evaluate with the ML classifier.",
        examples=["Design a distributed, fault-tolerant message queue in Python."],
    )
    classifier_model: str | None = Field(
        default=None,
        description=(
            "Optional classifier override ('gradient_boosting', 'random_forest', "
            "or 'logistic_regression'). Defaults to active classifier."
        ),
    )


class MLPredictResponse(BaseModel):
    """Response body for POST /routing/ml/predict."""

    predicted_tier: str = Field(..., description="Predicted complexity tier: SIMPLE, MEDIUM, or COMPLEX.")
    confidence: float = Field(..., description="Classifier confidence score between 0.0 and 1.0.")
    probabilities: dict[str, float] = Field(
        default_factory=dict,
        description="Class probability distribution across SIMPLE, MEDIUM, COMPLEX.",
    )
    selected_provider: str = Field(..., description="LLM provider mapped from predicted tier.")
    selected_model: str = Field(..., description="LLM model mapped from predicted tier.")
    classifier_name: str = Field(..., description="Identifier of the classifier used.")
    algorithm: str = Field(..., description="Underlying machine learning algorithm.")
    inference_latency_ms: float = Field(..., description="Inference latency in milliseconds.")
    feature_count: int = Field(..., description="Dimensionality of extracted feature vector.")
    fallback_used: bool = Field(default=False, description="Whether rule-based fallback was invoked.")
    fallback_reason: str | None = Field(default=None, description="Reason for fallback if invoked.")


class MLModelDetail(BaseModel):
    """Metadata describing a single trained classifier artifact."""

    name: str = Field(..., description="Internal classifier identifier.")
    algorithm: str = Field(..., description="Underlying scikit-learn algorithm class.")
    is_active: bool = Field(..., description="Whether this is the currently active default model.")
    is_loaded: bool = Field(..., description="Whether the model artifact is loaded in memory.")
    artifact_exists: bool = Field(..., description="Whether the joblib artifact exists on disk.")
    artifact_path: str = Field(..., description="Path to the saved artifact file.")
    cv_accuracy: float | None = Field(default=None, description="Stratified cross-validation accuracy.")
    macro_f1: float | None = Field(default=None, description="Stratified cross-validation macro F1 score.")
    avg_inference_latency_ms: float | None = Field(default=None, description="Average single-prediction latency.")
    artifact_size_bytes: int | None = Field(default=None, description="File size of the joblib artifact.")


class MLModelsListResponse(BaseModel):
    """Response body for GET /routing/ml/models."""

    ml_routing_enabled: bool = Field(default=True, description="Whether ML routing is enabled in settings.")
    configured_classifier: str | None = Field(
        default=None, description="Explicit classifier configured in settings, if any."
    )
    config_error: str | None = Field(default=None, description="Configuration warning/error, if any.")
    active_model: str = Field(..., description="Currently active default classifier.")
    pipeline_loaded: bool = Field(..., description="Whether the feature pipeline is loaded.")
    models: list[MLModelDetail] = Field(..., description="Catalog of available classifiers.")
    classes: list[str] = Field(..., description="Target classification classes.")
    routing_mapping: dict[str, dict[str, str]] = Field(
        ...,
        description="Mapping from predicted tier to provider and model.",
    )


class SetActiveModelRequest(BaseModel):
    """Request body for POST /routing/ml/models/active."""

    model_name: str = Field(
        ...,
        description="Name of the model to activate ('gradient_boosting', 'random_forest', 'logistic_regression').",
        examples=["gradient_boosting"],
    )


class SetActiveModelResponse(BaseModel):
    """Response body for POST /routing/ml/models/active."""

    status: str = Field(default="ok", description="Status of the activation request.")
    active_model: str = Field(..., description="The now active classifier.")
    message: str = Field(..., description="Confirmation message.")


class MLBenchmarkResponse(BaseModel):
    """Response body for GET /routing/ml/benchmark."""

    sample_count: int = Field(..., description="Number of benchmark samples evaluated.")
    benchmarks: dict[str, Any] = Field(..., description="Per-model benchmark results.")


class MLRoutingGenerateRequest(BaseModel):
    """Request body for POST /routing/ml/generate."""

    prompt: str = Field(
        ...,
        min_length=1,
        max_length=64_000,
        description="Prompt to classify with ML and route to the optimal LLM provider.",
    )
    max_output_tokens: int | None = Field(default=None, gt=0, le=65_536)
    classifier_model: str | None = Field(
        default=None,
        description="Optional classifier override to use for this specific request.",
    )
    enable_fallback: bool = Field(
        default=True,
        description="Whether to fall back to alternative provider if primary fails.",
    )


class MLRoutingGenerateResponse(BaseModel):
    """Response body for POST /routing/ml/generate."""

    text: str = Field(..., description="Generated text response from the LLM.")
    provider: str = Field(..., description="Provider that produced the final response.")
    model: str = Field(..., description="Model that produced the final response.")
    complexity: ComplexitySummary = Field(..., description="Complexity tier and score.")
    routing: RoutingInfo = Field(..., description="Routing reasoning and fallback details.")
    cost: CostSummary = Field(..., description="Cost calculation breakdown.")
    usage: TokenUsage = Field(..., description="Token usage details.")
    latency_ms: float = Field(..., description="Total end-to-end execution latency in ms.")
    request_id: str = Field(default="", description="Unique tracking identifier.")
    ml_prediction: MLPredictResponse = Field(..., description="ML classifier decision metadata.")
