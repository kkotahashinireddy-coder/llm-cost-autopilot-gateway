"""
Machine learning routing engine — Phase 6 / Phase 7 (Intelligent Routing).

Loads trained scikit-learn classifiers (Logistic Regression, Random Forest,
Gradient Boosting) and the feature preprocessing pipeline to classify incoming
prompts and route them to the most suitable LLM provider/model tier.

Configuration precedence (highest to lowest):
1. Per-request ``model_name`` override passed to ``predict()``.
2. Runtime switch via ``set_active_model()`` (``POST /routing/ml/models/active``).
3. Explicit ``Settings.ml_default_classifier`` when configured (not None/blank).
4. ``default_classifier`` from ``models/metadata.json`` (fallback when config absent).
5. Built-in fallback ``"gradient_boosting"``.

When ``Settings.ml_routing_enabled`` is ``False``, or when artifacts/configured
classifiers are unavailable or invalid, ``MLRouter`` safely falls back to the
deterministic rule-based :class:`~app.routing.analyzer.PromptAnalyzer`.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from app.core.config import Settings, get_settings
from app.routing.analyzer import PromptAnalyzer

logger = logging.getLogger(__name__)

# Default provider & model mappings for predicted tiers
ROUTING_MAP: dict[str, dict[str, str]] = {
    "SIMPLE": {"provider": "gemini", "model": "gemini-3.5-flash"},
    "MEDIUM": {"provider": "openai", "model": "gpt-4o-mini"},
    "COMPLEX": {"provider": "openai", "model": "gpt-4o"},
}

KNOWN_CLASSIFIER_NAMES: tuple[str, ...] = (
    "gradient_boosting",
    "random_forest",
    "logistic_regression",
)


@dataclass
class MLPredictionResult:
    """Standardized prediction and routing recommendation from an ML classifier."""

    predicted_tier: str
    confidence: float
    probabilities: dict[str, float]
    selected_provider: str
    selected_model: str
    model_name: str
    algorithm: str
    inference_latency_ms: float
    feature_count: int
    fallback_used: bool = False
    fallback_reason: str | None = None
    routing_strategy: str = "ml"


class MLRouterError(Exception):
    """Base error for ML model loading and inference."""


def _normalize_configured_classifier(value: Any) -> str | None:
    """Return stripped classifier name when explicitly configured, else None."""
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    return cleaned if cleaned else None


class MLRouter:
    """Manages trained classifier artifacts and executes prompt classification."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._model_dir = Path(str(self._settings.ml_model_dir))
        self._configured_classifier: str | None = _normalize_configured_classifier(
            getattr(self._settings, "ml_default_classifier", None)
        )
        self._active_model_name: str = self._configured_classifier or "gradient_boosting"
        self._runtime_override_active: bool = False
        self._config_error: str | None = None
        self._feature_pipeline: Any | None = None
        self._models: dict[str, Any] = {}
        self._metadata: dict[str, Any] = {}
        self._classes: list[str] = ["SIMPLE", "MEDIUM", "COMPLEX"]
        self._lock = asyncio.Lock()
        self._loaded = False

    @property
    def is_enabled(self) -> bool:
        """Return True if ML routing is enabled in settings."""
        return bool(getattr(self._settings, "ml_routing_enabled", True))

    @property
    def active_model_name(self) -> str:
        """Return currently selected default classifier name."""
        return self._active_model_name

    @property
    def configured_classifier(self) -> str | None:
        """Return explicitly configured classifier from settings, if any."""
        return self._configured_classifier

    @property
    def config_error(self) -> str | None:
        """Return validation error for configured classifier, if invalid."""
        return self._config_error

    def load_sync(self) -> None:
        """Synchronously load feature pipeline and trained classifiers into memory."""
        self._models = {}
        self._metadata = {}
        self._feature_pipeline = None
        self._config_error = None

        metadata_path = self._model_dir / "metadata.json"
        if metadata_path.is_file():
            try:
                with open(metadata_path, encoding="utf-8") as f:
                    self._metadata = json.load(f)
                    if isinstance(self._metadata.get("classes"), list):
                        self._classes = self._metadata["classes"]
            except Exception as exc:
                logger.warning("Failed to load metadata.json: %s", exc)

        pipeline_path = self._model_dir / "feature_pipeline.joblib"
        if pipeline_path.is_file():
            try:
                self._feature_pipeline = joblib.load(pipeline_path)
                logger.info("Loaded ML feature pipeline from %s", pipeline_path)
            except Exception as exc:
                logger.error("Failed to load feature pipeline %s: %s", pipeline_path, exc)
                self._feature_pipeline = None

        for name in KNOWN_CLASSIFIER_NAMES:
            clf_path = self._model_dir / f"{name}.joblib"
            if clf_path.is_file():
                try:
                    self._models[name] = joblib.load(clf_path)
                    logger.info("Loaded ML classifier '%s' from %s", name, clf_path)
                except Exception as exc:
                    logger.error("Failed to load classifier %s: %s", clf_path, exc)

        # Resolve active model according to explicit config precedence
        if not self._runtime_override_active:
            if self._configured_classifier is not None:
                self._active_model_name = self._configured_classifier
                if self._configured_classifier not in self._models:
                    self._config_error = (
                        f"Configured ML classifier '{self._configured_classifier}' is not available. "
                        f"Loaded models: {list(self._models.keys())}."
                    )
                    logger.warning("ML Router configuration warning: %s", self._config_error)
            else:
                meta_default = _normalize_configured_classifier(
                    self._metadata.get("default_classifier")
                )
                self._active_model_name = meta_default or "gradient_boosting"

        self._loaded = True

    async def ensure_loaded(self) -> None:
        """Ensure models are loaded in memory asynchronously."""
        if not self._loaded:
            async with self._lock:
                if not self._loaded:
                    await asyncio.to_thread(self.load_sync)

    def _predict_sync(
        self,
        prompt: str,
        model_name: str | None = None,
        *,
        ignore_disabled: bool = False,
    ) -> MLPredictionResult:
        """Synchronous CPU inference function."""
        start_time = time.perf_counter()

        # Respect Settings.ml_routing_enabled first (unless bypassed for offline evaluation)
        if not ignore_disabled and not self.is_enabled:
            return self._fallback_prediction(
                prompt,
                reason="ML routing disabled by configuration (ML_ROUTING_ENABLED=false).",
                start_time=start_time,
                model_name="heuristic_disabled",
                routing_strategy="heuristic",
            )

        requested_override = _normalize_configured_classifier(model_name)
        selected_model_name = requested_override or self._active_model_name

        # Validate pipeline and classifier availability
        if self._feature_pipeline is None or selected_model_name not in self._models:
            if self._config_error and requested_override is None:
                reason = self._config_error
            else:
                reason = (
                    f"ML model '{selected_model_name}' or feature pipeline not available. "
                    f"Available models: {list(self._models.keys())}."
                )
            logger.warning("ML Router: %s Falling back to rule-based analyzer.", reason)
            return self._fallback_prediction(prompt, reason, start_time)

        try:
            clf = self._models[selected_model_name]
            X = self._feature_pipeline.transform([prompt])
            feature_count = int(X.shape[1]) if hasattr(X, "shape") else 0

            pred_idx = int(clf.predict(X)[0])
            predicted_tier = (
                self._classes[pred_idx] if 0 <= pred_idx < len(self._classes) else "MEDIUM"
            )

            probs: dict[str, float] = {}
            confidence = 1.0
            if hasattr(clf, "predict_proba"):
                raw_probs = clf.predict_proba(X)[0]
                clf_classes = getattr(clf, "classes_", list(range(len(raw_probs))))
                for idx_pos, class_id in enumerate(clf_classes):
                    class_idx = int(class_id)
                    if 0 <= class_idx < len(self._classes):
                        probs[self._classes[class_idx]] = round(float(raw_probs[idx_pos]), 4)
                confidence = float(np.max(raw_probs))

            routing_spec = ROUTING_MAP.get(predicted_tier, ROUTING_MAP["MEDIUM"])
            elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 3)

            return MLPredictionResult(
                predicted_tier=predicted_tier,
                confidence=round(confidence, 4),
                probabilities=probs,
                selected_provider=routing_spec["provider"],
                selected_model=routing_spec["model"],
                model_name=selected_model_name,
                algorithm=type(clf).__name__,
                inference_latency_ms=elapsed_ms,
                feature_count=feature_count,
                fallback_used=False,
                fallback_reason=None,
                routing_strategy="ml",
            )
        except Exception as exc:
            reason = f"Exception during ML inference: {exc}"
            logger.exception("ML Router: %s. Falling back to heuristic analyzer.", reason)
            return self._fallback_prediction(prompt, reason, start_time)

    def _fallback_prediction(
        self,
        prompt: str,
        reason: str,
        start_time: float,
        *,
        model_name: str = "heuristic_fallback",
        routing_strategy: str = "heuristic",
    ) -> MLPredictionResult:
        """Safe heuristic fallback when ML routing is disabled, missing, or errors out."""
        heuristic = PromptAnalyzer.analyze(prompt)
        tier = heuristic.level.value
        routing_spec = ROUTING_MAP.get(tier, ROUTING_MAP["MEDIUM"])
        elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 3)

        return MLPredictionResult(
            predicted_tier=tier,
            confidence=round(float(heuristic.score), 4),
            probabilities={tier: round(float(heuristic.score), 4)},
            selected_provider=routing_spec["provider"],
            selected_model=routing_spec["model"],
            model_name=model_name,
            algorithm="PromptAnalyzerRuleBased",
            inference_latency_ms=elapsed_ms,
            feature_count=0,
            fallback_used=True,
            fallback_reason=reason,
            routing_strategy=routing_strategy,
        )

    async def predict(
        self, prompt: str, model_name: str | None = None
    ) -> MLPredictionResult:
        """Asynchronously predict routing tier and destination provider/model."""
        await self.ensure_loaded()
        return await asyncio.to_thread(self._predict_sync, prompt, model_name)

    async def predict_for_evaluation(
        self, prompt: str, model_name: str
    ) -> MLPredictionResult:
        """Predict using the requested classifier regardless of ``ml_routing_enabled``."""
        await self.ensure_loaded()
        return await asyncio.to_thread(
            self._predict_sync, prompt, model_name, ignore_disabled=True
        )

    def get_models_info(self) -> dict[str, Any]:
        """Return information about all discovered, loaded, and available classifiers."""
        available_models: list[dict[str, Any]] = []
        for name in KNOWN_CLASSIFIER_NAMES:
            is_loaded = name in self._models
            meta = self._metadata.get("classifiers", {}).get(name, {})
            artifact_path = self._model_dir / f"{name}.joblib"
            available_models.append({
                "name": name,
                "algorithm": meta.get("algorithm", name.replace("_", " ").title()),
                "is_active": name == self._active_model_name,
                "is_loaded": is_loaded,
                "artifact_exists": artifact_path.is_file(),
                "artifact_path": str(artifact_path),
                "cv_accuracy": meta.get("cv_accuracy"),
                "macro_f1": meta.get("macro_f1"),
                "avg_inference_latency_ms": meta.get("avg_inference_latency_ms"),
                "artifact_size_bytes": meta.get("artifact_size_bytes"),
            })

        return {
            "ml_routing_enabled": self.is_enabled,
            "configured_classifier": self._configured_classifier,
            "config_error": self._config_error,
            "active_model": self._active_model_name,
            "pipeline_loaded": self._feature_pipeline is not None,
            "models": available_models,
            "classes": self._classes,
            "routing_mapping": ROUTING_MAP,
        }

    def set_active_model(self, model_name: str) -> None:
        """Set the default active classifier.

        Raises:
            MLRouterError: If the requested classifier is not loaded.
        """
        if model_name not in self._models:
            raise MLRouterError(
                f"Cannot set active model to '{model_name}'. "
                f"Available loaded models: {list(self._models.keys())}."
            )
        self._active_model_name = model_name
        self._runtime_override_active = True
        self._config_error = None
        logger.info("MLRouter active classifier switched to '%s'", model_name)

    async def benchmark(self, sample_prompts: list[str]) -> dict[str, Any]:
        """Compare all available classifiers on latency and prediction agreement."""
        await self.ensure_loaded()
        results: dict[str, Any] = {}

        for name, clf in self._models.items():
            latencies: list[float] = []
            predictions: list[str] = []

            for p in sample_prompts:
                t0 = time.perf_counter()
                pred = await asyncio.to_thread(self._predict_sync, p, name)
                lat = (time.perf_counter() - t0) * 1000.0
                latencies.append(lat)
                predictions.append(pred.predicted_tier)

            avg_lat = float(np.mean(latencies)) if latencies else 0.0
            p95_lat = float(np.percentile(latencies, 95)) if latencies else 0.0

            results[name] = {
                "algorithm": type(clf).__name__,
                "samples_evaluated": len(sample_prompts),
                "avg_latency_ms": round(avg_lat, 3),
                "p95_latency_ms": round(p95_lat, 3),
                "tier_distribution": {
                    cls_name: predictions.count(cls_name) for cls_name in self._classes
                },
            }

        return results


# --------------------------------------------------------------------------- #
# Module Singleton                                                             #
# --------------------------------------------------------------------------- #
_router_instance: MLRouter | None = None


def get_ml_router() -> MLRouter:
    """Return the application-wide :class:`MLRouter` singleton."""
    global _router_instance  # noqa: PLW0603
    if _router_instance is None:
        _router_instance = MLRouter()
    return _router_instance


def reset_ml_router() -> None:
    """Reset the ML router singleton (useful for testing)."""
    global _router_instance  # noqa: PLW0603
    _router_instance = None
