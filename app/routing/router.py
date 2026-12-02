"""
Intelligent Provider Router for LLM Cost Autopilot Gateway.

Selects the optimal LLM provider based on prompt complexity, cost estimates,
and model capability guidelines.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

from app.core.config import Settings, get_settings
from app.routing.analyzer import AnalysisResult, ComplexityLevel, PromptAnalyzer
from app.routing.cost_estimator import CostEstimate, CostEstimator

if TYPE_CHECKING:
    from app.routing.ml_router import MLPredictionResult

logger = logging.getLogger(__name__)


class InvalidModelOverrideError(ValueError):
    """Raised when a model override is unsupported or incompatible with a provider."""


_OPENAI_EXACT_MODELS = frozenset({"o1", "o3", "o4"})
_OPENAI_PREFIXES = ("gpt-", "o1-", "o3-", "o4-", "chatgpt-")
_GEMINI_PREFIXES = ("gemini-",)


@dataclass(frozen=True)
class RoutingDecision:
    """Deterministic or ML-assisted routing decision explaining provider selection."""

    selected_provider: str
    selected_model: str
    complexity_level: str
    complexity_score: float
    estimated_cost: CostEstimate
    reason: str
    alternative_provider: str | None = None
    alternative_model: str | None = None
    alternative_cost: CostEstimate | None = None
    routing_strategy: str = "heuristic"
    selected_classifier: str | None = None
    heuristic_fallback_used: bool = False
    routing_fallback_reason: str | None = None


class ProviderRouter:
    """Deterministic, policy-driven LLM provider router."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings: Settings = settings or get_settings()

    @classmethod
    def infer_provider_for_model(
        cls,
        model: str,
        settings: Settings | None = None,
    ) -> str | None:
        """Infer the owning provider ('gemini' or 'openai') for a model identifier."""
        normalized = model.strip().lower()
        if not normalized:
            return None

        if normalized == "gemini" or normalized.startswith(_GEMINI_PREFIXES):
            return "gemini"
        if normalized in _OPENAI_EXACT_MODELS or normalized.startswith(_OPENAI_PREFIXES):
            return "openai"

        if settings is not None:
            if normalized == settings.gemini_model.strip().lower():
                return "gemini"
            if normalized == settings.openai_model.strip().lower():
                return "openai"

        return None

    @classmethod
    def validate_provider_model(
        cls,
        provider: str,
        model: str,
        settings: Settings | None = None,
    ) -> None:
        """Validate that *model* is supported and compatible with *provider*."""
        cleaned_model = model.strip()
        if not cleaned_model:
            raise InvalidModelOverrideError("Model identifier cannot be empty or whitespace.")

        inferred = cls.infer_provider_for_model(cleaned_model, settings=settings)
        if inferred is None:
            raise InvalidModelOverrideError(
                f"Unsupported or unrecognized model '{cleaned_model}'. "
                "Supported models belong to 'gemini' (e.g. gemini-3.5-flash, gemini-2.5-pro) "
                "or 'openai' (e.g. gpt-4o-mini, gpt-4o)."
            )

        if inferred != provider.strip().lower():
            raise InvalidModelOverrideError(
                f"Model '{cleaned_model}' belongs to provider '{inferred}' and is incompatible "
                f"with provider '{provider}'."
            )

    def route(
        self,
        prompt: str,
        complexity: AnalysisResult | None = None,
        max_output_tokens: int | None = None,
        model_override: str | None = None,
    ) -> RoutingDecision:
        """Route a prompt to the optimal provider based on complexity and cost.

        Args:
            prompt: User prompt text.
            complexity: Optional precomputed complexity result.
            max_output_tokens: Optional token cap.
            model_override: Optional model override; validated and aligned with its provider.

        Returns:
            A detailed RoutingDecision with selected and alternative options.

        Raises:
            InvalidModelOverrideError: If *model_override* is blank or unsupported.
        """
        analysis = complexity or PromptAnalyzer.analyze(prompt)
        has_simplicity_hint = bool(analysis.signals.get("simplicity_modifiers"))

        gemini_model = self._settings.gemini_model
        openai_model = self._settings.openai_model

        # Handle explicit model_override while enforcing provider/model consistency
        if model_override is not None:
            cleaned_override = model_override.strip()
            target_provider = self.infer_provider_for_model(
                cleaned_override, settings=self._settings
            )
            if not cleaned_override or target_provider is None:
                raise InvalidModelOverrideError(
                    f"Unsupported or invalid model_override '{model_override}'. "
                    "Use a valid Gemini (gemini-*) or OpenAI (gpt-*, o1*, o3*, o4*) model."
                )

            override_estimate = CostEstimator.calculate_cost(
                provider=target_provider,
                model=cleaned_override,
                prompt=prompt,
                complexity=analysis.level,
                max_output_tokens=max_output_tokens,
                prompt_has_simplicity_hint=has_simplicity_hint,
            )

            if target_provider == "gemini":
                alt_provider, alt_model = "openai", openai_model
            else:
                alt_provider, alt_model = "gemini", gemini_model

            alt_estimate = CostEstimator.calculate_cost(
                provider=alt_provider,
                model=alt_model,
                prompt=prompt,
                complexity=analysis.level,
                max_output_tokens=max_output_tokens,
                prompt_has_simplicity_hint=has_simplicity_hint,
            )

            reason = (
                f"Applied model_override '{cleaned_override}': aligned with provider "
                f"'{target_provider}' (fallback: {alt_provider}/{alt_model})."
            )
            logger.info(
                "Router decision (override): selected=%s/%s alt=%s/%s level=%s score=%.2f",
                target_provider,
                cleaned_override,
                alt_provider,
                alt_model,
                analysis.level.value,
                analysis.score,
            )
            return RoutingDecision(
                selected_provider=target_provider,
                selected_model=cleaned_override,
                complexity_level=analysis.level.value,
                complexity_score=analysis.score,
                estimated_cost=override_estimate,
                reason=reason,
                alternative_provider=alt_provider,
                alternative_model=alt_model,
                alternative_cost=alt_estimate,
                routing_strategy="model_override",
                selected_classifier=None,
                heuristic_fallback_used=False,
            )

        # Candidate 1: Gemini
        gemini_estimate = CostEstimator.calculate_cost(
            provider="gemini",
            model=gemini_model,
            prompt=prompt,
            complexity=analysis.level,
            max_output_tokens=max_output_tokens,
            prompt_has_simplicity_hint=has_simplicity_hint,
        )

        # Candidate 2: OpenAI
        openai_estimate = CostEstimator.calculate_cost(
            provider="openai",
            model=openai_model,
            prompt=prompt,
            complexity=analysis.level,
            max_output_tokens=max_output_tokens,
            prompt_has_simplicity_hint=has_simplicity_hint,
        )

        # Decision logic based on complexity tier
        if analysis.level == ComplexityLevel.SIMPLE:
            # Simple prompts: prioritize lowest cost per request
            if gemini_estimate.estimated_total_cost <= openai_estimate.estimated_total_cost:
                primary = ("gemini", gemini_model, gemini_estimate)
                alt = ("openai", openai_model, openai_estimate)
            else:
                primary = ("openai", openai_model, openai_estimate)
                alt = ("gemini", gemini_model, gemini_estimate)

            reason = (
                f"Selected lower-cost provider {primary[0]} ({primary[1]}) "
                f"for SIMPLE prompt (${primary[2].estimated_total_cost:.6f} vs "
                f"${alt[2].estimated_total_cost:.6f})."
            )

        elif analysis.level == ComplexityLevel.MEDIUM:
            # Medium prompts: balanced cost and capability
            # If cost difference is significant (>25%), use the more cost-effective option
            if gemini_estimate.estimated_total_cost < openai_estimate.estimated_total_cost:
                primary = ("gemini", gemini_model, gemini_estimate)
                alt = ("openai", openai_model, openai_estimate)
            else:
                primary = ("openai", openai_model, openai_estimate)
                alt = ("gemini", gemini_model, gemini_estimate)

            reason = (
                f"Balanced cost and capability for MEDIUM complexity (score={analysis.score:.2f}): "
                f"selected {primary[0]} ({primary[1]})."
            )

        else:
            # COMPLEX prompts: high reasoning, code blocks, or multi-step logic
            # Directs to capable tier. If an advanced model like gpt-4o is configured, prioritize it;
            # otherwise select the provider with highest contextual reasoning capability.
            if "gpt-4o" in openai_model.lower() and not openai_model.lower().endswith("mini"):
                primary = ("openai", openai_model, openai_estimate)
                alt = ("gemini", gemini_model, gemini_estimate)
                reason = (
                    f"COMPLEX prompt (score={analysis.score:.2f}): routed to high-capability "
                    f"model {primary[0]} ({primary[1]})."
                )
            else:
                # Default between flash/mini: Gemini provides high output token headroom and cost efficiency
                primary = ("gemini", gemini_model, gemini_estimate)
                alt = ("openai", openai_model, openai_estimate)
                reason = (
                    f"COMPLEX prompt (score={analysis.score:.2f}): selected {primary[0]} ({primary[1]}) "
                    f"with cost-effective token capacity."
                )

        logger.info(
            "Router decision: selected=%s/%s alt=%s/%s level=%s score=%.2f",
            primary[0],
            primary[1],
            alt[0],
            alt[1],
            analysis.level.value,
            analysis.score,
        )

        return RoutingDecision(
            selected_provider=primary[0],
            selected_model=primary[1],
            complexity_level=analysis.level.value,
            complexity_score=analysis.score,
            estimated_cost=primary[2],
            reason=reason,
            alternative_provider=alt[0],
            alternative_model=alt[1],
            alternative_cost=alt[2],
            routing_strategy="heuristic",
            selected_classifier=None,
            heuristic_fallback_used=False,
        )

    def route_from_ml_prediction(
        self,
        prompt: str,
        prediction: MLPredictionResult,
        max_output_tokens: int | None = None,
        *,
        ml_enabled: bool = True,
        configured_classifier: str | None = None,
    ) -> RoutingDecision:
        """Build a :class:`RoutingDecision` directly from an ML classifier prediction.

        When the ML prediction succeeded, selects the predicted provider/model
        directly without running a second heuristic complexity decision.
        When ML fell back to heuristic (or is disabled), routes via heuristic
        :meth:`route` and records ``heuristic_fallback_used`` accurately.
        """
        if prediction.fallback_used or not ml_enabled:
            heuristic_analysis = PromptAnalyzer.analyze(prompt)
            base = self.route(
                prompt=prompt,
                complexity=heuristic_analysis,
                max_output_tokens=max_output_tokens,
            )
            reason = (
                f"{base.reason} (ML fallback: {prediction.fallback_reason})"
                if prediction.fallback_reason and ml_enabled
                else base.reason
            )
            return RoutingDecision(
                selected_provider=base.selected_provider,
                selected_model=base.selected_model,
                complexity_level=base.complexity_level,
                complexity_score=base.complexity_score,
                estimated_cost=base.estimated_cost,
                reason=reason,
                alternative_provider=base.alternative_provider,
                alternative_model=base.alternative_model,
                alternative_cost=base.alternative_cost,
                routing_strategy="heuristic",
                selected_classifier=configured_classifier if ml_enabled else None,
                heuristic_fallback_used=bool(ml_enabled and prediction.fallback_used),
                routing_fallback_reason=prediction.fallback_reason,
            )

        primary_provider = prediction.selected_provider
        primary_model = prediction.selected_model
        self.validate_provider_model(primary_provider, primary_model, settings=self._settings)

        if primary_provider == "gemini":
            alt_provider, alt_model = "openai", self._settings.openai_model
        else:
            alt_provider, alt_model = "gemini", self._settings.gemini_model

        primary_estimate = CostEstimator.calculate_cost(
            provider=primary_provider,
            model=primary_model,
            prompt=prompt,
            complexity=prediction.predicted_tier,
            max_output_tokens=max_output_tokens,
        )
        alt_estimate = CostEstimator.calculate_cost(
            provider=alt_provider,
            model=alt_model,
            prompt=prompt,
            complexity=prediction.predicted_tier,
            max_output_tokens=max_output_tokens,
        )

        reason = (
            f"ML classifier '{prediction.model_name}' ({prediction.algorithm}) predicted "
            f"tier '{prediction.predicted_tier}' with {prediction.confidence * 100:.1f}% confidence; "
            f"routed to {primary_provider}/{primary_model}."
        )

        return RoutingDecision(
            selected_provider=primary_provider,
            selected_model=primary_model,
            complexity_level=prediction.predicted_tier,
            complexity_score=prediction.confidence,
            estimated_cost=primary_estimate,
            reason=reason,
            alternative_provider=alt_provider,
            alternative_model=alt_model,
            alternative_cost=alt_estimate,
            routing_strategy="ml",
            selected_classifier=prediction.model_name,
            heuristic_fallback_used=False,
            routing_fallback_reason=None,
        )
