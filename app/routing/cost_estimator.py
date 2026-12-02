"""
Cost Estimation Engine for LLM Cost Autopilot Gateway.

Provides offline, deterministic token and cost estimation for supported models
using Decimal-based financial math to eliminate floating-point inaccuracies.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal

from app.routing.analyzer import ComplexityLevel


@dataclass(frozen=True)
class ModelPricing:
    """Pricing configuration per 1 million tokens in USD."""

    input_cost_per_million: Decimal
    output_cost_per_million: Decimal


# Centralized pricing table (USD per 1M tokens)
# Easy to update when provider prices change
MODEL_PRICING_TABLE: dict[str, ModelPricing] = {
    # Google Gemini Models
    "gemini-2.0-flash": ModelPricing(
        input_cost_per_million=Decimal("0.075"),
        output_cost_per_million=Decimal("0.30"),
    ),
    "gemini-3.5-flash": ModelPricing(
        input_cost_per_million=Decimal("0.075"),
        output_cost_per_million=Decimal("0.30"),
    ),
    "gemini-3.8-flash": ModelPricing(
        input_cost_per_million=Decimal("0.075"),
        output_cost_per_million=Decimal("0.30"),
    ),
    "gemini-2.5-flash": ModelPricing(
        input_cost_per_million=Decimal("0.075"),
        output_cost_per_million=Decimal("0.30"),
    ),
    "gemini-2.5-pro": ModelPricing(
        input_cost_per_million=Decimal("1.25"),
        output_cost_per_million=Decimal("5.00"),
    ),
    # OpenAI Models
    "gpt-4o-mini": ModelPricing(
        input_cost_per_million=Decimal("0.15"),
        output_cost_per_million=Decimal("0.60"),
    ),
    "gpt-4o": ModelPricing(
        input_cost_per_million=Decimal("2.50"),
        output_cost_per_million=Decimal("10.00"),
    ),
}

# Fallback conservative default pricing for unrecognized models
DEFAULT_FALLBACK_PRICING = ModelPricing(
    input_cost_per_million=Decimal("0.20"),
    output_cost_per_million=Decimal("0.80"),
)


@dataclass(frozen=True)
class CostEstimate:
    """Structured cost estimate for a model and prompt."""

    provider: str
    model: str
    estimated_input_tokens: int
    estimated_output_tokens: int
    estimated_input_cost: float
    estimated_output_cost: float
    estimated_total_cost: float
    currency: str = "USD"
    is_estimate: bool = True
    disclaimer: str = (
        "Estimated cost based on token heuristics and published rate cards. "
        "Actual billing is determined by upstream provider tokenizers and usage."
    )


class CostEstimator:
    """Calculates deterministic token and cost estimates without external API calls."""

    @staticmethod
    def estimate_input_tokens(prompt: str) -> int:
        """Estimate token count from raw text using standard 4 chars per token rule of thumb."""
        if not prompt or not prompt.strip():
            return 0
        cleaned = prompt.strip()
        # English text typically averages ~4 characters or ~0.75 words per token
        char_based = math.ceil(len(cleaned) / 4.0)
        word_based = math.ceil(len(cleaned.split()) * 1.30)
        return max(1, max(char_based, word_based))

    @staticmethod
    def estimate_output_tokens(
        complexity: ComplexityLevel | str,
        max_output_tokens: int | None = None,
        prompt_has_simplicity_hint: bool = False,
    ) -> int:
        """Estimate expected completion length based on prompt complexity and hints."""
        if isinstance(complexity, str):
            try:
                complexity = ComplexityLevel(complexity.upper())
            except ValueError:
                complexity = ComplexityLevel.MEDIUM

        if prompt_has_simplicity_hint:
            base = 35
        elif complexity == ComplexityLevel.SIMPLE:
            base = 80
        elif complexity == ComplexityLevel.MEDIUM:
            base = 280
        else:  # COMPLEX
            base = 650

        if max_output_tokens and max_output_tokens > 0:
            return min(base, max_output_tokens)
        return base

    @classmethod
    def calculate_cost_from_tokens(
        cls,
        provider: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
    ) -> CostEstimate:
        """Compute structured cost estimate from known token counts using Decimal arithmetic."""
        pricing = MODEL_PRICING_TABLE.get(model.lower(), DEFAULT_FALLBACK_PRICING)
        million = Decimal("1000000")

        dec_in_tokens = Decimal(max(0, input_tokens))
        dec_out_tokens = Decimal(max(0, output_tokens))

        in_cost_dec = (dec_in_tokens * pricing.input_cost_per_million) / million
        out_cost_dec = (dec_out_tokens * pricing.output_cost_per_million) / million
        total_cost_dec = in_cost_dec + out_cost_dec

        round_spec = Decimal("0.000001")
        in_cost_rounded = float(in_cost_dec.quantize(round_spec, rounding=ROUND_HALF_UP))
        out_cost_rounded = float(out_cost_dec.quantize(round_spec, rounding=ROUND_HALF_UP))
        total_cost_rounded = float(total_cost_dec.quantize(round_spec, rounding=ROUND_HALF_UP))

        return CostEstimate(
            provider=provider,
            model=model,
            estimated_input_tokens=max(0, input_tokens),
            estimated_output_tokens=max(0, output_tokens),
            estimated_input_cost=in_cost_rounded,
            estimated_output_cost=out_cost_rounded,
            estimated_total_cost=total_cost_rounded,
        )

    @classmethod
    def calculate_cost(
        cls,
        provider: str,
        model: str,
        prompt: str,
        complexity: ComplexityLevel | str = ComplexityLevel.MEDIUM,
        max_output_tokens: int | None = None,
        prompt_has_simplicity_hint: bool = False,
    ) -> CostEstimate:
        """Compute structured cost estimate using exact Decimal arithmetic."""
        input_tokens = cls.estimate_input_tokens(prompt)
        output_tokens = (
            0
            if input_tokens == 0
            else cls.estimate_output_tokens(
                complexity=complexity,
                max_output_tokens=max_output_tokens,
                prompt_has_simplicity_hint=prompt_has_simplicity_hint,
            )
        )
        return cls.calculate_cost_from_tokens(
            provider=provider,
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )
