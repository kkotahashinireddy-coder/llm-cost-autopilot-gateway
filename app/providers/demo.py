"""
Safe local demonstration provider — Phase 9.

Allows recruiters, interviewers, and developers to explore routing, cost
estimation, caching, observability, and the dashboard without real provider API
credentials or spending billing credits.

All responses returned by :class:`DemoProvider` are explicitly marked as
simulated mock outputs and are never represented as real upstream LLM calls.
"""
from __future__ import annotations

from app.providers.base import ProviderResponse
from app.routing.cost_estimator import CostEstimator


class DemoProvider:
    """Offline simulated LLM provider implementing the BaseProvider contract."""

    def __init__(self, provider_name: str, model_name: str) -> None:
        self._provider_name = provider_name
        self._model_name = model_name

    async def generate(
        self,
        prompt: str,
        *,
        model: str | None = None,
        max_output_tokens: int | None = None,
        timeout: float | None = None,  # noqa: ARG002
    ) -> ProviderResponse:
        """Return a clearly marked simulated response without network calls."""
        effective_model = model or self._model_name
        est_in = CostEstimator.estimate_input_tokens(prompt)
        est_out = min(max_output_tokens or 120, 120)

        preview = " ".join(prompt.strip().split())
        if len(preview) > 120:
            preview = f"{preview[:117]}..."

        mock_text = (
            f"[DEMO MODE - MOCK RESPONSE | routed to {self._provider_name}/{effective_model}] "
            f"Simulated gateway response for demonstration without live API credentials. "
            f"Prompt summary: \"{preview}\""
        )

        return ProviderResponse(
            text=mock_text,
            model=effective_model,
            provider=self._provider_name,
            prompt_token_count=est_in,
            candidates_token_count=est_out,
            total_token_count=est_in + est_out,
            reasoning_token_count=0,
        )

    async def close(self) -> None:
        """No external resources to release."""

    async def __aenter__(self) -> DemoProvider:
        return self

    async def __aexit__(self, *args: object) -> None:  # noqa: ARG002
        await self.close()
