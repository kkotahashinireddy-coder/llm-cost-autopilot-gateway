"""
Phase 7 Evaluation Engine — Strategy Comparison, Metrics & Reporting.

Compares six routing strategies on the independent 36-prompt evaluation set:
1. always_cheap         -> gemini/gemini-3.5-flash (SIMPLE)
2. always_strong        -> openai/gpt-4o (COMPLEX, baseline)
3. heuristic            -> PromptAnalyzer + ProviderRouter
4. gradient_boosting    -> MLRouter (GradientBoostingClassifier)
5. random_forest        -> MLRouter (RandomForestClassifier)
6. logistic_regression  -> MLRouter (LogisticRegression)

Clearly distinguishes:
- Offline/mock evaluation vs. live provider execution.
- Deterministic estimated API cost vs. actual provider-reported usage & cost.
- Synthetic tier labels (`human_verified=False`) vs. quality evaluation.
"""
from __future__ import annotations

import json
import logging
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from app.core.config import Settings, get_settings
from app.evaluation.dataset import (
    DATASET_METADATA,
    EvaluationSample,
    get_evaluation_dataset,
    verify_no_training_overlap,
)
from app.evaluation.repository import EvaluationRepository
from app.providers.base import BaseProvider, ProviderResponse
from app.providers.gemini import GeminiProvider
from app.providers.openai import OpenAIProvider
from app.routing.analyzer import PromptAnalyzer
from app.routing.cost_estimator import CostEstimator
from app.routing.ml_router import ROUTING_MAP, MLRouter
from app.routing.router import ProviderRouter

logger = logging.getLogger(__name__)

CLASSES: list[str] = ["SIMPLE", "MEDIUM", "COMPLEX"]
ALL_STRATEGIES: tuple[str, ...] = (
    "always_cheap",
    "always_strong",
    "heuristic",
    "gradient_boosting",
    "random_forest",
    "logistic_regression",
)

DEFAULT_JSON_REPORT_PATH = "reports/phase_7_evaluation_results.json"


class EvaluationEngine:
    """Runs offline or live comparative routing evaluations and persists results."""

    def __init__(
        self,
        settings: Settings | None = None,
        repository: EvaluationRepository | None = None,
        ml_router: MLRouter | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._repo = repository or EvaluationRepository(self._settings.database_path)
        self._ml_router = ml_router or MLRouter(settings=self._settings)
        self._provider_router = ProviderRouter(settings=self._settings)

    def _get_live_provider(self, provider_name: str) -> BaseProvider:
        if provider_name == "gemini":
            return GeminiProvider(self._settings)
        if provider_name == "openai":
            return OpenAIProvider(self._settings)
        raise ValueError(f"Unsupported provider '{provider_name}'")

    async def _route_single(
        self, strategy: str, sample: EvaluationSample
    ) -> dict[str, Any]:
        """Compute routing decision and routing latency for one strategy and sample."""
        t0 = time.perf_counter()

        if strategy == "always_cheap":
            predicted_tier = "SIMPLE"
            spec = ROUTING_MAP["SIMPLE"]
            provider = spec["provider"]
            model = spec["model"]
            fallback_used = False
            fallback_reason = None
            confidence = 1.0
        elif strategy == "always_strong":
            predicted_tier = "COMPLEX"
            spec = ROUTING_MAP["COMPLEX"]
            provider = spec["provider"]
            model = spec["model"]
            fallback_used = False
            fallback_reason = None
            confidence = 1.0
        elif strategy == "heuristic":
            analysis = PromptAnalyzer.analyze(sample.prompt)
            decision = self._provider_router.route(
                prompt=sample.prompt,
                complexity=analysis,
            )
            predicted_tier = decision.complexity_level
            provider = decision.selected_provider
            model = decision.selected_model
            fallback_used = False
            fallback_reason = None
            confidence = float(decision.complexity_score)
        elif strategy in ("gradient_boosting", "random_forest", "logistic_regression"):
            pred = await self._ml_router.predict_for_evaluation(sample.prompt, strategy)
            predicted_tier = pred.predicted_tier
            provider = pred.selected_provider
            model = pred.selected_model
            fallback_used = pred.fallback_used
            fallback_reason = pred.fallback_reason
            confidence = float(pred.confidence)
        else:
            raise ValueError(f"Unsupported evaluation strategy: '{strategy}'")

        routing_latency_ms = round((time.perf_counter() - t0) * 1000.0, 4)
        est = CostEstimator.calculate_cost(
            provider=provider,
            model=model,
            prompt=sample.prompt,
            complexity=predicted_tier,
        )

        return {
            "sample_id": sample.sample_id,
            "category": sample.category,
            "expected_tier": sample.expected_tier,
            "predicted_tier": predicted_tier,
            "correct": predicted_tier == sample.expected_tier,
            "confidence": round(confidence, 4),
            "selected_provider": provider,
            "selected_model": model,
            "model_key": f"{provider}/{model}",
            "routing_latency_ms": routing_latency_ms,
            "routing_fallback_used": fallback_used,
            "routing_fallback_reason": fallback_reason,
            "estimated_input_tokens": est.estimated_input_tokens,
            "estimated_output_tokens": est.estimated_output_tokens,
            "estimated_cost_usd": est.estimated_total_cost,
            "actual_cost_usd": None,
            "actual_tokens": None,
            "execution_status": "offline_simulated",
            "execution_error": None,
            "provider_fallback_used": False,
        }

    async def _execute_live(
        self,
        decision_rec: dict[str, Any],
        sample: EvaluationSample,
        max_output_tokens: int = 256,
    ) -> None:
        """Attempt live provider execution with fallback; never fabricates metrics on failure."""
        primary_provider = decision_rec["selected_provider"]
        primary_model = decision_rec["selected_model"]
        alt_provider = "openai" if primary_provider == "gemini" else "gemini"
        alt_model = (
            self._settings.openai_model if alt_provider == "openai" else self._settings.gemini_model
        )

        resp: ProviderResponse | None = None
        used_provider = primary_provider
        used_model = primary_model

        try:
            async with self._get_live_provider(primary_provider) as prov:
                resp = await prov.generate(
                    sample.prompt,
                    model=primary_model,
                    max_output_tokens=max_output_tokens,
                )
            decision_rec["execution_status"] = "live_success"
        except Exception as primary_exc:
            try:
                async with self._get_live_provider(alt_provider) as alt_p:
                    resp = await alt_p.generate(
                        sample.prompt,
                        model=alt_model,
                        max_output_tokens=max_output_tokens,
                    )
                used_provider = alt_provider
                used_model = alt_model
                decision_rec["provider_fallback_used"] = True
                decision_rec["execution_status"] = "live_fallback_success"
                decision_rec["execution_error"] = f"Primary failed: {primary_exc}"
            except Exception as alt_exc:
                decision_rec["provider_fallback_used"] = True
                decision_rec["execution_status"] = "live_error"
                decision_rec["execution_error"] = (
                    f"Primary ({primary_provider}): {primary_exc}; Fallback ({alt_provider}): {alt_exc}"
                )
                return

        if resp is not None:
            in_toks = resp.prompt_token_count or 0
            out_toks = (resp.candidates_token_count or 0) + (resp.reasoning_token_count or 0)
            if resp.prompt_token_count is not None or resp.candidates_token_count is not None:
                act = CostEstimator.calculate_cost_from_tokens(
                    provider=used_provider,
                    model=used_model,
                    input_tokens=in_toks,
                    output_tokens=out_toks,
                )
                decision_rec["actual_cost_usd"] = act.estimated_total_cost
                decision_rec["actual_tokens"] = resp.total_token_count or (in_toks + out_toks)
            decision_rec["final_provider"] = used_provider
            decision_rec["final_model"] = used_model

    async def run_evaluation(
        self,
        *,
        mode: str = "offline",
        strategies: list[str] | None = None,
        persist: bool = True,
        export_json: bool = True,
        json_report_path: str | None = None,
        shuffle: bool = False,
        max_live_samples: int | None = None,
    ) -> dict[str, Any]:
        """Execute a full comparative evaluation run across selected strategies."""
        normalized_mode = mode.strip().lower()
        if normalized_mode not in ("offline", "live"):
            raise ValueError("Evaluation mode must be 'offline' or 'live'.")

        selected_strategies = list(strategies or ALL_STRATEGIES)
        # Ensure baseline always_strong is included so cost savings can be computed cleanly
        if "always_strong" not in selected_strategies:
            selected_strategies.append("always_strong")

        samples = get_evaluation_dataset(shuffle=shuffle)
        if normalized_mode == "live" and max_live_samples is not None and max_live_samples > 0:
            samples = samples[:max_live_samples]

        overlap_ok, overlapping_ids = verify_no_training_overlap(samples)
        if not overlap_ok:
            raise ValueError(f"Evaluation dataset overlaps training data: {overlapping_ids}")

        # Ensure ML artifacts are loaded once before timing
        await self._ml_router.ensure_loaded()

        # Run routing + optional live execution per strategy
        details: dict[str, list[dict[str, Any]]] = {}
        for strategy in selected_strategies:
            strat_rows: list[dict[str, Any]] = []
            for sample in samples:
                rec = await self._route_single(strategy, sample)
                if normalized_mode == "live":
                    await self._execute_live(rec, sample)
                strat_rows.append(rec)
            details[strategy] = strat_rows

        # Compute strong-baseline estimated total cost & tier agreement reference
        strong_rows = details["always_strong"]
        strong_est_total = sum(float(r["estimated_cost_usd"]) for r in strong_rows)
        strong_actual_vals = [
            float(r["actual_cost_usd"]) for r in strong_rows if r["actual_cost_usd"] is not None
        ]
        strong_actual_total = sum(strong_actual_vals) if strong_actual_vals else None

        strategy_summaries: dict[str, Any] = {}
        comparison_rows: list[dict[str, Any]] = []

        for strategy in selected_strategies:
            rows = details[strategy]
            y_true = [r["expected_tier"] for r in rows]
            y_pred = [r["predicted_tier"] for r in rows]
            latencies = [float(r["routing_latency_ms"]) for r in rows]

            acc = float(accuracy_score(y_true, y_pred))
            prec = float(precision_score(y_true, y_pred, labels=CLASSES, average="macro", zero_division=0))
            rec_score = float(recall_score(y_true, y_pred, labels=CLASSES, average="macro", zero_division=0))
            f1 = float(f1_score(y_true, y_pred, labels=CLASSES, average="macro", zero_division=0))
            cm = confusion_matrix(y_true, y_pred, labels=CLASSES).tolist()

            avg_lat = float(np.mean(latencies)) if latencies else 0.0
            med_lat = float(np.median(latencies)) if latencies else 0.0
            p95_lat = float(np.percentile(latencies, 95)) if latencies else 0.0

            model_counts: dict[str, int] = {}
            for r in rows:
                mk = str(r["model_key"])
                model_counts[mk] = model_counts.get(mk, 0) + 1
            model_pct = {
                k: round((v / len(rows)) * 100.0, 2) if rows else 0.0
                for k, v in model_counts.items()
            }

            fallback_count = sum(
                1 for r in rows if r["routing_fallback_used"] or r["provider_fallback_used"]
            )
            error_count = sum(1 for r in rows if r["execution_status"] == "live_error")
            fallback_freq = round(fallback_count / len(rows), 4) if rows else 0.0
            error_rate = round(error_count / len(rows), 4) if rows else 0.0

            est_total = sum(float(r["estimated_cost_usd"]) for r in rows)
            actual_vals = [
                float(r["actual_cost_usd"]) for r in rows if r["actual_cost_usd"] is not None
            ]
            actual_total = round(sum(actual_vals), 6) if actual_vals else None

            savings_usd = strong_est_total - est_total
            savings_pct = (savings_usd / strong_est_total * 100.0) if strong_est_total > 0 else 0.0

            # Quality comparison against always_strong (tier/model capability alignment + explicit status)
            strong_tier_matches = sum(
                1 for r in rows if r["selected_model"] == ROUTING_MAP["COMPLEX"]["model"]
            )
            quality_status = (
                "not_measured_offline_mock"
                if normalized_mode == "offline"
                else ("live_partial_or_failed" if error_count > 0 else "live_completed_without_judge")
            )

            strat_summary: dict[str, Any] = {
                "strategy": strategy,
                "execution_mode": "offline_mock" if normalized_mode == "offline" else "live_provider",
                "sample_count": len(rows),
                "classification": {
                    "label_source": "synthetic_phase7",
                    "human_verified": False,
                    "classes": CLASSES,
                    "accuracy": round(acc, 4),
                    "precision_macro": round(prec, 4),
                    "recall_macro": round(rec_score, 4),
                    "f1_macro": round(f1, 4),
                    "confusion_matrix": cm,
                },
                "latency_ms": {
                    "avg": round(avg_lat, 4),
                    "median": round(med_lat, 4),
                    "p95": round(p95_lat, 4),
                },
                "model_selection_distribution": {
                    "counts": model_counts,
                    "percentages": model_pct,
                },
                "fallback_count": fallback_count,
                "fallback_frequency": fallback_freq,
                "error_count": error_count,
                "error_rate": error_rate,
                "cost": {
                    "cost_basis": "estimated_rate_card" if actual_total is None else "actual_provider_tokens",
                    "estimated_total_cost_usd": round(est_total, 6),
                    "avg_estimated_cost_per_request_usd": round(est_total / len(rows), 6) if rows else 0.0,
                    "actual_total_cost_usd": actual_total,
                    "baseline_always_strong_estimated_cost_usd": round(strong_est_total, 6),
                    "baseline_always_strong_actual_cost_usd": round(strong_actual_total, 6) if strong_actual_total is not None else None,
                    "cost_savings_vs_always_strong_usd": round(savings_usd, 6),
                    "cost_savings_vs_always_strong_pct": round(savings_pct, 2),
                },
                "quality_vs_always_strong": {
                    "status": quality_status,
                    "strong_model_match_rate": round(strong_tier_matches / len(rows), 4) if rows else 0.0,
                    "complex_tier_recall": (
                        round(cm[2][2] / sum(cm[2]), 4) if sum(cm[2]) > 0 else 0.0
                    ),
                    "note": (
                        "Response quality is not directly scored in offline/mock mode; "
                        "synthetic tier accuracy and strong-tier alignment are reported separately."
                    ),
                },
            }
            strategy_summaries[strategy] = strat_summary
            comparison_rows.append({
                "strategy": strategy,
                "accuracy": strat_summary["classification"]["accuracy"],
                "precision_macro": strat_summary["classification"]["precision_macro"],
                "recall_macro": strat_summary["classification"]["recall_macro"],
                "f1_macro": strat_summary["classification"]["f1_macro"],
                "avg_latency_ms": strat_summary["latency_ms"]["avg"],
                "median_latency_ms": strat_summary["latency_ms"]["median"],
                "p95_latency_ms": strat_summary["latency_ms"]["p95"],
                "fallback_frequency": fallback_freq,
                "error_rate": error_rate,
                "estimated_total_cost_usd": strat_summary["cost"]["estimated_total_cost_usd"],
                "actual_total_cost_usd": actual_total,
                "cost_savings_vs_always_strong_pct": strat_summary["cost"]["cost_savings_vs_always_strong_pct"],
            })

        # Rank routing strategies (excluding static baselines) for executive summary
        ml_and_heuristic = [
            s for s in selected_strategies if s not in ("always_cheap", "always_strong")
        ]
        best_f1_strategy = (
            max(ml_and_heuristic, key=lambda s: strategy_summaries[s]["classification"]["f1_macro"])
            if ml_and_heuristic
            else None
        )

        run_id = f"eval-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}"
        created_at = datetime.now(UTC).isoformat()

        dataset_meta = dict(DATASET_METADATA)
        dataset_meta["total_samples"] = len(samples)
        dataset_meta["overlap_with_training_verified_zero"] = overlap_ok

        report_path_str: str | None = None
        summary_block: dict[str, Any] = {
            "run_id": run_id,
            "created_at": created_at,
            "execution_mode": "offline_mock" if normalized_mode == "offline" else "live_provider",
            "sample_count": len(samples),
            "strategies_evaluated": selected_strategies,
            "best_routing_strategy_by_macro_f1": best_f1_strategy,
            "synthetic_labels_human_verified": False,
            "live_provider_credentials": {
                "gemini_configured": self._settings.is_gemini_configured,
                "openai_configured": self._settings.is_openai_configured,
            },
        }

        payload: dict[str, Any] = {
            "run_id": run_id,
            "created_at": created_at,
            "execution_mode": summary_block["execution_mode"],
            "baseline_strategy": "always_strong",
            "dataset_metadata": dataset_meta,
            "summary": summary_block,
            "comparison": comparison_rows,
            "strategies": strategy_summaries,
            "details": details,
            "json_report_path": None,
        }

        if export_json:
            out_path = Path(json_report_path or DEFAULT_JSON_REPORT_PATH)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            report_path_str = str(out_path)
            payload["json_report_path"] = report_path_str
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
            logger.info("Exported Phase 7 evaluation JSON report to %s", out_path)

        if persist:
            self._repo.save_run(payload)

        return payload
