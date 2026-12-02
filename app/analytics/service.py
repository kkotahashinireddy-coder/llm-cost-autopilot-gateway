"""
Analytics, Savings Tracker, and Budget Monitoring service.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import ROUND_HALF_UP, Decimal
from enum import Enum
from typing import Any

from app.core.config import Settings, get_settings
from app.routing.cost_estimator import DEFAULT_FALLBACK_PRICING, MODEL_PRICING_TABLE
from app.storage.database import UsageRepository

logger = logging.getLogger(__name__)


class BudgetStatus(str, Enum):
    """Spending budget health status."""

    NORMAL = "NORMAL"
    WARNING = "WARNING"
    CRITICAL = "CRITICAL"
    EXCEEDED = "EXCEEDED"


@dataclass(frozen=True)
class TimeRangeFilter:
    """Helper for converting human time ranges to ISO-8601 timestamps."""

    @staticmethod
    def resolve_start_time(time_range: str = "all") -> str | None:
        """Resolve start timestamp based on range descriptor."""
        normalized = time_range.strip().lower()
        now = datetime.now(UTC)

        if normalized in ("today", "1d"):
            start = now.replace(hour=0, minute=0, second=0, microsecond=0)
            return start.isoformat()
        if normalized in ("7d", "last_7_days", "week"):
            start = now - timedelta(days=7)
            return start.isoformat()
        if normalized in ("30d", "last_30_days", "month"):
            start = now - timedelta(days=30)
            return start.isoformat()
        # Default: all time
        return None


class AnalyticsService:
    """Core analytics, cost calculation, and budget calculation service."""

    def __init__(
        self,
        repository: UsageRepository | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._repo = repository or UsageRepository(self._settings.database_path)

    # ---------------------------------------------------------------------- #
    # 1. Summary Metrics                                                     #
    # ---------------------------------------------------------------------- #
    def get_summary(self, time_range: str = "all") -> dict[str, Any]:
        """Aggregate summary statistics across the requested timeframe."""
        start_time = TimeRangeFilter.resolve_start_time(time_range)
        summary = self._repo.get_summary_metrics(start_time=start_time)
        summary["time_range"] = time_range
        return summary

    # ---------------------------------------------------------------------- #
    # 2. Provider Breakdown                                                  #
    # ---------------------------------------------------------------------- #
    def get_providers_analytics(self, time_range: str = "all") -> dict[str, Any]:
        """Retrieve per-provider usage, cost, and latency breakdown."""
        start_time = TimeRangeFilter.resolve_start_time(time_range)
        providers = self._repo.get_provider_breakdown(start_time=start_time)
        return {
            "time_range": time_range,
            "providers": providers,
        }

    # ---------------------------------------------------------------------- #
    # 3. Complexity Distribution                                             #
    # ---------------------------------------------------------------------- #
    def get_complexity_distribution(self, time_range: str = "all") -> dict[str, Any]:
        """Retrieve complexity breakdown (counts and percentages)."""
        start_time = TimeRangeFilter.resolve_start_time(time_range)
        distribution = self._repo.get_complexity_distribution(start_time=start_time)
        distribution["time_range"] = time_range
        return distribution

    # ---------------------------------------------------------------------- #
    # 4. Transparent Savings Calculator                                      #
    # ---------------------------------------------------------------------- #
    def get_savings(
        self,
        baseline_model: str | None = None,
        time_range: str = "all",
    ) -> dict[str, Any]:
        """Calculate estimated savings by comparing actual routed cost against a baseline.

        Uses exact token counts recorded for each request to compute what the baseline
        would have billed at current published rates.
        """
        model_name = (baseline_model or self._settings.baseline_model).strip()
        provider_name = self._settings.baseline_provider
        start_time = TimeRangeFilter.resolve_start_time(time_range)

        # Retrieve records for the timeframe (up to 10,000)
        records, total_count = self._repo.get_records(
            limit=10000,
            offset=0,
            status="success",
            start_time=start_time,
        )

        if not records:
            return {
                "time_range": time_range,
                "baseline_provider": provider_name,
                "baseline_model": model_name,
                "requests_analyzed": 0,
                "actual_routed_cost": 0.0,
                "baseline_cost": 0.0,
                "savings_amount": 0.0,
                "savings_percentage": 0.0,
                "routed_to_lower_cost_count": 0,
                "routed_to_capable_tier_count": 0,
                "is_estimate": True,
                "disclaimer": "Savings are estimated by comparing actual routed token volume against baseline rate cards.",
            }

        pricing = MODEL_PRICING_TABLE.get(model_name.lower(), DEFAULT_FALLBACK_PRICING)
        million = Decimal("1000000")

        total_actual = Decimal("0.0")
        total_baseline = Decimal("0.0")
        lower_cost_count = 0
        capable_tier_count = 0

        for r in records:
            # Use post-call actual calculated cost when available, otherwise pre-call routing estimate
            cost_val = r.actual_total_cost if r.actual_total_cost is not None else r.estimated_total_cost
            actual_cost = Decimal(str(cost_val))
            total_actual += actual_cost

            # Compute what baseline would have cost with the same token usage
            prompt_toks = Decimal(r.prompt_tokens)
            cand_toks = Decimal(r.candidate_tokens)
            item_baseline = (
                (prompt_toks * pricing.input_cost_per_million / million)
                + (cand_toks * pricing.output_cost_per_million / million)
            )
            total_baseline += item_baseline

            if actual_cost < item_baseline:
                lower_cost_count += 1
            else:
                capable_tier_count += 1

        savings_amount = total_baseline - total_actual
        if total_baseline > 0:
            savings_pct = (savings_amount / total_baseline) * Decimal("100")
        else:
            savings_pct = Decimal("0.0")

        round_spec = Decimal("0.000001")
        return {
            "time_range": time_range,
            "baseline_provider": provider_name,
            "baseline_model": model_name,
            "requests_analyzed": len(records),
            "actual_routed_cost": float(total_actual.quantize(round_spec, rounding=ROUND_HALF_UP)),
            "baseline_cost": float(total_baseline.quantize(round_spec, rounding=ROUND_HALF_UP)),
            "savings_amount": float(savings_amount.quantize(round_spec, rounding=ROUND_HALF_UP)),
            "savings_percentage": round(float(savings_pct), 2),
            "routed_to_lower_cost_count": lower_cost_count,
            "routed_to_capable_tier_count": capable_tier_count,
            "is_estimate": True,
            "disclaimer": "Savings are estimated by comparing actual routed token volume against baseline rate cards.",
        }

    # ---------------------------------------------------------------------- #
    # 5. Budget Monitoring                                                   #
    # ---------------------------------------------------------------------- #
    def get_budget_status(self) -> dict[str, Any]:
        """Compute current daily and monthly spending against configured budgets."""
        now = datetime.now(UTC)

        # 1. Daily period (UTC midnight to now)
        today_start = now.replace(hour=0, minute=0, second=0, microsecond=0).isoformat()
        now_iso = now.isoformat()
        daily_spent = self._repo.get_spending_between(today_start, now_iso)
        daily_limit = self._settings.daily_budget_usd

        # 2. Monthly period (1st of month to now)
        month_start = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0).isoformat()
        monthly_spent = self._repo.get_spending_between(month_start, now_iso)
        monthly_limit = self._settings.monthly_budget_usd

        # Calculate ratios
        daily_ratio = (daily_spent / daily_limit) if daily_limit > 0 else 0.0
        monthly_ratio = (monthly_spent / monthly_limit) if monthly_limit > 0 else 0.0

        # Primary warning status is governed by the worst of daily or monthly
        worst_ratio = max(daily_ratio, monthly_ratio)
        warn_thresh = self._settings.budget_warning_threshold
        crit_thresh = self._settings.budget_critical_threshold

        if worst_ratio >= 1.0:
            status = BudgetStatus.EXCEEDED
            explanation = "Spending has reached or exceeded your configured budget limit."
        elif worst_ratio >= crit_thresh:
            status = BudgetStatus.CRITICAL
            explanation = f"Critical spending alert: {worst_ratio * 100:.1f}% of budget consumed."
        elif worst_ratio >= warn_thresh:
            status = BudgetStatus.WARNING
            explanation = f"Warning: {worst_ratio * 100:.1f}% of budget consumed."
        else:
            status = BudgetStatus.NORMAL
            explanation = "Spending is well within configured budget parameters."

        return {
            "status": status.value,
            "explanation": explanation,
            "daily": {
                "budget_usd": daily_limit,
                "spent_usd": daily_spent,
                "remaining_usd": max(0.0, round(daily_limit - daily_spent, 6)),
                "percentage_used": round(daily_ratio * 100.0, 1),
            },
            "monthly": {
                "budget_usd": monthly_limit,
                "spent_usd": monthly_spent,
                "remaining_usd": max(0.0, round(monthly_limit - monthly_spent, 6)),
                "percentage_used": round(monthly_ratio * 100.0, 1),
            },
            "thresholds": {
                "warning_percent": round(warn_thresh * 100.0, 0),
                "critical_percent": round(crit_thresh * 100.0, 0),
                "exceeded_percent": 100.0,
            },
        }

    # ---------------------------------------------------------------------- #
    # 7. Model & Routing Strategy Breakdown (Phase 9)                        #
    # ---------------------------------------------------------------------- #
    def get_models_analytics(self, time_range: str = "all") -> dict[str, Any]:
        """Retrieve per-model cost/usage and routing strategy distribution."""
        start_time = TimeRangeFilter.resolve_start_time(time_range)
        models = self._repo.get_model_breakdown(start_time=start_time)
        strategies = self._repo.get_routing_strategy_breakdown(start_time=start_time)
        return {
            "time_range": time_range,
            "models": models,
            "routing_strategies": strategies,
        }
    def get_history(
        self,
        limit: int = 50,
        offset: int = 0,
        provider: str | None = None,
        status: str | None = None,
        time_range: str = "all",
    ) -> dict[str, Any]:
        """Fetch paginated, filtered historical request logs."""
        start_time = TimeRangeFilter.resolve_start_time(time_range)
        records, total_count = self._repo.get_records(
            limit=limit,
            offset=offset,
            provider=provider,
            status=status,
            start_time=start_time,
        )
        return {
            "total": total_count,
            "limit": limit,
            "offset": offset,
            "records": records,
        }
