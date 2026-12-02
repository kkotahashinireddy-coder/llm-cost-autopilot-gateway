"""
Comprehensive unit and integration tests for Phase 4:
  - UsageRepository (SQLite persistence, queries, privacy schema)
  - AnalyticsService (summary, providers, complexity, savings, budget monitoring)
  - GatewayOrchestrator usage tracking integration
  - FastAPI Analytics Endpoints (/analytics/*) & Dashboard (/dashboard)
"""
from __future__ import annotations

import sqlite3
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import status
from fastapi.testclient import TestClient

from app.analytics.service import AnalyticsService, BudgetStatus, TimeRangeFilter
from app.core.config import Settings, get_settings
from app.main import app
from app.providers.base import ProviderResponse
from app.providers.gemini import GeminiTimeoutError
from app.providers.openai import OpenAIAPIError
from app.routing.gateway import AllProvidersFailedError, GatewayOrchestrator
from app.storage.database import UsageRecord, UsageRepository


def _make_settings(db_path: str, **overrides: Any) -> Settings:
    """Create isolated Settings for analytics and gateway tests."""
    defaults: dict[str, Any] = {
        "gemini_api_key": "test-gemini-secret-key",
        "gemini_model": "gemini-3.5-flash",
        "openai_api_key": "test-openai-secret-key",
        "openai_model": "gpt-4o-mini",
        "environment": "testing",
        "database_path": db_path,
        "daily_budget_usd": 5.0,
        "monthly_budget_usd": 100.0,
        "budget_warning_threshold": 0.75,
        "budget_critical_threshold": 0.90,
        "baseline_model": "gpt-4o",
        "baseline_provider": "openai",
    }
    defaults.update(overrides)
    return Settings(**defaults)


def _make_record(
    *,
    request_id: str | None = None,
    timestamp: str | None = None,
    prompt_tokens: int = 100,
    candidate_tokens: int = 200,
    estimated_input_cost: float = 0.000008,
    estimated_output_cost: float = 0.000060,
    estimated_total_cost: float = 0.000068,
    latency_ms: float = 150.0,
    complexity_level: str = "SIMPLE",
    complexity_score: float = 0.15,
    selected_provider: str = "gemini",
    selected_model: str = "gemini-3.5-flash",
    final_provider: str = "gemini",
    final_model: str = "gemini-3.5-flash",
    fallback_used: bool = False,
    fallback_reason: str | None = None,
    status: str = "success",
    error_category: str | None = None,
) -> UsageRecord:
    return UsageRecord(
        request_id=request_id or str(uuid.uuid4()),
        timestamp=timestamp or datetime.now(UTC).isoformat(),
        prompt_tokens=prompt_tokens,
        candidate_tokens=candidate_tokens,
        total_tokens=prompt_tokens + candidate_tokens,
        estimated_input_cost=estimated_input_cost,
        estimated_output_cost=estimated_output_cost,
        estimated_total_cost=estimated_total_cost,
        latency_ms=latency_ms,
        complexity_level=complexity_level,
        complexity_score=complexity_score,
        selected_provider=selected_provider,
        selected_model=selected_model,
        final_provider=final_provider,
        final_model=final_model,
        fallback_used=fallback_used,
        fallback_reason=fallback_reason,
        status=status,
        error_category=error_category,
    )


@pytest.fixture()
def isolated_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Configure an isolated SQLite DB via environment and clear cached settings."""
    db_file = tmp_path / "test_gateway.db"
    monkeypatch.setenv("DATABASE_PATH", str(db_file))
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-secret-key")
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-secret-key")
    get_settings.cache_clear()
    yield db_file
    get_settings.cache_clear()


# =========================================================================== #
# 1. Persistent SQLite UsageRepository Tests                                  #
# =========================================================================== #
class TestUsageRepository:
    """Tests for SQLite persistence, querying, and privacy schema guarantees."""

    def test_empty_repository_returns_zero_metrics(self, tmp_path: Path) -> None:
        repo = UsageRepository(str(tmp_path / "empty.db"))

        summary = repo.get_summary_metrics()
        assert summary["total_requests"] == 0
        assert summary["successful_requests"] == 0
        assert summary["failed_requests"] == 0
        assert summary["total_tokens"] == 0
        assert summary["estimated_total_cost"] == 0.0
        assert summary["avg_latency_ms"] == 0.0
        assert summary["fallback_count"] == 0

        assert repo.get_provider_breakdown() == []
        comp = repo.get_complexity_distribution()
        assert comp["counts"] == {"SIMPLE": 0, "MEDIUM": 0, "COMPLEX": 0}
        assert comp["total_classified"] == 0
        records, total = repo.get_records()
        assert records == []
        assert total == 0

    def test_schema_contains_no_prompt_or_completion_columns(self, tmp_path: Path) -> None:
        db_file = tmp_path / "privacy.db"
        UsageRepository(str(db_file))

        with sqlite3.connect(str(db_file)) as conn:
            cols = {row[1] for row in conn.execute("PRAGMA table_info(usage_records);").fetchall()}

        assert "prompt" not in cols
        assert "prompt_text" not in cols
        assert "completion" not in cols
        assert "response_text" not in cols
        assert "api_key" not in cols
        assert {"request_id", "timestamp", "prompt_tokens", "candidate_tokens", "estimated_total_cost"}.issubset(cols)

    def test_record_and_query_with_filters_and_pagination(self, tmp_path: Path) -> None:
        repo = UsageRepository(str(tmp_path / "records.db"))
        now = datetime.now(UTC)

        r1 = _make_record(
            request_id="req-1",
            timestamp=(now - timedelta(hours=2)).isoformat(),
            final_provider="gemini",
            selected_provider="gemini",
            complexity_level="SIMPLE",
            status="success",
            estimated_total_cost=0.0001,
        )
        r2 = _make_record(
            request_id="req-2",
            timestamp=(now - timedelta(hours=1)).isoformat(),
            selected_provider="gemini",
            final_provider="openai",
            final_model="gpt-4o-mini",
            fallback_used=True,
            fallback_reason="Primary timed out",
            complexity_level="MEDIUM",
            status="success",
            estimated_total_cost=0.0005,
        )
        r3 = _make_record(
            request_id="req-3",
            timestamp=now.isoformat(),
            selected_provider="openai",
            final_provider="openai",
            final_model="gpt-4o",
            complexity_level="COMPLEX",
            status="error",
            error_category="all_providers_failed",
            estimated_total_cost=0.0,
        )

        repo.record_usage(r1)
        repo.record_usage(r2)
        repo.record_usage(r3)

        # Pagination: newest first
        page1, total = repo.get_records(limit=2, offset=0)
        assert total == 3
        assert [r.request_id for r in page1] == ["req-3", "req-2"]

        page2, total2 = repo.get_records(limit=2, offset=2)
        assert total2 == 3
        assert [r.request_id for r in page2] == ["req-1"]

        # Filter by provider (matches final_provider or selected_provider)
        gemini_recs, gemini_total = repo.get_records(provider="gemini")
        assert gemini_total == 2
        assert {r.request_id for r in gemini_recs} == {"req-1", "req-2"}

        # Filter by status
        err_recs, err_total = repo.get_records(status="error")
        assert err_total == 1
        assert err_recs[0].request_id == "req-3"

    def test_aggregations_summary_providers_and_complexity(self, tmp_path: Path) -> None:
        repo = UsageRepository(str(tmp_path / "agg.db"))
        repo.record_usage(_make_record(final_provider="gemini", complexity_level="SIMPLE", estimated_total_cost=0.001, latency_ms=100.0, prompt_tokens=10, candidate_tokens=20))
        repo.record_usage(_make_record(final_provider="gemini", complexity_level="SIMPLE", estimated_total_cost=0.003, latency_ms=200.0, prompt_tokens=30, candidate_tokens=40))
        repo.record_usage(_make_record(final_provider="openai", complexity_level="COMPLEX", estimated_total_cost=0.006, latency_ms=300.0, fallback_used=True, status="error"))

        summary = repo.get_summary_metrics()
        assert summary["total_requests"] == 3
        assert summary["successful_requests"] == 2
        assert summary["failed_requests"] == 1
        assert summary["total_tokens"] == 30 + 70 + 300
        assert summary["estimated_total_cost"] == pytest.approx(0.01, abs=1e-6)
        assert summary["avg_latency_ms"] == pytest.approx(200.0, abs=0.1)
        assert summary["fallback_count"] == 1

        providers = {p["provider"]: p for p in repo.get_provider_breakdown()}
        assert providers["gemini"]["request_count"] == 2
        assert providers["gemini"]["success_rate_percent"] == 100.0
        assert providers["openai"]["request_count"] == 1
        assert providers["openai"]["success_rate_percent"] == 0.0

        comp = repo.get_complexity_distribution()
        assert comp["counts"] == {"SIMPLE": 2, "MEDIUM": 0, "COMPLEX": 1}
        assert comp["total_classified"] == 3
        assert comp["percentages"]["SIMPLE"] == pytest.approx(66.7, abs=0.1)
        assert comp["percentages"]["COMPLEX"] == pytest.approx(33.3, abs=0.1)

    def test_get_records_supports_more_than_200_records(self, tmp_path: Path) -> None:
        repo = UsageRepository(str(tmp_path / "bulk.db"))
        for i in range(210):
            repo.record_usage(_make_record(request_id=f"req-{i}"))

        records, total = repo.get_records(limit=10000)
        assert total == 210
        assert len(records) == 210


# =========================================================================== #
# 2. AnalyticsService: Savings, Time Ranges & Budget Monitoring Tests         #
# =========================================================================== #
class TestAnalyticsService:
    """Tests for savings calculations, time-range filtering, and budget alerts."""

    def test_time_range_filter_resolution(self) -> None:
        assert TimeRangeFilter.resolve_start_time("all") is None
        today_iso = TimeRangeFilter.resolve_start_time("today")
        seven_iso = TimeRangeFilter.resolve_start_time("7d")
        thirty_iso = TimeRangeFilter.resolve_start_time("30d")
        assert today_iso is not None and "T00:00:00" in today_iso
        assert seven_iso is not None and thirty_iso is not None
        assert datetime.fromisoformat(thirty_iso) < datetime.fromisoformat(seven_iso)

    def test_savings_empty_database(self, tmp_path: Path) -> None:
        db_file = str(tmp_path / "savings_empty.db")
        service = AnalyticsService(UsageRepository(db_file), _make_settings(db_file))
        savings = service.get_savings()
        assert savings["requests_analyzed"] == 0
        assert savings["savings_amount"] == 0.0
        assert savings["savings_percentage"] == 0.0
        assert savings["is_estimate"] is True
        assert savings["baseline_model"] == "gpt-4o"

    def test_savings_positive_when_routed_to_cheaper_model(self, tmp_path: Path) -> None:
        db_file = str(tmp_path / "savings_pos.db")
        repo = UsageRepository(db_file)
        # 10,000 prompt + 10,000 completion tokens on gemini-3.5-flash:
        # Gemini Flash cost: (10k * 0.075 + 10k * 0.30) / 1M = 0.00375 USD
        # Baseline gpt-4o cost: (10k * 2.50 + 10k * 10.00) / 1M = 0.125 USD
        repo.record_usage(
            _make_record(
                prompt_tokens=10_000,
                candidate_tokens=10_000,
                estimated_input_cost=0.00075,
                estimated_output_cost=0.003,
                estimated_total_cost=0.00375,
                final_model="gemini-3.5-flash",
            )
        )
        service = AnalyticsService(repo, _make_settings(db_file, baseline_model="gpt-4o"))
        savings = service.get_savings()

        assert savings["requests_analyzed"] == 1
        assert savings["actual_routed_cost"] == pytest.approx(0.00375, abs=1e-6)
        assert savings["baseline_cost"] == pytest.approx(0.125, abs=1e-6)
        assert savings["savings_amount"] == pytest.approx(0.12125, abs=1e-6)
        assert savings["savings_percentage"] == pytest.approx(97.0, abs=0.1)
        assert savings["routed_to_lower_cost_count"] == 1
        assert savings["routed_to_capable_tier_count"] == 0

    def test_savings_zero_when_routed_to_baseline_model(self, tmp_path: Path) -> None:
        db_file = str(tmp_path / "savings_same.db")
        repo = UsageRepository(db_file)
        repo.record_usage(
            _make_record(
                prompt_tokens=10_000,
                candidate_tokens=10_000,
                estimated_input_cost=0.025,
                estimated_output_cost=0.10,
                estimated_total_cost=0.125,
                final_provider="openai",
                final_model="gpt-4o",
            )
        )
        service = AnalyticsService(repo, _make_settings(db_file, baseline_model="gpt-4o"))
        savings = service.get_savings()
        assert savings["savings_amount"] == 0.0
        assert savings["savings_percentage"] == 0.0
        assert savings["routed_to_capable_tier_count"] == 1

    @pytest.mark.parametrize(
        ("daily_spent", "expected_status"),
        [
            (1.0, BudgetStatus.NORMAL.value),    # 10% of $10
            (7.5, BudgetStatus.WARNING.value),   # 75% of $10
            (9.0, BudgetStatus.CRITICAL.value),  # 90% of $10
            (10.5, BudgetStatus.EXCEEDED.value), # 105% of $10
        ],
    )
    def test_budget_thresholds(
        self, tmp_path: Path, daily_spent: float, expected_status: str
    ) -> None:
        db_file = str(tmp_path / f"budget_{expected_status}.db")
        repo = UsageRepository(db_file)
        repo.record_usage(_make_record(estimated_total_cost=daily_spent, status="success"))
        # Error records should not count against budget spend
        repo.record_usage(_make_record(estimated_total_cost=50.0, status="error"))

        settings = _make_settings(db_file, daily_budget_usd=10.0, monthly_budget_usd=100.0)
        budget = AnalyticsService(repo, settings).get_budget_status()

        assert budget["status"] == expected_status
        assert budget["daily"]["spent_usd"] == pytest.approx(daily_spent, abs=1e-6)
        assert budget["daily"]["remaining_usd"] == pytest.approx(max(0.0, 10.0 - daily_spent), abs=1e-6)


# =========================================================================== #
# 3. Gateway Usage Tracking Integration Tests                                 #
# =========================================================================== #
class TestGatewayUsageTracking:
    """Verify GatewayOrchestrator writes privacy-safe UsageRecords into SQLite."""

    @pytest.mark.asyncio
    async def test_gateway_records_successful_execution(self, tmp_path: Path) -> None:
        db_file = str(tmp_path / "gw_track.db")
        settings = _make_settings(db_file)
        repo = UsageRepository(db_file)
        orchestrator = GatewayOrchestrator(settings=settings, repository=repo)

        secret_prompt = "SECRET_PROMPT_SHOULD_NOT_BE_STORED What is 2+2?"
        secret_reply = "SECRET_REPLY_SHOULD_NOT_BE_STORED 4"

        fake_resp = ProviderResponse(
            text=secret_reply,
            model="gemini-3.5-flash",
            provider="gemini",
            prompt_token_count=12,
            candidates_token_count=8,
            total_token_count=20,
        )

        with patch.object(orchestrator, "_get_provider") as mock_get_provider:
            mock_provider = AsyncMock()
            mock_provider.generate = AsyncMock(return_value=fake_resp)
            mock_get_provider.return_value.__aenter__ = AsyncMock(return_value=mock_provider)
            mock_get_provider.return_value.__aexit__ = AsyncMock(return_value=False)

            result = await orchestrator.execute(secret_prompt)

        assert result.request_id
        records, total = repo.get_records()
        assert total == 1
        rec = records[0]
        assert rec.request_id == result.request_id
        assert rec.status == "success"
        assert rec.prompt_tokens == 12
        assert rec.candidate_tokens == 8
        assert rec.total_tokens == 20
        assert rec.final_provider == "gemini"
        assert rec.final_model == "gemini-3.5-flash"
        # Verify pre-call estimate and post-call actual cost are stored separately
        assert result.actual_cost is not None
        assert rec.estimated_total_cost == result.estimated_cost.estimated_total_cost
        assert rec.actual_total_cost == result.actual_cost.estimated_total_cost
        assert rec.actual_input_cost == result.actual_cost.estimated_input_cost
        assert rec.actual_output_cost == result.actual_cost.estimated_output_cost
        assert rec.cost_basis == "actual_tokens"
        assert rec.pricing_provider == "gemini"
        assert rec.pricing_model == "gemini-3.5-flash"

        # Verify privacy: neither prompt text, completion text, nor API keys appear anywhere in DB file
        raw_db = Path(db_file).read_bytes()
        assert b"SECRET_PROMPT_SHOULD_NOT_BE_STORED" not in raw_db
        assert b"SECRET_REPLY_SHOULD_NOT_BE_STORED" not in raw_db
        assert b"test-gemini-secret-key" not in raw_db
        assert b"test-openai-secret-key" not in raw_db

    @pytest.mark.asyncio
    async def test_gateway_records_fallback_and_failure(self, tmp_path: Path) -> None:
        db_file = str(tmp_path / "gw_fallback.db")
        settings = _make_settings(db_file)
        repo = UsageRepository(db_file)
        orchestrator = GatewayOrchestrator(settings=settings, repository=repo)

        primary_err = AsyncMock()
        primary_err.generate = AsyncMock(side_effect=GeminiTimeoutError("Timed out"))

        fallback_ok = AsyncMock()
        fallback_ok.generate = AsyncMock(
            return_value=ProviderResponse(
                text="Fallback reply",
                model="gpt-4o-mini",
                provider="openai",
                prompt_token_count=10,
                candidates_token_count=10,
                total_token_count=20,
            )
        )

        def mock_factory(name: str) -> MagicMock:
            cm = MagicMock()
            cm.__aenter__ = AsyncMock(return_value=primary_err if name == "gemini" else fallback_ok)
            cm.__aexit__ = AsyncMock(return_value=False)
            return cm

        with patch.object(orchestrator, "_get_provider", side_effect=mock_factory):
            res = await orchestrator.execute("Hello world")

        assert res.fallback_used is True
        records, total = repo.get_records()
        assert total == 1
        assert records[0].fallback_used is True
        assert records[0].selected_provider == "gemini"
        assert records[0].final_provider == "openai"
        assert records[0].final_model == "gpt-4o-mini"

        # Now fail both providers and verify error record is logged
        fallback_fail = AsyncMock()
        fallback_fail.generate = AsyncMock(side_effect=OpenAIAPIError("Down", status_code=503))

        def fail_factory(name: str) -> MagicMock:
            cm = MagicMock()
            cm.__aenter__ = AsyncMock(return_value=primary_err if name == "gemini" else fallback_fail)
            cm.__aexit__ = AsyncMock(return_value=False)
            return cm

        with patch.object(orchestrator, "_get_provider", side_effect=fail_factory), pytest.raises(
            AllProvidersFailedError
        ):
            await orchestrator.execute("Hello again")

        err_records, err_total = repo.get_records(status="error")
        assert err_total == 1
        assert err_records[0].error_category == "all_providers_failed"

    @pytest.mark.asyncio
    async def test_schema_migration_for_existing_legacy_database(self, tmp_path: Path) -> None:
        """Verify automatic ALTER TABLE migration when an older schema database exists."""
        db_file = str(tmp_path / "legacy.db")
        # Create legacy table without the 6 new actual cost columns
        import sqlite3
        with sqlite3.connect(db_file) as conn:
            conn.execute(
                """
                CREATE TABLE usage_records (
                    request_id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    prompt_tokens INTEGER NOT NULL,
                    candidate_tokens INTEGER NOT NULL,
                    total_tokens INTEGER NOT NULL,
                    estimated_input_cost REAL NOT NULL,
                    estimated_output_cost REAL NOT NULL,
                    estimated_total_cost REAL NOT NULL,
                    latency_ms REAL NOT NULL,
                    complexity_level TEXT NOT NULL,
                    complexity_score REAL NOT NULL,
                    selected_provider TEXT NOT NULL,
                    selected_model TEXT NOT NULL,
                    final_provider TEXT NOT NULL,
                    final_model TEXT NOT NULL,
                    fallback_used INTEGER NOT NULL,
                    fallback_reason TEXT,
                    status TEXT NOT NULL,
                    error_category TEXT,
                    currency TEXT NOT NULL DEFAULT 'USD'
                );
                """
            )
            conn.commit()

        # Instantiating UsageRepository triggers _ensure_tables with ALTER TABLE migration
        repo = UsageRepository(db_file)
        # Check that table now has the new columns
        with sqlite3.connect(db_file) as conn:
            conn.row_factory = sqlite3.Row
            cur = conn.execute("PRAGMA table_info(usage_records);")
            col_names = {row["name"] for row in cur.fetchall()}

        for col in [
            "actual_input_cost",
            "actual_output_cost",
            "actual_total_cost",
            "cost_basis",
            "pricing_provider",
            "pricing_model",
        ]:
            assert col in col_names

        # Verify a record can be recorded and read with new fields
        rec = UsageRecord(
            request_id="migrated-req-1",
            timestamp=datetime.now(UTC).isoformat(),
            prompt_tokens=10,
            candidate_tokens=15,
            total_tokens=25,
            estimated_input_cost=0.000003,
            estimated_output_cost=0.000015,
            estimated_total_cost=0.000018,
            actual_input_cost=0.000003,
            actual_output_cost=0.000015,
            actual_total_cost=0.000018,
            cost_basis="actual_tokens",
            pricing_provider="gemini",
            pricing_model="gemini-3.5-flash",
            latency_ms=120.0,
            complexity_level="SIMPLE",
            complexity_score=0.1,
            selected_provider="gemini",
            selected_model="gemini-3.5-flash",
            final_provider="gemini",
            final_model="gemini-3.5-flash",
            fallback_used=False,
            status="success",
        )
        repo.record_usage(rec)
        fetched, count = repo.get_records()
        assert count == 1
        assert fetched[0].actual_total_cost == 0.000018
        assert fetched[0].cost_basis == "actual_tokens"

    @pytest.mark.asyncio
    async def test_token_accounting_preserves_reasoning_and_cached_metadata(self, tmp_path: Path) -> None:
        """Verify that provider-reported total_tokens is preserved when prompt + candidates != total."""
        db_file = str(tmp_path / "tokens_test.db")
        settings = _make_settings(db_file)
        repo = UsageRepository(db_file)
        orchestrator = GatewayOrchestrator(settings=settings, repository=repo)

        # Gemini 2.5/3.x response where reasoning/thoughts tokens cause prompt + candidate != total
        # e.g., prompt=10, candidates=15, thoughts=20 => total=45
        fake_resp = ProviderResponse(
            text="Reasoned answer",
            model="gemini-3.5-flash",
            provider="gemini",
            prompt_token_count=10,
            candidates_token_count=15,
            total_token_count=45,  # 10 + 15 != 45
        )

        with patch.object(orchestrator, "_get_provider") as mock_get_provider:
            mock_provider = AsyncMock()
            mock_provider.generate = AsyncMock(return_value=fake_resp)
            mock_get_provider.return_value.__aenter__ = AsyncMock(return_value=mock_provider)
            mock_get_provider.return_value.__aexit__ = AsyncMock(return_value=False)

            result = await orchestrator.execute("Explain quantum logic")

        assert result.prompt_tokens == 10
        assert result.candidate_tokens == 15
        assert result.total_tokens == 45  # Accurately preserved, not fabricated to 25

        records, _ = repo.get_records()
        assert records[0].prompt_tokens == 10
        assert records[0].candidate_tokens == 15
        assert records[0].total_tokens == 45


# =========================================================================== #
# 4. Analytics API Endpoints & Dashboard Integration Tests                    #
# =========================================================================== #
class TestAnalyticsAndDashboardEndpoints:
    """End-to-end HTTP tests for /analytics/* and /dashboard."""

    def test_empty_analytics_endpoints_return_200(self, isolated_db: Path) -> None:  # noqa: ARG002
        client = TestClient(app)

        summary = client.get("/analytics/summary")
        assert summary.status_code == status.HTTP_200_OK
        assert summary.json()["total_requests"] == 0

        providers = client.get("/analytics/providers")
        assert providers.status_code == status.HTTP_200_OK
        assert providers.json()["providers"] == []

        complexity = client.get("/analytics/complexity")
        assert complexity.status_code == status.HTTP_200_OK
        assert complexity.json()["total_classified"] == 0

        savings = client.get("/analytics/savings")
        assert savings.status_code == status.HTTP_200_OK
        assert savings.json()["requests_analyzed"] == 0

        budget = client.get("/analytics/budget")
        assert budget.status_code == status.HTTP_200_OK
        assert budget.json()["status"] == "NORMAL"

        history = client.get("/analytics/history")
        assert history.status_code == status.HTTP_200_OK
        assert history.json()["total"] == 0
        assert history.json()["records"] == []

    def test_end_to_end_routing_generate_updates_analytics(self, isolated_db: Path) -> None:  # noqa: ARG002
        client = TestClient(app)

        fake_resp = ProviderResponse(
            text="API stands for Application Programming Interface.",
            model="gemini-3.5-flash",
            provider="gemini",
            prompt_token_count=25,
            candidates_token_count=35,
            total_token_count=60,
        )

        with patch("app.routing.gateway.GeminiProvider") as MockGemini:
            instance = AsyncMock()
            instance.generate = AsyncMock(return_value=fake_resp)
            MockGemini.return_value.__aenter__ = AsyncMock(return_value=instance)
            MockGemini.return_value.__aexit__ = AsyncMock(return_value=False)

            gen_resp = client.post(
                "/routing/generate",
                json={"prompt": "What is an API? Explain in one simple sentence."},
            )

        assert gen_resp.status_code == status.HTTP_200_OK
        gen_data = gen_resp.json()
        assert gen_data["request_id"]

        # Verify summary reflects the request
        summary = client.get("/analytics/summary?time_range=today").json()
        assert summary["total_requests"] == 1
        assert summary["successful_requests"] == 1
        assert summary["total_tokens"] == 60
        assert summary["estimated_total_cost"] > 0

        # Verify providers breakdown
        providers = client.get("/analytics/providers").json()["providers"]
        assert len(providers) == 1
        assert providers[0]["provider"] == "gemini"
        assert providers[0]["success_rate_percent"] == 100.0

        # Verify complexity breakdown
        comp = client.get("/analytics/complexity").json()
        assert comp["counts"]["SIMPLE"] == 1
        assert comp["percentages"]["SIMPLE"] == 100.0

        # Verify savings against gpt-4o baseline
        savings = client.get("/analytics/savings?baseline_model=gpt-4o").json()
        assert savings["requests_analyzed"] == 1
        assert savings["baseline_cost"] > savings["actual_routed_cost"]
        assert savings["savings_amount"] > 0
        assert savings["savings_percentage"] > 90.0

        # Verify history endpoint returns the record (converted from dataclass cleanly)
        history = client.get("/analytics/history?provider=gemini&status=success").json()
        assert history["total"] == 1
        assert history["records"][0]["request_id"] == gen_data["request_id"]
        assert history["records"][0]["total_tokens"] == 60

        # Verify budget tracking updated
        budget = client.get("/analytics/budget").json()
        assert budget["status"] == "NORMAL"
        assert budget["daily"]["spent_usd"] > 0

    def test_history_query_validation(self, isolated_db: Path) -> None:  # noqa: ARG002
        client = TestClient(app)
        assert client.get("/analytics/history?limit=500").status_code == status.HTTP_422_UNPROCESSABLE_ENTITY
        assert client.get("/analytics/history?status=invalid").status_code == status.HTTP_422_UNPROCESSABLE_ENTITY

    def test_dashboard_serves_interactive_html(self, isolated_db: Path) -> None:  # noqa: ARG002
        client = TestClient(app)
        response = client.get("/dashboard")
        assert response.status_code == status.HTTP_200_OK
        assert "text/html" in response.headers["content-type"]

        html = response.text
        assert "LLM Cost Autopilot Gateway" in html
        assert "/analytics/summary" in html
        assert "/analytics/providers" in html
        assert "/analytics/complexity" in html
        assert "/analytics/savings" in html
        assert "/analytics/budget" in html
        assert "/analytics/history" in html
        assert "providerChart" in html
        assert "complexityChart" in html

    def test_all_expected_routes_registered_and_exposed_in_openapi(self, isolated_db: Path) -> None:  # noqa: ARG002
        """Regression test verifying Phase 1-4 routes are all registered in app and OpenAPI."""
        expected_routes = {
            ("/", "GET"),
            ("/health", "GET"),
            ("/providers/gemini/generate", "POST"),
            ("/providers/openai/generate", "POST"),
            ("/routing/analyze", "POST"),
            ("/routing/generate", "POST"),
            ("/analytics/summary", "GET"),
            ("/analytics/providers", "GET"),
            ("/analytics/complexity", "GET"),
            ("/analytics/savings", "GET"),
            ("/analytics/budget", "GET"),
            ("/analytics/history", "GET"),
            ("/dashboard", "GET"),
        }

        registered = {
            (route.path, method)
            for route in app.routes
            for method in (getattr(route, "methods", None) or set())
        }
        assert expected_routes.issubset(registered)

        client = TestClient(app)
        openapi_paths = client.get("/openapi.json").json()["paths"]
        for path, method in expected_routes:
            assert path in openapi_paths, f"Missing {path} from /openapi.json"
            assert method.lower() in openapi_paths[path], f"Missing {method} {path} from /openapi.json"

        docs_resp = client.get("/docs")
        assert docs_resp.status_code == status.HTTP_200_OK
        assert "SwaggerUIBundle" in docs_resp.text

    def test_time_range_filtering_excludes_old_records(self, isolated_db: Path) -> None:
        """Verify today, 7d, 30d, and all filters accurately partition historical records."""
        repo = UsageRepository(str(isolated_db))
        now = datetime.now(UTC)

        repo.record_usage(_make_record(request_id="today-rec", timestamp=now.isoformat(), estimated_total_cost=0.01))
        repo.record_usage(_make_record(request_id="3d-rec", timestamp=(now - timedelta(days=3)).isoformat(), estimated_total_cost=0.02))
        repo.record_usage(_make_record(request_id="15d-rec", timestamp=(now - timedelta(days=15)).isoformat(), estimated_total_cost=0.03))
        repo.record_usage(_make_record(request_id="45d-rec", timestamp=(now - timedelta(days=45)).isoformat(), estimated_total_cost=0.04))

        client = TestClient(app)
        assert client.get("/analytics/summary?time_range=today").json()["total_requests"] == 1
        assert client.get("/analytics/summary?time_range=7d").json()["total_requests"] == 2
        assert client.get("/analytics/summary?time_range=30d").json()["total_requests"] == 3
        assert client.get("/analytics/summary?time_range=all").json()["total_requests"] == 4

        hist_7d = client.get("/analytics/history?time_range=7d").json()
        assert hist_7d["total"] == 2
        assert {r["request_id"] for r in hist_7d["records"]} == {"today-rec", "3d-rec"}

    def test_monthly_budget_threshold_triggers_alert(self, tmp_path: Path) -> None:
        """Monthly spend crossing threshold escalates status even if daily spend is low."""
        db_file = str(tmp_path / "monthly_budget.db")
        repo = UsageRepository(db_file)
        now = datetime.now(UTC)
        # Ensure earlier-this-month record stays inside the current UTC month (or use today if day==1)
        earlier_day = now.replace(day=1, hour=0, minute=5, second=0, microsecond=0)
        repo.record_usage(_make_record(timestamp=earlier_day.isoformat(), estimated_total_cost=8.0, status="success"))

        settings = _make_settings(db_file, daily_budget_usd=50.0, monthly_budget_usd=10.0)
        budget = AnalyticsService(repo, settings).get_budget_status()

        assert budget["status"] == BudgetStatus.WARNING.value
        assert budget["monthly"]["spent_usd"] == pytest.approx(8.0, abs=1e-6)
        assert budget["monthly"]["percentage_used"] == pytest.approx(80.0, abs=0.1)

    def test_end_to_end_multi_provider_fallback_and_failure_analytics(
        self, isolated_db: Path, monkeypatch: pytest.MonkeyPatch  # noqa: ARG002
    ) -> None:
        """Trace prompt -> heuristic routing -> provider/fallback/error -> all analytics endpoints."""
        # Preserve Phase 4 deterministic heuristic routing behavior for this regression test
        monkeypatch.setenv("ML_ROUTING_ENABLED", "false")
        get_settings.cache_clear()
        client = TestClient(app)

        gemini_ok = ProviderResponse(
            text="Simple answer",
            model="gemini-3.5-flash",
            provider="gemini",
            prompt_token_count=10,
            candidates_token_count=20,
            total_token_count=30,
        )
        openai_fallback_ok = ProviderResponse(
            text="Fallback answer",
            model="gpt-4o-mini",
            provider="openai",
            prompt_token_count=20,
            candidates_token_count=40,
            total_token_count=60,
        )

        # 1. Primary Gemini succeeds (SIMPLE)
        with patch("app.routing.gateway.GeminiProvider") as MockGemini:
            g_inst = AsyncMock()
            g_inst.generate = AsyncMock(return_value=gemini_ok)
            MockGemini.return_value.__aenter__ = AsyncMock(return_value=g_inst)
            MockGemini.return_value.__aexit__ = AsyncMock(return_value=False)

            r1 = client.post("/routing/generate", json={"prompt": "What is 2 + 2?"})
        assert r1.status_code == status.HTTP_200_OK
        assert r1.json()["routing"]["fallback_used"] is False

        # 2. Primary Gemini fails -> Automatic fallback to OpenAI succeeds (COMPLEX)
        with patch("app.routing.gateway.GeminiProvider") as MockGemini, \
             patch("app.routing.gateway.OpenAIProvider") as MockOpenAI:
            g_fail = AsyncMock()
            g_fail.generate = AsyncMock(side_effect=GeminiTimeoutError("Timed out"))
            MockGemini.return_value.__aenter__ = AsyncMock(return_value=g_fail)
            MockGemini.return_value.__aexit__ = AsyncMock(return_value=False)

            o_ok = AsyncMock()
            o_ok.generate = AsyncMock(return_value=openai_fallback_ok)
            MockOpenAI.return_value.__aenter__ = AsyncMock(return_value=o_ok)
            MockOpenAI.return_value.__aexit__ = AsyncMock(return_value=False)

            r2 = client.post(
                "/routing/generate",
                json={"prompt": "Debug this algorithm step by step:\n```python\ndef f(): pass\n```"},
            )
        assert r2.status_code == status.HTTP_200_OK
        assert r2.json()["provider"] == "openai"
        assert r2.json()["routing"]["fallback_used"] is True

        # 3. Both providers fail -> 502 and failure recorded
        with patch("app.routing.gateway.GeminiProvider") as MockGemini, \
             patch("app.routing.gateway.OpenAIProvider") as MockOpenAI:
            g_fail = AsyncMock()
            g_fail.generate = AsyncMock(side_effect=GeminiTimeoutError("Timed out"))
            MockGemini.return_value.__aenter__ = AsyncMock(return_value=g_fail)
            MockGemini.return_value.__aexit__ = AsyncMock(return_value=False)

            o_fail = AsyncMock()
            o_fail.generate = AsyncMock(side_effect=OpenAIAPIError("Down", status_code=503))
            MockOpenAI.return_value.__aenter__ = AsyncMock(return_value=o_fail)
            MockOpenAI.return_value.__aexit__ = AsyncMock(return_value=False)

            r3 = client.post("/routing/generate", json={"prompt": "Compare Python and Go."})
        assert r3.status_code == status.HTTP_502_BAD_GATEWAY

        # Verify all analytics endpoints reflect the 3 executions
        summary = client.get("/analytics/summary").json()
        assert summary["total_requests"] == 3
        assert summary["successful_requests"] == 2
        assert summary["failed_requests"] == 1
        assert summary["fallback_count"] == 2  # 1 successful fallback + 1 failed fallback attempt
        assert summary["total_tokens"] > 90
        assert summary["avg_latency_ms"] >= 0

        providers = {p["provider"]: p for p in client.get("/analytics/providers").json()["providers"]}
        assert providers["gemini"]["request_count"] == 1
        assert providers["gemini"]["success_count"] == 1
        assert providers["openai"]["request_count"] == 2
        assert providers["openai"]["success_count"] == 1

        comp = client.get("/analytics/complexity").json()
        assert comp["counts"]["SIMPLE"] == 1
        assert comp["counts"]["COMPLEX"] == 1
        assert comp["counts"]["MEDIUM"] == 1

        savings = client.get("/analytics/savings").json()
        assert savings["requests_analyzed"] == 2
        assert savings["savings_amount"] > 0

        budget = client.get("/analytics/budget").json()
        assert budget["daily"]["spent_usd"] == pytest.approx(summary["estimated_total_cost"], abs=1e-6)


# =========================================================================== #
# 5. Token Accounting, Backfill, and Model Pricing Tests                      #
# =========================================================================== #
class TestTokenAccountingAndPricingEnhancements:
    """Verify reasoning token accounting, legacy database backfill, and rate card updates."""

    def test_gemini_2_0_flash_in_pricing_table(self) -> None:
        from decimal import Decimal

        from app.routing.cost_estimator import MODEL_PRICING_TABLE

        assert "gemini-2.0-flash" in MODEL_PRICING_TABLE
        pricing = MODEL_PRICING_TABLE["gemini-2.0-flash"]
        assert pricing.input_cost_per_million == Decimal("0.075")
        assert pricing.output_cost_per_million == Decimal("0.30")

    def test_legacy_database_backfill_populates_actual_costs(self, tmp_path: Path) -> None:
        """Verify automatic idempotent backfill for legacy success records."""
        import sqlite3
        db_file = str(tmp_path / "legacy_backfill.db")

        with sqlite3.connect(db_file) as conn:
            conn.execute(
                """
                CREATE TABLE usage_records (
                    request_id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    prompt_tokens INTEGER NOT NULL,
                    candidate_tokens INTEGER NOT NULL,
                    total_tokens INTEGER NOT NULL,
                    estimated_input_cost REAL NOT NULL,
                    estimated_output_cost REAL NOT NULL,
                    estimated_total_cost REAL NOT NULL,
                    latency_ms REAL NOT NULL,
                    complexity_level TEXT NOT NULL,
                    complexity_score REAL NOT NULL,
                    selected_provider TEXT NOT NULL,
                    selected_model TEXT NOT NULL,
                    final_provider TEXT NOT NULL,
                    final_model TEXT NOT NULL,
                    fallback_used INTEGER NOT NULL,
                    fallback_reason TEXT,
                    status TEXT NOT NULL,
                    error_category TEXT,
                    currency TEXT NOT NULL DEFAULT 'USD'
                );
                """
            )
            # Insert a legacy success record with prompt_tokens=9, candidate_tokens=7
            conn.execute(
                """
                INSERT INTO usage_records (
                    request_id, timestamp, prompt_tokens, candidate_tokens, total_tokens,
                    estimated_input_cost, estimated_output_cost, estimated_total_cost,
                    latency_ms, complexity_level, complexity_score, selected_provider,
                    selected_model, final_provider, final_model, fallback_used,
                    fallback_reason, status, error_category, currency
                ) VALUES (
                    'legacy-1', '2026-11-27T16:24:19Z', 9, 7, 105,
                    0.000001, 0.000002, 0.000003,
                    200.0, 'SIMPLE', 0.15, 'gemini',
                    'gemini-3.5-flash', 'gemini', 'gemini-3.5-flash', 0,
                    NULL, 'success', NULL, 'USD'
                );
                """
            )
            conn.commit()

        # Instantiating UsageRepository runs _ensure_tables migration and backfill
        repo = UsageRepository(db_file)
        records, count = repo.get_records()
        assert count == 1
        rec = records[0]
        assert rec.actual_input_cost is not None
        assert rec.actual_input_cost == pytest.approx(0.000001, abs=1e-6)
        assert rec.actual_output_cost is not None
        assert rec.actual_output_cost == pytest.approx(0.000002, abs=1e-6)
        assert rec.actual_total_cost is not None
        assert rec.actual_total_cost == pytest.approx(0.000003, abs=1e-6)
        assert rec.cost_basis == "actual_tokens"
        assert rec.pricing_provider == "gemini"
        assert rec.pricing_model == "gemini-3.5-flash"

    @pytest.mark.asyncio
    async def test_gateway_reasoning_tokens_included_in_actual_output_cost(self, tmp_path: Path) -> None:
        """Verify thoughts_token_count (89 tokens) is captured and factored into output cost."""
        db_file = str(tmp_path / "reasoning.db")
        settings = _make_settings(db_file)
        repo = UsageRepository(db_file)
        orchestrator = GatewayOrchestrator(settings=settings, repository=repo)

        # 9 prompt tokens, 7 candidate tokens, 89 reasoning tokens -> total 105 tokens
        fake_resp = ProviderResponse(
            text="Thinking model reply",
            model="gemini-3.5-flash",
            provider="gemini",
            prompt_token_count=9,
            candidates_token_count=7,
            total_token_count=105,
            reasoning_token_count=89,
        )

        with patch.object(orchestrator, "_get_provider") as mock_get_provider:
            mock_p = AsyncMock()
            mock_p.generate = AsyncMock(return_value=fake_resp)
            mock_get_provider.return_value.__aenter__ = AsyncMock(return_value=mock_p)
            mock_get_provider.return_value.__aexit__ = AsyncMock(return_value=False)

            result = await orchestrator.execute("What is 2+2?")

        assert result.reasoning_tokens == 89
        assert result.candidate_tokens == 7
        assert result.total_tokens == 105

        records, _ = repo.get_records()
        rec = records[0]
        assert rec.reasoning_tokens == 89
        assert rec.prompt_tokens == 9
        assert rec.candidate_tokens == 7
        assert rec.total_tokens == 105
        # Billable output tokens = 7 + 89 = 96 tokens
        # Output cost = 96 * 0.30 / 1_000_000 = 0.0000288 -> 0.000029
        assert rec.actual_output_cost == pytest.approx(0.000029, abs=1e-6)

