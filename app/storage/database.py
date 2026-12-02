"""
Persistent SQLite database repository for usage tracking and cost history.
"""
from __future__ import annotations

import logging
import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class UsageRecord:
    """Structured record of an executed LLM request (privacy-preserving)."""

    request_id: str
    timestamp: str  # ISO-8601 UTC
    prompt_tokens: int
    candidate_tokens: int
    total_tokens: int
    estimated_input_cost: float
    estimated_output_cost: float
    estimated_total_cost: float
    latency_ms: float
    complexity_level: str
    complexity_score: float
    selected_provider: str
    selected_model: str
    final_provider: str
    final_model: str
    fallback_used: bool
    status: str  # "success" | "error"
    reasoning_tokens: int = 0
    actual_input_cost: float | None = None
    actual_output_cost: float | None = None
    actual_total_cost: float | None = None
    cost_basis: str = "estimated_tokens"
    pricing_provider: str | None = None
    pricing_model: str | None = None
    fallback_reason: str | None = None
    error_category: str | None = None
    currency: str = "USD"
    routing_strategy: str = "heuristic"
    selected_classifier: str | None = None
    heuristic_fallback_used: bool = False


class UsageRepository:
    """Thread-safe SQLite repository for usage history and cost analytics."""

    _init_lock = threading.Lock()

    def __init__(self, db_path: str = "gateway.db") -> None:
        self.db_path = db_path
        self._ensure_tables()

    def _get_connection(self) -> sqlite3.Connection:
        """Create and return an optimized SQLite connection."""
        conn = sqlite3.connect(self.db_path, timeout=15.0)
        conn.row_factory = sqlite3.Row
        # Enable WAL mode for high concurrency
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _ensure_tables(self) -> None:
        """Initialize database schema if it doesn't already exist."""
        with self._init_lock:
            # Ensure parent directories exist
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
            with self._get_connection() as conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS usage_records (
                        request_id TEXT PRIMARY KEY,
                        timestamp TEXT NOT NULL,
                        prompt_tokens INTEGER NOT NULL,
                        candidate_tokens INTEGER NOT NULL,
                        total_tokens INTEGER NOT NULL,
                        estimated_input_cost REAL NOT NULL,
                        estimated_output_cost REAL NOT NULL,
                        estimated_total_cost REAL NOT NULL,
                        actual_input_cost REAL,
                        actual_output_cost REAL,
                        actual_total_cost REAL,
                        cost_basis TEXT NOT NULL DEFAULT 'estimated_tokens',
                        pricing_provider TEXT,
                        pricing_model TEXT,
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
                        reasoning_tokens INTEGER NOT NULL DEFAULT 0,
                        error_category TEXT,
                        currency TEXT NOT NULL DEFAULT 'USD',
                        routing_strategy TEXT NOT NULL DEFAULT 'heuristic',
                        selected_classifier TEXT,
                        heuristic_fallback_used INTEGER NOT NULL DEFAULT 0
                    );
                    """
                )
                # Ensure backward-compatible migration for existing databases
                cur = conn.execute("PRAGMA table_info(usage_records);")
                existing_cols = {row["name"] for row in cur.fetchall()}
                new_columns: list[tuple[str, str]] = [
                    ("actual_input_cost", "REAL"),
                    ("actual_output_cost", "REAL"),
                    ("actual_total_cost", "REAL"),
                    ("cost_basis", "TEXT DEFAULT 'estimated_tokens'"),
                    ("pricing_provider", "TEXT"),
                    ("pricing_model", "TEXT"),
                    ("reasoning_tokens", "INTEGER DEFAULT 0"),
                    ("routing_strategy", "TEXT DEFAULT 'heuristic'"),
                    ("selected_classifier", "TEXT"),
                    ("heuristic_fallback_used", "INTEGER DEFAULT 0"),
                ]
                for col_name, col_type in new_columns:
                    if col_name not in existing_cols:
                        conn.execute(f"ALTER TABLE usage_records ADD COLUMN {col_name} {col_type};")

                # Idempotent backfill: populate actual cost for legacy success records
                try:
                    from app.routing.cost_estimator import CostEstimator

                    legacy_rows = conn.execute(
                        """
                        SELECT request_id, final_provider, final_model, prompt_tokens, candidate_tokens
                        FROM usage_records
                        WHERE status = 'success' AND actual_total_cost IS NULL AND (prompt_tokens > 0 OR candidate_tokens > 0)
                        """
                    ).fetchall()

                    for row in legacy_rows:
                        p_prov = row["final_provider"] or "gemini"
                        p_mod = row["final_model"] or "gemini-3.5-flash"
                        c_calc = CostEstimator.calculate_cost_from_tokens(
                            provider=p_prov,
                            model=p_mod,
                            input_tokens=row["prompt_tokens"],
                            output_tokens=row["candidate_tokens"],
                        )
                        conn.execute(
                            """
                            UPDATE usage_records
                            SET actual_input_cost = ?,
                                actual_output_cost = ?,
                                actual_total_cost = ?,
                                cost_basis = 'actual_tokens',
                                pricing_provider = ?,
                                pricing_model = ?
                            WHERE request_id = ?
                            """,
                            (
                                c_calc.estimated_input_cost,
                                c_calc.estimated_output_cost,
                                c_calc.estimated_total_cost,
                                p_prov,
                                p_mod,
                                row["request_id"],
                            ),
                        )
                except Exception as b_exc:
                    logger.debug("UsageRepository: backfill skipped or non-critical failure: %s", b_exc)

                conn.execute("CREATE INDEX IF NOT EXISTS idx_usage_timestamp ON usage_records(timestamp);")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_usage_provider ON usage_records(final_provider);")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_usage_status ON usage_records(status);")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_usage_complexity ON usage_records(complexity_level);")
                conn.commit()

    def record_usage(self, record: UsageRecord) -> None:
        """Persist a usage record."""
        try:
            with self._get_connection() as conn:
                conn.execute(
                    """
                    INSERT INTO usage_records (
                        request_id, timestamp, prompt_tokens, candidate_tokens, total_tokens,
                        estimated_input_cost, estimated_output_cost, estimated_total_cost,
                        actual_input_cost, actual_output_cost, actual_total_cost,
                        cost_basis, pricing_provider, pricing_model,
                        latency_ms, complexity_level, complexity_score, selected_provider,
                        selected_model, final_provider, final_model, fallback_used,
                        fallback_reason, status, error_category, currency, reasoning_tokens,
                        routing_strategy, selected_classifier, heuristic_fallback_used
                    ) VALUES (
                        ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                        ?, ?, ?
                    );
                    """,
                    (
                        record.request_id,
                        record.timestamp,
                        record.prompt_tokens,
                        record.candidate_tokens,
                        record.total_tokens,
                        record.estimated_input_cost,
                        record.estimated_output_cost,
                        record.estimated_total_cost,
                        record.actual_input_cost,
                        record.actual_output_cost,
                        record.actual_total_cost,
                        record.cost_basis,
                        record.pricing_provider,
                        record.pricing_model,
                        record.latency_ms,
                        record.complexity_level,
                        record.complexity_score,
                        record.selected_provider,
                        record.selected_model,
                        record.final_provider,
                        record.final_model,
                        1 if record.fallback_used else 0,
                        record.fallback_reason,
                        record.status,
                        record.error_category,
                        record.currency,
                        record.reasoning_tokens,
                        record.routing_strategy,
                        record.selected_classifier,
                        1 if record.heuristic_fallback_used else 0,
                    ),
                )
                conn.commit()
            logger.debug("UsageRepository: recorded request_id=%s", record.request_id)
        except Exception as exc:
            logger.error("UsageRepository: failed to save record %s: %s", record.request_id, exc)

    def get_records(
        self,
        limit: int = 50,
        offset: int = 0,
        provider: str | None = None,
        status: str | None = None,
        start_time: str | None = None,
        end_time: str | None = None,
    ) -> tuple[list[UsageRecord], int]:
        """Query paginated usage records with optional filtering."""
        query = "SELECT * FROM usage_records WHERE 1=1"
        count_query = "SELECT COUNT(*) as cnt FROM usage_records WHERE 1=1"
        params: list[Any] = []

        if provider:
            query += " AND (final_provider = ? OR selected_provider = ?)"
            count_query += " AND (final_provider = ? OR selected_provider = ?)"
            params.extend([provider.lower(), provider.lower()])

        if status:
            query += " AND status = ?"
            count_query += " AND status = ?"
            params.append(status.lower())

        if start_time:
            query += " AND timestamp >= ?"
            count_query += " AND timestamp >= ?"
            params.append(start_time)

        if end_time:
            query += " AND timestamp <= ?"
            count_query += " AND timestamp <= ?"
            params.append(end_time)

        with self._get_connection() as conn:
            # Get total matching count
            cur = conn.execute(count_query, params)
            row = cur.fetchone()
            total_count = row["cnt"] if row else 0

            # Get paginated slice (API layer validates query limit <= 200; internal callers may fetch up to 100k)
            query += " ORDER BY timestamp DESC LIMIT ? OFFSET ?"
            cur = conn.execute(query, [*params, max(1, min(limit, 100_000)), max(0, offset)])
            rows = cur.fetchall()

        records = []
        for r in rows:
            row_keys = set(r.keys())
            records.append(
                UsageRecord(
                    request_id=r["request_id"],
                    timestamp=r["timestamp"],
                    prompt_tokens=r["prompt_tokens"],
                    candidate_tokens=r["candidate_tokens"],
                    total_tokens=r["total_tokens"],
                    estimated_input_cost=r["estimated_input_cost"],
                    estimated_output_cost=r["estimated_output_cost"],
                    estimated_total_cost=r["estimated_total_cost"],
                    actual_input_cost=r["actual_input_cost"] if "actual_input_cost" in row_keys else None,
                    actual_output_cost=r["actual_output_cost"] if "actual_output_cost" in row_keys else None,
                    actual_total_cost=r["actual_total_cost"] if "actual_total_cost" in row_keys else None,
                    cost_basis=r["cost_basis"] if "cost_basis" in row_keys and r["cost_basis"] else "estimated_tokens",
                    pricing_provider=r["pricing_provider"] if "pricing_provider" in row_keys else None,
                    pricing_model=r["pricing_model"] if "pricing_model" in row_keys else None,
                    latency_ms=r["latency_ms"],
                    complexity_level=r["complexity_level"],
                    complexity_score=r["complexity_score"],
                    selected_provider=r["selected_provider"],
                    selected_model=r["selected_model"],
                    final_provider=r["final_provider"],
                    final_model=r["final_model"],
                    fallback_used=bool(r["fallback_used"]),
                    fallback_reason=r["fallback_reason"],
                    status=r["status"],
                    reasoning_tokens=r["reasoning_tokens"] if "reasoning_tokens" in row_keys and r["reasoning_tokens"] is not None else 0,
                    error_category=r["error_category"],
                    currency=r["currency"],
                    routing_strategy=(
                        r["routing_strategy"]
                        if "routing_strategy" in row_keys and r["routing_strategy"]
                        else "heuristic"
                    ),
                    selected_classifier=(
                        r["selected_classifier"] if "selected_classifier" in row_keys else None
                    ),
                    heuristic_fallback_used=(
                        bool(r["heuristic_fallback_used"])
                        if "heuristic_fallback_used" in row_keys and r["heuristic_fallback_used"] is not None
                        else False
                    ),
                )
            )
        return records, total_count

    def get_summary_metrics(self, start_time: str | None = None) -> dict[str, Any]:
        """Aggregate summary metrics across stored records."""
        query = """
            SELECT
                COUNT(*) as total_requests,
                SUM(CASE WHEN status = 'success' THEN 1 ELSE 0 END) as successful_requests,
                SUM(CASE WHEN status = 'error' THEN 1 ELSE 0 END) as failed_requests,
                COALESCE(SUM(total_tokens), 0) as total_tokens,
                COALESCE(SUM(COALESCE(actual_total_cost, estimated_total_cost)), 0.0) as estimated_total_cost,
                COALESCE(AVG(latency_ms), 0.0) as avg_latency_ms,
                COALESCE(AVG(COALESCE(actual_total_cost, estimated_total_cost)), 0.0) as avg_cost_per_request,
                SUM(CASE WHEN fallback_used = 1 THEN 1 ELSE 0 END) as fallback_count
            FROM usage_records
            WHERE 1=1
        """
        params: list[Any] = []
        if start_time:
            query += " AND timestamp >= ?"
            params.append(start_time)

        with self._get_connection() as conn:
            cur = conn.execute(query, params)
            row = cur.fetchone()

        if not row or row["total_requests"] == 0:
            return {
                "total_requests": 0,
                "successful_requests": 0,
                "failed_requests": 0,
                "total_tokens": 0,
                "estimated_total_cost": 0.0,
                "avg_latency_ms": 0.0,
                "avg_cost_per_request": 0.0,
                "fallback_count": 0,
            }

        return {
            "total_requests": row["total_requests"],
            "successful_requests": row["successful_requests"] or 0,
            "failed_requests": row["failed_requests"] or 0,
            "total_tokens": row["total_tokens"] or 0,
            "estimated_total_cost": round(row["estimated_total_cost"] or 0.0, 6),
            "avg_latency_ms": round(row["avg_latency_ms"] or 0.0, 2),
            "avg_cost_per_request": round(row["avg_cost_per_request"] or 0.0, 6),
            "fallback_count": row["fallback_count"] or 0,
        }

    def get_provider_breakdown(self, start_time: str | None = None) -> list[dict[str, Any]]:
        """Calculate per-provider aggregated statistics."""
        query = """
            SELECT
                final_provider as provider,
                COUNT(*) as request_count,
                COALESCE(SUM(CASE WHEN status = 'success' THEN 1 ELSE 0 END), 0) as success_count,
                COALESCE(SUM(total_tokens), 0) as total_tokens,
                COALESCE(SUM(COALESCE(actual_total_cost, estimated_total_cost)), 0.0) as total_cost,
                COALESCE(AVG(latency_ms), 0.0) as avg_latency_ms
            FROM usage_records
            WHERE 1=1
        """
        params: list[Any] = []
        if start_time:
            query += " AND timestamp >= ?"
            params.append(start_time)

        query += " GROUP BY final_provider ORDER BY request_count DESC"

        with self._get_connection() as conn:
            cur = conn.execute(query, params)
            rows = cur.fetchall()

        results: list[dict[str, Any]] = []
        for r in rows:
            req_cnt = r["request_count"]
            succ_cnt = r["success_count"]
            rate = round((succ_cnt / req_cnt) * 100.0, 1) if req_cnt > 0 else 0.0
            results.append(
                {
                    "provider": r["provider"],
                    "request_count": req_cnt,
                    "success_count": succ_cnt,
                    "success_rate_percent": rate,
                    "total_tokens": r["total_tokens"],
                    "total_cost": round(r["total_cost"], 6),
                    "avg_latency_ms": round(r["avg_latency_ms"], 2),
                }
            )
        return results

    def get_complexity_distribution(self, start_time: str | None = None) -> dict[str, Any]:
        """Aggregate request counts and percentages by complexity level."""
        query = """
            SELECT
                complexity_level,
                COUNT(*) as cnt
            FROM usage_records
            WHERE 1=1
        """
        params: list[Any] = []
        if start_time:
            query += " AND timestamp >= ?"
            params.append(start_time)

        query += " GROUP BY complexity_level"

        with self._get_connection() as conn:
            cur = conn.execute(query, params)
            rows = cur.fetchall()

        counts = {"SIMPLE": 0, "MEDIUM": 0, "COMPLEX": 0}
        total = 0
        for r in rows:
            lvl = r["complexity_level"].upper()
            if lvl in counts:
                counts[lvl] = r["cnt"]
                total += r["cnt"]

        percentages = {
            lvl: round((count / total) * 100.0, 1) if total > 0 else 0.0
            for lvl, count in counts.items()
        }

        return {
            "counts": counts,
            "percentages": percentages,
            "total_classified": total,
        }

    def get_spending_between(self, start_time: str, end_time: str) -> float:
        """Sum total estimated spending between two timestamps."""
        query = """
            SELECT COALESCE(SUM(COALESCE(actual_total_cost, estimated_total_cost)), 0.0) as spend
            FROM usage_records
            WHERE timestamp >= ? AND timestamp <= ? AND status = 'success'
        """
        with self._get_connection() as conn:
            cur = conn.execute(query, (start_time, end_time))
            row = cur.fetchone()
            return round(row["spend"] if row else 0.0, 6)

    def get_model_breakdown(self, start_time: str | None = None) -> list[dict[str, Any]]:
        """Aggregate request counts, tokens, latency, and cost grouped by final model."""
        query = """
            SELECT
                final_provider as provider,
                final_model as model,
                COUNT(*) as request_count,
                COALESCE(SUM(CASE WHEN status = 'success' THEN 1 ELSE 0 END), 0) as success_count,
                COALESCE(SUM(total_tokens), 0) as total_tokens,
                COALESCE(SUM(COALESCE(actual_total_cost, estimated_total_cost)), 0.0) as total_cost,
                COALESCE(AVG(latency_ms), 0.0) as avg_latency_ms
            FROM usage_records
            WHERE 1=1
        """
        params: list[Any] = []
        if start_time:
            query += " AND timestamp >= ?"
            params.append(start_time)

        query += " GROUP BY final_provider, final_model ORDER BY total_cost DESC, request_count DESC"

        with self._get_connection() as conn:
            rows = conn.execute(query, params).fetchall()

        return [
            {
                "provider": r["provider"],
                "model": r["model"],
                "request_count": r["request_count"],
                "success_count": r["success_count"],
                "total_tokens": r["total_tokens"],
                "total_cost": round(r["total_cost"], 6),
                "avg_latency_ms": round(r["avg_latency_ms"], 2),
            }
            for r in rows
        ]

    def get_routing_strategy_breakdown(
        self, start_time: str | None = None
    ) -> list[dict[str, Any]]:
        """Aggregate request counts grouped by routing_strategy."""
        query = """
            SELECT
                COALESCE(routing_strategy, 'heuristic') as routing_strategy,
                COUNT(*) as request_count,
                COALESCE(SUM(CASE WHEN heuristic_fallback_used = 1 THEN 1 ELSE 0 END), 0) as heuristic_fallback_count
            FROM usage_records
            WHERE 1=1
        """
        params: list[Any] = []
        if start_time:
            query += " AND timestamp >= ?"
            params.append(start_time)

        query += " GROUP BY COALESCE(routing_strategy, 'heuristic') ORDER BY request_count DESC"

        with self._get_connection() as conn:
            rows = conn.execute(query, params).fetchall()

        return [
            {
                "routing_strategy": r["routing_strategy"],
                "request_count": r["request_count"],
                "heuristic_fallback_count": r["heuristic_fallback_count"],
            }
            for r in rows
        ]
