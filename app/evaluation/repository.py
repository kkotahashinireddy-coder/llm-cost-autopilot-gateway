"""
SQLite persistence repository for Phase 7 evaluation runs and comparison results.
"""
from __future__ import annotations

import json
import logging
import sqlite3
import threading
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class EvaluationRepository:
    """Thread-safe SQLite repository storing evaluation runs and detailed results."""

    _init_lock = threading.Lock()

    def __init__(self, db_path: str = "gateway.db") -> None:
        self.db_path = db_path
        self._ensure_tables()

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _ensure_tables(self) -> None:
        """Create evaluation tables idempotently without modifying existing tables."""
        with self._init_lock:
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
            with self._get_connection() as conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS evaluation_runs (
                        run_id TEXT PRIMARY KEY,
                        created_at TEXT NOT NULL,
                        execution_mode TEXT NOT NULL,
                        dataset_name TEXT NOT NULL,
                        dataset_version TEXT NOT NULL,
                        sample_count INTEGER NOT NULL,
                        baseline_strategy TEXT NOT NULL,
                        strategies_json TEXT NOT NULL,
                        summary_json TEXT NOT NULL,
                        comparison_json TEXT NOT NULL,
                        details_json TEXT NOT NULL,
                        json_report_path TEXT
                    );
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS evaluation_strategy_metrics (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        run_id TEXT NOT NULL,
                        strategy TEXT NOT NULL,
                        accuracy REAL,
                        precision_macro REAL,
                        recall_macro REAL,
                        f1_macro REAL,
                        avg_latency_ms REAL NOT NULL,
                        median_latency_ms REAL NOT NULL,
                        p95_latency_ms REAL NOT NULL,
                        fallback_frequency REAL NOT NULL,
                        error_rate REAL NOT NULL,
                        estimated_total_cost_usd REAL NOT NULL,
                        actual_total_cost_usd REAL,
                        cost_savings_vs_strong_usd REAL NOT NULL,
                        cost_savings_vs_strong_pct REAL NOT NULL,
                        metrics_json TEXT NOT NULL,
                        FOREIGN KEY (run_id) REFERENCES evaluation_runs(run_id)
                    );
                    """
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_eval_runs_created_at ON evaluation_runs(created_at);"
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_eval_metrics_run_id ON evaluation_strategy_metrics(run_id);"
                )
                conn.commit()

    def save_run(self, payload: dict[str, Any]) -> None:
        """Persist an evaluation run, strategy rows, and detailed results."""
        run_id = str(payload["run_id"])
        strategy_metrics: dict[str, Any] = payload["strategies"]

        with self._get_connection() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO evaluation_runs (
                    run_id, created_at, execution_mode, dataset_name, dataset_version,
                    sample_count, baseline_strategy, strategies_json,
                    summary_json, comparison_json, details_json, json_report_path
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    run_id,
                    payload["created_at"],
                    payload["execution_mode"],
                    payload["dataset_metadata"]["name"],
                    payload["dataset_metadata"]["version"],
                    int(payload["dataset_metadata"]["total_samples"]),
                    payload["baseline_strategy"],
                    json.dumps(list(strategy_metrics.keys())),
                    json.dumps(payload["summary"]),
                    json.dumps(payload["comparison"]),
                    json.dumps(payload["details"]),
                    payload.get("json_report_path"),
                ),
            )
            conn.execute("DELETE FROM evaluation_strategy_metrics WHERE run_id = ?;", (run_id,))
            for strat_name, m in strategy_metrics.items():
                cls_m = m.get("classification") or {}
                lat_m = m["latency_ms"]
                cost_m = m["cost"]
                conn.execute(
                    """
                    INSERT INTO evaluation_strategy_metrics (
                        run_id, strategy, accuracy, precision_macro, recall_macro, f1_macro,
                        avg_latency_ms, median_latency_ms, p95_latency_ms,
                        fallback_frequency, error_rate, estimated_total_cost_usd,
                        actual_total_cost_usd, cost_savings_vs_strong_usd,
                        cost_savings_vs_strong_pct, metrics_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        run_id,
                        strat_name,
                        cls_m.get("accuracy"),
                        cls_m.get("precision_macro"),
                        cls_m.get("recall_macro"),
                        cls_m.get("f1_macro"),
                        float(lat_m["avg"]),
                        float(lat_m["median"]),
                        float(lat_m["p95"]),
                        float(m["fallback_frequency"]),
                        float(m["error_rate"]),
                        float(cost_m["estimated_total_cost_usd"]),
                        cost_m.get("actual_total_cost_usd"),
                        float(cost_m["cost_savings_vs_always_strong_usd"]),
                        float(cost_m["cost_savings_vs_always_strong_pct"]),
                        json.dumps(m),
                    ),
                )
            conn.commit()
        logger.info("EvaluationRepository: saved run_id=%s", run_id)

    def get_run(self, run_id: str | None = None) -> dict[str, Any] | None:
        """Fetch a stored evaluation run by ID, or the latest run when run_id is None."""
        with self._get_connection() as conn:
            if run_id:
                row = conn.execute(
                    "SELECT * FROM evaluation_runs WHERE run_id = ?;", (run_id,)
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT * FROM evaluation_runs ORDER BY created_at DESC LIMIT 1;"
                ).fetchone()

            if row is None:
                return None

            metric_rows = conn.execute(
                "SELECT strategy, metrics_json FROM evaluation_strategy_metrics WHERE run_id = ? ORDER BY id ASC;",
                (row["run_id"],),
            ).fetchall()

        strategies = {mr["strategy"]: json.loads(mr["metrics_json"]) for mr in metric_rows}
        return {
            "run_id": row["run_id"],
            "created_at": row["created_at"],
            "execution_mode": row["execution_mode"],
            "dataset_name": row["dataset_name"],
            "dataset_version": row["dataset_version"],
            "sample_count": row["sample_count"],
            "baseline_strategy": row["baseline_strategy"],
            "strategy_names": json.loads(row["strategies_json"]),
            "summary": json.loads(row["summary_json"]),
            "comparison": json.loads(row["comparison_json"]),
            "strategies": strategies,
            "details": json.loads(row["details_json"]),
            "json_report_path": row["json_report_path"],
        }

    def list_runs(self, limit: int = 20) -> list[dict[str, Any]]:
        """List recent evaluation runs without heavy per-sample payloads."""
        with self._get_connection() as conn:
            rows = conn.execute(
                """
                SELECT run_id, created_at, execution_mode, dataset_name, sample_count,
                       baseline_strategy, strategies_json, json_report_path
                FROM evaluation_runs
                ORDER BY created_at DESC
                LIMIT ?;
                """,
                (max(1, min(limit, 100)),),
            ).fetchall()

        return [
            {
                "run_id": r["run_id"],
                "created_at": r["created_at"],
                "execution_mode": r["execution_mode"],
                "dataset_name": r["dataset_name"],
                "sample_count": r["sample_count"],
                "baseline_strategy": r["baseline_strategy"],
                "strategies": json.loads(r["strategies_json"]),
                "json_report_path": r["json_report_path"],
            }
            for r in rows
        ]
