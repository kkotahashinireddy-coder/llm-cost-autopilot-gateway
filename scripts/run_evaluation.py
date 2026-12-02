"""
Phase 7 CLI Evaluation Runner.

Executes the comparative evaluation across all 6 routing strategies on the
independent 36-prompt evaluation dataset, stores the run in SQLite, and writes
the machine-readable JSON report to ``reports/phase_7_evaluation_results.json``.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.evaluation.evaluator import DEFAULT_JSON_REPORT_PATH, EvaluationEngine


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 7 routing evaluation.")
    parser.add_argument("--mode", choices=["offline", "live"], default="offline")
    parser.add_argument("--output", default=DEFAULT_JSON_REPORT_PATH)
    parser.add_argument("--no-persist", action="store_true")
    parser.add_argument("--shuffle", action="store_true")
    args = parser.parse_args()

    engine = EvaluationEngine()
    payload = asyncio.run(
        engine.run_evaluation(
            mode=args.mode,
            persist=not args.no_persist,
            export_json=True,
            json_report_path=args.output,
            shuffle=args.shuffle,
        )
    )
    print(json.dumps({"run_id": payload["run_id"], "comparison": payload["comparison"]}, indent=2))


if __name__ == "__main__":
    main()
