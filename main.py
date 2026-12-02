"""
Entry point for running the application directly with:

    python main.py

Supports optional command-line overrides:

    python main.py --port 8001
    python main.py --host 127.0.0.1 --reload

For production, prefer:

    uvicorn app.main:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import argparse
import logging
import sys

import uvicorn

from app.core.config import get_settings
from app.core.logging_config import configure_logging
from app.core.server_diagnostics import get_port_conflict_diagnostic

logger = logging.getLogger(__name__)


def main() -> None:
    """Start the Uvicorn server using settings from the environment with startup diagnostics."""
    parser = argparse.ArgumentParser(description="Run LLM Cost Autopilot Gateway")
    parser.add_argument("--port", type=int, default=None, help="Override server port")
    parser.add_argument("--host", type=str, default=None, help="Override server host")
    parser.add_argument("--reload", action="store_true", default=None, help="Enable auto-reload")
    args, _ = parser.parse_known_args()

    settings = get_settings()
    host = args.host or settings.host
    port = args.port or settings.port
    reload_flag = settings.reload if args.reload is None else args.reload

    configure_logging(settings.log_level)

    in_use, pid, advice = get_port_conflict_diagnostic(host, port)
    if in_use:
        logger.error("STARTUP ERROR: Port %d is already in use!\n%s", port, advice)
        print(f"\n[ERROR] Server cannot bind to {host}:{port} — port is already in use!\n{advice}\n", file=sys.stderr)
        sys.exit(1)

    logger.info("Starting server on http://%s:%d (reload=%s)", host, port, reload_flag)
    uvicorn.run(
        "app.main:app",
        host=host,
        port=port,
        reload=reload_flag,
        log_level=settings.log_level.lower(),
    )


if __name__ == "__main__":
    main()
