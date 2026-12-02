"""
Server startup diagnostics and port conflict detector.

Detects port conflicts, inspects occupying processes, and provides actionable,
safe instructions for resolving port collisions without blindly killing processes.
"""
from __future__ import annotations

import logging
import socket
import subprocess
import sys

logger = logging.getLogger(__name__)


def is_port_in_use(host: str, port: int) -> bool:
    """Test if a local TCP port is already open/listening.

    Attempts a socket connection with a short timeout.
    """
    test_host = "127.0.0.1" if host in ("0.0.0.0", "", "::") else host
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        result = sock.connect_ex((test_host, port))
        return result == 0


def find_process_occupying_port(port: int) -> int | None:
    """Attempt to identify the process ID (PID) listening on the specified port."""
    try:
        if sys.platform == "win32":
            output = subprocess.check_output(
                ["netstat", "-ano", "-p", "tcp"],
                text=True,
                stderr=subprocess.DEVNULL,
            )
            for line in output.splitlines():
                parts = line.strip().split()
                # Proto Local-Address Foreign-Address State PID
                if len(parts) >= 5 and parts[3].upper() == "LISTENING":
                    local_addr = parts[1]
                    if local_addr.endswith(f":{port}"):
                        return int(parts[4])
    except Exception:
        logger.debug("Failed to inspect port process with netstat", exc_info=True)
    return None


def get_port_conflict_diagnostic(host: str, port: int) -> tuple[bool, int | None, str | None]:
    """Check port availability and provide safe, beginner-friendly diagnostic advice.

    Returns:
        (in_use, pid, advice_message)
    """
    if not is_port_in_use(host, port):
        return False, None, None

    pid = find_process_occupying_port(port)
    if sys.platform == "win32":
        if pid:
            kill_hint = f"Stop-Process -Id {pid} -Force"
        else:
            kill_hint = f"Get-Process -Id (Get-NetTCPConnection -LocalPort {port}).OwningProcess | Stop-Process -Force"
    else:
        kill_hint = f"kill -9 {pid}" if pid else f"fuser -k {port}/tcp"

    pid_str = f"process PID {pid}" if pid else "another active process"
    advice = (
        f"Port {port} is already in use by {pid_str}.\n"
        f"Resolution steps:\n"
        f"  1. Terminate the blocking process:\n"
        f"       PowerShell: {kill_hint}\n"
        f"  2. Or start the gateway on an alternate port:\n"
        f"       python main.py --port {port + 1}\n"
        f"     (or set PORT={port + 1} in your .env file)"
    )
    return True, pid, advice
