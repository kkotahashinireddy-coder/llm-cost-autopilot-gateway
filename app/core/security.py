"""
Security, secret redaction, and request correlation context utilities — Phase 8.

Ensures API keys, bearer tokens, and connection credentials never appear in
application logs, exception messages, or HTTP error responses.
"""
from __future__ import annotations

import contextvars
import hmac
import re
from typing import Any

from fastapi import HTTPException, Request, status

# ContextVar holding the active HTTP request correlation ID
correlation_id_ctx: contextvars.ContextVar[str] = contextvars.ContextVar(
    "correlation_id", default="-"
)

_CORRELATION_ID_SAFE_RE = re.compile(r"^[A-Za-z0-9._\-]{1,64}$")

# Patterns matching common secret / credential formats
_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    # Google / Gemini API keys
    (re.compile(r"AIza[0-9A-Za-z\-_]{16,}"), "[REDACTED_GEMINI_KEY]"),
    # OpenAI API keys (sk-..., sk-proj-..., etc.)
    (re.compile(r"sk-(?:proj-|live-|test-)?[0-9A-Za-z\-_]{12,}"), "[REDACTED_OPENAI_KEY]"),
    # HTTP Bearer authorization headers
    (re.compile(r"(?i)(Bearer\s+)[0-9A-Za-z\-._~+/]+=*"), r"\1[REDACTED_TOKEN]"),
    # Query string api_key / key parameters
    (re.compile(r"(?i)([?&](?:api_key|key|token)=)[^&\s]+"), r"\1[REDACTED]"),
    # Password inside URLs like redis://user:secret@host or redis://:secret@host
    (re.compile(r"(://[^:/@\s]*:)[^@\s]+(@)"), r"\1[REDACTED]\2"),
)


def sanitize_correlation_id(raw_value: str | None) -> str | None:
    """Return *raw_value* if it matches safe correlation ID characters, else None."""
    if not raw_value:
        return None
    cleaned = raw_value.strip()
    if _CORRELATION_ID_SAFE_RE.match(cleaned):
        return cleaned
    return None


def redact_secrets(text: str, extra_secrets: tuple[str, ...] = ()) -> str:
    """Redact API keys, bearer tokens, and URL passwords from *text*."""
    if not text:
        return text

    redacted = text
    for secret in extra_secrets:
        if secret and len(secret) >= 4 and secret in redacted:
            redacted = redacted.replace(secret, "[REDACTED_SECRET]")

    for pattern, replacement in _SECRET_PATTERNS:
        redacted = pattern.sub(replacement, redacted)

    return redacted


def collect_configured_secrets(settings: Any) -> tuple[str, ...]:
    """Safely extract non-empty secret strings from Settings for runtime redaction."""
    secrets: list[str] = []
    for attr in ("gemini_api_key", "openai_api_key", "pipeline_admin_api_key"):
        val = getattr(settings, attr, None)
        if val is not None and hasattr(val, "get_secret_value"):
            raw = val.get_secret_value().strip()
            if raw:
                secrets.append(raw)
    return tuple(secrets)


def verify_admin_api_key(request: Request, settings: Any) -> None:
    """Enforce optional ``PIPELINE_ADMIN_API_KEY`` on administrative endpoints.

    When ``settings.pipeline_admin_api_key`` is configured and non-empty, callers
    must supply a matching ``X-Admin-Key`` or ``Authorization: Bearer <key>`` header.
    """
    admin_key = getattr(settings, "pipeline_admin_api_key", None)
    if admin_key is None or not hasattr(admin_key, "get_secret_value"):
        return
    expected = admin_key.get_secret_value().strip()
    if not expected:
        return

    provided_key = request.headers.get("x-admin-key")
    if not provided_key:
        auth_header = request.headers.get("authorization", "")
        if auth_header.lower().startswith("bearer "):
            provided_key = auth_header[7:].strip()

    if not provided_key or not hmac.compare_digest(provided_key, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={
                "error": "unauthorized",
                "message": "Valid admin API key required for this administrative operation.",
            },
        )

