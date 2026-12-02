"""
Tests for circuit-breaker health tracking, configuration diagnostics, and
port-conflict detection utilities.

All tests are fully mocked — no real API calls, no network activity.
"""
from __future__ import annotations

import socket
import time
from unittest.mock import patch

import pytest

from app.core.config import Settings
from app.core.server_diagnostics import (
    get_port_conflict_diagnostic,
    is_port_in_use,
)
from app.providers.base import ProviderErrorCategory
from app.routing.health_tracker import ProviderHealthTracker

# ---------------------------------------------------------------------------#
# Fixtures                                                                    #
# ---------------------------------------------------------------------------#


@pytest.fixture(autouse=True)
def reset_health_tracker() -> None:
    """Reset the singleton health tracker between tests for isolation."""
    ProviderHealthTracker.reset_instance()
    yield
    ProviderHealthTracker.reset_instance()


@pytest.fixture()
def tracker() -> ProviderHealthTracker:
    return ProviderHealthTracker.get_instance()


# ---------------------------------------------------------------------------#
# ProviderHealthTracker — basic availability                                  #
# ---------------------------------------------------------------------------#


class TestHealthTrackerAvailability:
    def test_new_tracker_reports_providers_as_available(self, tracker: ProviderHealthTracker) -> None:
        ok, reason = tracker.is_available("gemini")
        assert ok is True
        assert reason is None

        ok2, reason2 = tracker.is_available("openai")
        assert ok2 is True
        assert reason2 is None

    def test_unknown_provider_is_available_by_default(self, tracker: ProviderHealthTracker) -> None:
        ok, reason = tracker.is_available("some_new_provider")
        assert ok is True
        assert reason is None

    def test_record_success_keeps_provider_ready(self, tracker: ProviderHealthTracker) -> None:
        tracker.record_success("gemini")
        ok, reason = tracker.is_available("gemini")
        assert ok is True
        assert reason is None

    def test_get_status_returns_ready_for_fresh_provider(self, tracker: ProviderHealthTracker) -> None:
        status = tracker.get_status("gemini")
        assert status["status"] == "ready"
        assert status["consecutive_failures"] == 0

    def test_get_status_returns_ready_dict_for_unknown_provider(self, tracker: ProviderHealthTracker) -> None:
        status = tracker.get_status("unknown_llm")
        assert status["status"] == "ready"


# ---------------------------------------------------------------------------#
# ProviderHealthTracker — circuit breaker tripping                            #
# ---------------------------------------------------------------------------#


class TestCircuitBreakerTripping:
    def test_quota_exhausted_trips_circuit_and_blocks_requests(self, tracker: ProviderHealthTracker) -> None:
        tracker.record_failure("gemini", ProviderErrorCategory.INSUFFICIENT_QUOTA, "Quota exceeded")
        ok, reason = tracker.is_available("gemini")
        assert ok is False
        assert reason is not None
        assert "quota_exhausted" in reason

    def test_auth_error_trips_circuit_and_blocks_requests(self, tracker: ProviderHealthTracker) -> None:
        tracker.record_failure("openai", ProviderErrorCategory.AUTHENTICATION_ERROR, "Invalid API key")
        ok, reason = tracker.is_available("openai")
        assert ok is False
        assert reason is not None
        assert "auth_error" in reason

    def test_rate_limit_does_not_trip_hard_circuit(self, tracker: ProviderHealthTracker) -> None:
        """Rate-limit errors mark provider 'degraded', not fully blocked."""
        tracker.record_failure("gemini", ProviderErrorCategory.RATE_LIMIT, "Too many requests")
        ok, reason = tracker.is_available("gemini")
        # Degraded but not circuit-tripped — provider remains available
        assert ok is True

    def test_network_error_does_not_trip_hard_circuit(self, tracker: ProviderHealthTracker) -> None:
        tracker.record_failure("gemini", ProviderErrorCategory.NETWORK_ERROR, "Connection refused")
        ok, _ = tracker.is_available("gemini")
        assert ok is True

    def test_quota_circuit_stores_category_and_message(self, tracker: ProviderHealthTracker) -> None:
        tracker.record_failure("gemini", ProviderErrorCategory.INSUFFICIENT_QUOTA, "Daily limit hit")
        status = tracker.get_status("gemini")
        assert status["status"] == "quota_exhausted"
        assert status["last_error_category"] == ProviderErrorCategory.INSUFFICIENT_QUOTA.value
        assert status["last_error_message"] == "Daily limit hit"

    def test_consecutive_failures_incremented(self, tracker: ProviderHealthTracker) -> None:
        tracker.record_failure("openai", ProviderErrorCategory.RATE_LIMIT, "429")
        tracker.record_failure("openai", ProviderErrorCategory.RATE_LIMIT, "429")
        status = tracker.get_status("openai")
        assert status["consecutive_failures"] == 2

    def test_success_resets_circuit_after_quota_exhausted(self, tracker: ProviderHealthTracker) -> None:
        tracker.record_failure("gemini", ProviderErrorCategory.INSUFFICIENT_QUOTA, "Quota")
        # Simulate quota being restored — record a success
        # Normally the caller would only record success after a probe succeeds.
        tracker.record_success("gemini")
        ok, reason = tracker.is_available("gemini")
        # After success the circuit resets
        assert ok is True
        assert reason is None
        status = tracker.get_status("gemini")
        assert status["status"] == "ready"
        assert status["consecutive_failures"] == 0


# ---------------------------------------------------------------------------#
# ProviderHealthTracker — cooldown and probe                                  #
# ---------------------------------------------------------------------------#


class TestCircuitBreakerCooldown:
    def test_cooldown_reason_contains_remaining_seconds(self, tracker: ProviderHealthTracker) -> None:
        tracker.record_failure("gemini", ProviderErrorCategory.INSUFFICIENT_QUOTA, "Quota")
        _, reason = tracker.is_available("gemini")
        assert reason is not None
        assert "cooldown" in reason
        assert "remaining" in reason

    def test_provider_becomes_available_after_cooldown_elapses(self) -> None:
        """Use a very short cooldown so the test completes instantly."""
        short_tracker = ProviderHealthTracker(cooldown_seconds=0.05)
        short_tracker.record_failure("gemini", ProviderErrorCategory.INSUFFICIENT_QUOTA, "Quota")
        time.sleep(0.1)  # > 0.05 s
        ok, _ = short_tracker.is_available("gemini")
        assert ok is True

    def test_provider_still_blocked_during_active_cooldown(self) -> None:
        """With a long cooldown the provider should remain blocked immediately after failure."""
        long_tracker = ProviderHealthTracker(cooldown_seconds=300.0)
        long_tracker.record_failure("openai", ProviderErrorCategory.AUTHENTICATION_ERROR, "Bad key")
        ok, reason = long_tracker.is_available("openai")
        assert ok is False
        assert reason is not None


# ---------------------------------------------------------------------------#
# ProviderHealthTracker — reset_instance isolation                            #
# ---------------------------------------------------------------------------#


class TestHealthTrackerSingleton:
    def test_get_instance_returns_same_object(self) -> None:
        a = ProviderHealthTracker.get_instance()
        b = ProviderHealthTracker.get_instance()
        assert a is b

    def test_reset_instance_creates_fresh_state(self) -> None:
        tracker = ProviderHealthTracker.get_instance()
        tracker.record_failure("gemini", ProviderErrorCategory.INSUFFICIENT_QUOTA, "Quota")
        ProviderHealthTracker.reset_instance()
        fresh = ProviderHealthTracker.get_instance()
        ok, _ = fresh.is_available("gemini")
        assert ok is True  # fresh state — no failures recorded


# ---------------------------------------------------------------------------#
# Configuration diagnostics                                                   #
# ---------------------------------------------------------------------------#


class TestConfigurationDiagnostics:
    def test_is_gemini_configured_false_when_key_is_none(self) -> None:
        settings = Settings(
            gemini_api_key=None,
            openai_api_key=None,
        )
        assert settings.is_gemini_configured is False

    def test_is_gemini_configured_false_when_key_is_empty_string(self) -> None:
        from pydantic import SecretStr

        settings = Settings(
            gemini_api_key=SecretStr("   "),
            openai_api_key=None,
        )
        assert settings.is_gemini_configured is False

    def test_is_gemini_configured_true_when_key_is_set(self) -> None:
        from pydantic import SecretStr

        settings = Settings(
            gemini_api_key=SecretStr("real-key-value"),
            openai_api_key=None,
        )
        assert settings.is_gemini_configured is True

    def test_is_openai_configured_false_when_key_is_none(self) -> None:
        settings = Settings(gemini_api_key=None, openai_api_key=None)
        assert settings.is_openai_configured is False

    def test_is_openai_configured_true_when_key_is_set(self) -> None:
        from pydantic import SecretStr

        settings = Settings(
            gemini_api_key=None,
            openai_api_key=SecretStr("sk-test"),
        )
        assert settings.is_openai_configured is True

    def test_diagnostics_lists_issues_when_both_unconfigured(self) -> None:
        settings = Settings(gemini_api_key=None, openai_api_key=None)
        diag = settings.get_configuration_diagnostics()
        assert diag["gemini_configured"] is False
        assert diag["openai_configured"] is False
        assert isinstance(diag["issues"], list)
        assert len(diag["issues"]) >= 2  # at least one issue per unconfigured provider

    def test_diagnostics_no_issues_when_both_configured(self) -> None:
        from pydantic import SecretStr

        settings = Settings(
            gemini_api_key=SecretStr("gemini-key"),
            openai_api_key=SecretStr("openai-key"),
        )
        with patch("pathlib.Path.is_file", return_value=True):
            diag = settings.get_configuration_diagnostics()

        assert diag["gemini_configured"] is True
        assert diag["openai_configured"] is True
        # Only possible remaining issue: env file. With both keys configured, no key-related issues.
        key_issues = [i for i in diag["issues"] if "API_KEY" in i]
        assert key_issues == []

    def test_diagnostics_includes_model_names(self) -> None:
        settings = Settings(gemini_api_key=None, openai_api_key=None)
        diag = settings.get_configuration_diagnostics()
        assert "gemini_model" in diag
        assert "openai_model" in diag

    def test_diagnostics_does_not_expose_secret_values(self) -> None:
        from pydantic import SecretStr

        settings = Settings(
            gemini_api_key=SecretStr("super-secret-key"),
            openai_api_key=SecretStr("sk-also-secret"),
        )
        diag = settings.get_configuration_diagnostics()
        # Serialise the whole dict to string and check no secret values leak
        diag_str = str(diag)
        assert "super-secret-key" not in diag_str
        assert "sk-also-secret" not in diag_str


# ---------------------------------------------------------------------------#
# Port conflict detection                                                     #
# ---------------------------------------------------------------------------#


class TestPortConflictDetection:
    def test_is_port_in_use_returns_false_on_closed_port(self) -> None:
        # Port 1 is almost certainly not listening
        result = is_port_in_use("127.0.0.1", 1)
        assert result is False

    def test_is_port_in_use_returns_true_on_open_port(self) -> None:
        """Open a real server socket and confirm is_port_in_use detects it."""
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", 0))  # let OS pick a free port
        srv.listen(1)
        _, port = srv.getsockname()
        try:
            assert is_port_in_use("127.0.0.1", port) is True
        finally:
            srv.close()

    def test_get_port_conflict_diagnostic_returns_no_conflict_on_free_port(self) -> None:
        in_use, pid, advice = get_port_conflict_diagnostic("0.0.0.0", 1)
        assert in_use is False
        assert pid is None
        assert advice is None

    def test_get_port_conflict_diagnostic_returns_advice_on_busy_port(self) -> None:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        _, port = srv.getsockname()
        try:
            in_use, _pid, advice = get_port_conflict_diagnostic("0.0.0.0", port)
            assert in_use is True
            assert advice is not None
            assert str(port) in advice
        finally:
            srv.close()
