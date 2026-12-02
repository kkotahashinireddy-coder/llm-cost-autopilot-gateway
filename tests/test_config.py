"""
Unit tests for the application configuration layer.
"""
from __future__ import annotations

import pytest

from app.core.config import Settings, get_settings


class TestSettings:
    """Tests for :class:`~app.core.config.Settings`."""

    def test_default_app_name(self) -> None:
        s = Settings()
        assert s.app_name == "LLM Cost Autopilot Gateway"

    def test_default_version(self) -> None:
        s = Settings()
        assert s.app_version == "0.1.0"

    def test_default_host(self) -> None:
        s = Settings()
        assert s.host == "0.0.0.0"

    def test_default_port(self) -> None:
        s = Settings()
        assert s.port == 8000

    def test_default_environment(self) -> None:
        s = Settings()
        assert s.environment == "development"

    def test_default_log_level(self) -> None:
        s = Settings()
        assert s.log_level == "INFO"

    def test_port_override_via_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("PORT", "9090")
        s = Settings()
        assert s.port == 9090

    def test_environment_override_via_env(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("ENVIRONMENT", "production")
        s = Settings()
        assert s.environment == "production"

    def test_get_settings_returns_singleton(self) -> None:
        """get_settings() should return the same cached object."""
        s1 = get_settings()
        s2 = get_settings()
        assert s1 is s2
