"""
Application configuration using Pydantic Settings.

Loads configuration from environment variables and .env file.
"""
from __future__ import annotations

import logging
from functools import lru_cache

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)


class Settings(BaseSettings):
    """Central application settings loaded from environment / .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ------------------------------------------------------------------ #
    # Application metadata                                                 #
    # ------------------------------------------------------------------ #
    app_name: str = Field(
        default="LLM Cost Autopilot Gateway",
        description="Human-readable application name.",
    )
    app_version: str = Field(
        default="0.1.0",
        description="Semantic version of the application.",
    )
    app_description: str = Field(
        default=(
            "An intelligent gateway that automatically routes LLM requests "
            "to optimise for cost, latency, and quality."
        ),
        description="Short application description exposed in OpenAPI docs.",
    )

    # ------------------------------------------------------------------ #
    # Server                                                               #
    # ------------------------------------------------------------------ #
    host: str = Field(default="0.0.0.0", description="Uvicorn bind host.")
    port: int = Field(default=8000, description="Uvicorn bind port.", ge=1, le=65535)
    reload: bool = Field(
        default=False,
        description="Enable Uvicorn hot-reload (development only).",
    )

    # ------------------------------------------------------------------ #
    # Logging                                                              #
    # ------------------------------------------------------------------ #
    log_level: str = Field(
        default="INFO",
        description="Python logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL).",
    )

    # ------------------------------------------------------------------ #
    # Environment                                                          #
    # ------------------------------------------------------------------ #
    environment: str = Field(
        default="development",
        description="Deployment environment (development | staging | production).",
    )

    # ------------------------------------------------------------------ #
    # Gemini provider                                                       #
    # ------------------------------------------------------------------ #
    gemini_api_key: SecretStr | None = Field(
        default=None,
        description="Google Gemini API key. Never logged or exposed in responses.",
    )
    gemini_model: str = Field(
        default="gemini-3.5-flash",
        description="Gemini model identifier used for generation requests.",
    )
    gemini_timeout: float = Field(
        default=30.0,
        description="HTTP timeout in seconds for Gemini API calls.",
        gt=0,
    )
    gemini_max_output_tokens: int = Field(
        default=1024,
        description="Maximum number of tokens in Gemini responses.",
        gt=0,
    )

    # ------------------------------------------------------------------ #
    # OpenAI provider                                                      #
    # ------------------------------------------------------------------ #
    openai_api_key: SecretStr | None = Field(
        default=None,
        description="OpenAI API key. Never logged or exposed in responses.",
    )
    openai_model: str = Field(
        default="gpt-4o-mini",
        description="OpenAI model identifier used for generation requests.",
    )
    openai_timeout: float = Field(
        default=30.0,
        description="HTTP timeout in seconds for OpenAI API calls.",
        gt=0,
    )
    openai_max_output_tokens: int = Field(
        default=1024,
        description="Maximum number of tokens in OpenAI responses.",
        gt=0,
    )

    # ------------------------------------------------------------------ #
    # Analytics & Budget Settings (Phase 4)                              #
    # ------------------------------------------------------------------ #
    database_path: str = Field(
        default="gateway.db",
        description="SQLite database file path for usage and cost history.",
    )
    daily_budget_usd: float = Field(
        default=5.0,
        description="Daily spending budget limit in USD.",
        ge=0,
    )
    monthly_budget_usd: float = Field(
        default=100.0,
        description="Monthly spending budget limit in USD.",
        ge=0,
    )
    budget_warning_threshold: float = Field(
        default=0.75,
        description="Budget threshold ratio (0.0 - 1.0) for WARNING level.",
        ge=0.0,
        le=1.0,
    )
    budget_critical_threshold: float = Field(
        default=0.90,
        description="Budget threshold ratio (0.0 - 1.0) for CRITICAL level.",
        ge=0.0,
        le=1.0,
    )
    baseline_model: str = Field(
        default="gpt-4o",
        description="Baseline model identifier for savings calculation comparison.",
    )
    baseline_provider: str = Field(
        default="openai",
        description="Baseline provider for savings calculation comparison.",
    )

    # ------------------------------------------------------------------ #
    # Pipeline, Caching & Rate Limiting Settings (Phase 5)                #
    # ------------------------------------------------------------------ #
    pipeline_cache_ttl_seconds: float = Field(
        default=300.0,
        description="TTL in seconds for cached LLM responses.",
        gt=0,
    )
    pipeline_cache_max_size: int = Field(
        default=256,
        description="Maximum entries in in-memory response cache.",
        gt=0,
    )
    pipeline_rate_limit_enabled: bool = Field(
        default=True,
        description="Whether client rate limiting is enabled.",
    )
    pipeline_rate_limit_max_requests: int = Field(
        default=60,
        description="Maximum allowed requests per window per client.",
        gt=0,
    )
    pipeline_rate_limit_window_seconds: float = Field(
        default=60.0,
        description="Sliding window duration in seconds for rate limiting.",
        gt=0,
    )
    pipeline_admin_api_key: SecretStr | None = Field(
        default=None,
        description="Optional API key required for privileged operations like DELETE /pipeline/cache.",
    )
    trusted_proxies: list[str] = Field(
        default_factory=lambda: ["127.0.0.1", "::1", "localhost", "testclient"],
        description="List of trusted reverse proxy IPs that are allowed to pass X-Forwarded-For.",
    )

    # ------------------------------------------------------------------ #
    # Intelligent ML Routing Settings (Phase 6 / Phase 7)                #
    # ------------------------------------------------------------------ #
    ml_routing_enabled: bool = Field(
        default=True,
        description="Whether machine-learning classifier routing is enabled in the gateway.",
    )
    ml_model_dir: str = Field(
        default="models",
        description="Directory containing trained classifier joblib artifacts.",
    )
    ml_default_classifier: str | None = Field(
        default=None,
        description=(
            "Optional explicit default ML classifier override "
            "('gradient_boosting', 'random_forest', 'logistic_regression'). "
            "When None/unset, uses metadata.json default_classifier, then 'gradient_boosting'."
        ),
    )

    # ------------------------------------------------------------------ #
    # Production Reliability, Redis Cache & Security (Phase 8)           #
    # ------------------------------------------------------------------ #
    provider_max_retries: int = Field(
        default=2,
        ge=0,
        le=5,
        description="Maximum retries for transient retryable provider failures (0..5).",
    )
    provider_retry_base_delay_seconds: float = Field(
        default=0.1,
        ge=0.0,
        le=10.0,
        description="Initial exponential backoff delay in seconds between retries.",
    )
    provider_retry_max_delay_seconds: float = Field(
        default=2.0,
        ge=0.0,
        le=30.0,
        description="Maximum cap in seconds for exponential backoff.",
    )
    redis_enabled: bool = Field(
        default=False,
        description="Enable optional Redis cache backend; gracefully falls back to memory when unreachable.",
    )
    redis_url: str = Field(
        default="redis://localhost:6379/0",
        description="Redis connection URL used when redis_enabled=True.",
    )
    redis_key_prefix: str = Field(
        default="gateway:cache:",
        description="Key prefix namespace for Redis cached entries.",
    )
    redis_connect_timeout_seconds: float = Field(
        default=1.0,
        gt=0.0,
        le=10.0,
        description="Socket connection timeout for optional Redis client.",
    )
    max_request_body_bytes: int = Field(
        default=262_144,
        ge=1024,
        le=10_485_760,
        description="Maximum HTTP request payload size in bytes (default 256 KB).",
    )
    cors_allowed_origins: list[str] = Field(
        default_factory=lambda: [
            "http://localhost:3000",
            "http://localhost:8000",
            "http://127.0.0.1:8000",
        ],
        description="Explicit list of allowed CORS origins.",
    )
    cors_allow_credentials: bool = Field(
        default=False,
        description="Whether CORS requests allow credentials (kept False by default).",
    )
    demo_mode: bool = Field(
        default=False,
        description=(
            "Enable safe demonstration mode using simulated mock provider responses "
            "without making external API calls or consuming billing credits."
        ),
    )

    @property
    def is_gemini_configured(self) -> bool:
        """Return True if a non-empty Gemini API key is configured."""
        if self.gemini_api_key is None:
            return False
        return bool(self.gemini_api_key.get_secret_value().strip())

    @property
    def is_openai_configured(self) -> bool:
        """Return True if a non-empty OpenAI API key is configured."""
        if self.openai_api_key is None:
            return False
        return bool(self.openai_api_key.get_secret_value().strip())

    def get_configuration_diagnostics(self) -> dict[str, object]:
        """Return safe diagnostic report of current configuration without exposing secrets."""
        from pathlib import Path

        env_exists = Path(".env").is_file()
        gemini_ok = self.is_gemini_configured
        openai_ok = self.is_openai_configured

        issues: list[str] = []
        if not env_exists:
            issues.append("No .env file found in working directory (using defaults and system environment).")
        if not gemini_ok:
            issues.append("GEMINI_API_KEY is not configured or is empty. Gemini requests will fail.")
        if not openai_ok:
            issues.append("OPENAI_API_KEY is not configured or is empty. OpenAI requests will fail.")
        if not gemini_ok and not openai_ok:
            issues.append("Neither Gemini nor OpenAI is configured. Gateway has no operational LLM backends.")

        return {
            "gemini_configured": gemini_ok,
            "gemini_model": self.gemini_model,
            "openai_configured": openai_ok,
            "openai_model": self.openai_model,
            "ml_routing_enabled": self.ml_routing_enabled,
            "ml_default_classifier": self.ml_default_classifier,
            "demo_mode": self.demo_mode,
            "redis_enabled": self.redis_enabled,
            "provider_max_retries": self.provider_max_retries,
            "max_request_body_bytes": self.max_request_body_bytes,
            "env_file_detected": env_exists,
            "environment": self.environment,
            "port": self.port,
            "host": self.host,
            "database_path": self.database_path,
            "issues": issues,
        }


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached, singleton :class:`Settings` instance."""
    settings = Settings()
    logger.debug(
        "Settings loaded: env=%s, host=%s, port=%s",
        settings.environment,
        settings.host,
        settings.port,
    )
    return settings
