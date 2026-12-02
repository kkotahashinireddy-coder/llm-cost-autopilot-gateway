"""
API v1 router – root, health, and diagnostics endpoints.
"""
from __future__ import annotations

import logging

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from app.api.schemas import HealthStatus, RootResponse
from app.core.config import get_settings
from app.routing.health_tracker import ProviderHealthTracker

logger = logging.getLogger(__name__)

router = APIRouter()


@router.get(
    "/",
    response_model=RootResponse,
    summary="Service root",
    description=(
        "Returns basic metadata about the LLM Cost Autopilot Gateway service, "
        "including links to the documentation and health-check endpoints."
    ),
    tags=["meta"],
)
async def root(request: Request) -> RootResponse:
    """Return service metadata."""
    settings = get_settings()
    base_url = str(request.base_url).rstrip("/")
    logger.info("GET / called from %s", request.client)
    return RootResponse(
        name=settings.app_name,
        version=settings.app_version,
        description=settings.app_description,
        docs_url=f"{base_url}/docs",
        health_url=f"{base_url}/health",
    )


@router.get(
    "/health",
    response_model=HealthStatus,
    summary="Health check",
    description=(
        "Lightweight liveness probe. Returns HTTP 200 when the service is "
        "operational. Use this endpoint with load-balancer health checks and "
        "Kubernetes liveness probes."
    ),
    tags=["meta"],
)
async def health_check() -> HealthStatus:
    """Return current service health status."""
    settings = get_settings()
    logger.debug("Health check requested.")
    return HealthStatus(
        status="ok",
        environment=settings.environment,
        version=settings.app_version,
    )


@router.get(
    "/diagnostics",
    summary="Configuration and provider health diagnostics",
    description=(
        "Returns a safe diagnostic snapshot: provider configuration status (without "
        "exposing secret keys), active circuit-breaker state for each AI provider, "
        "and any configuration issues detected at startup. "
        "No AI API calls are made by this endpoint."
    ),
    tags=["meta"],
)
async def diagnostics() -> JSONResponse:
    """Return configuration and health diagnostics for the gateway."""
    settings = get_settings()
    config_diag = settings.get_configuration_diagnostics()
    tracker = ProviderHealthTracker.get_instance()
    return JSONResponse(
        content={
            "configuration": config_diag,
            "providers": {
                "gemini": tracker.get_status("gemini"),
                "openai": tracker.get_status("openai"),
            },
        }
    )
