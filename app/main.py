"""
FastAPI application factory.

Instantiates and configures the FastAPI application with:
  - OpenAPI metadata derived from :class:`~app.core.config.Settings`
  - CORS policy driven by environment settings
  - Request correlation ID, payload size limit, and security header middleware
  - Application lifecycle events (startup / shutdown)
  - All Phase 1–8 API routers
  - Safe, secret-redacted global exception handler
"""
from __future__ import annotations

import logging
import uuid
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.analytics import router as analytics_router
from app.api.dashboard import router as dashboard_router
from app.api.demo import router as demo_router
from app.api.evaluation import router as evaluation_router
from app.api.ml_routing import router as ml_routing_router
from app.api.monitoring import router as monitoring_router
from app.api.pipeline import router as pipeline_router
from app.api.providers import router as providers_router
from app.api.routes import router
from app.api.routing import router as routing_router
from app.core.config import get_settings
from app.core.logging_config import configure_logging
from app.core.security import (
    collect_configured_secrets,
    correlation_id_ctx,
    redact_secrets,
    sanitize_correlation_id,
)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:  # noqa: ARG001
    """Handle application startup and shutdown events."""
    settings = get_settings()
    configure_logging(settings.log_level)
    logger.info(
        "Starting %s v%s [env=%s]",
        settings.app_name,
        settings.app_version,
        settings.environment,
    )
    yield
    logger.info("Shutting down %s.", settings.app_name)


def create_app() -> FastAPI:
    """Construct and return the configured FastAPI application."""
    settings = get_settings()

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=settings.app_description,
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )

    # ------------------------------------------------------------------ #
    # CORS Middleware                                                      #
    # ------------------------------------------------------------------ #
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_allowed_origins,
        allow_credentials=settings.cors_allow_credentials,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["*"],
    )

    # ------------------------------------------------------------------ #
    # Correlation ID, Payload Size Guard & Security Headers Middleware     #
    # ------------------------------------------------------------------ #
    @app.middleware("http")
    async def security_and_correlation_middleware(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        incoming_corr = sanitize_correlation_id(
            request.headers.get("x-correlation-id") or request.headers.get("x-request-id")
        )
        corr_id = incoming_corr or str(uuid.uuid4())
        token = correlation_id_ctx.set(corr_id)

        try:
            active_settings = get_settings()
            max_bytes = active_settings.max_request_body_bytes

            content_length = request.headers.get("content-length")
            if content_length is not None:
                try:
                    if int(content_length) > max_bytes:
                        resp = JSONResponse(
                            status_code=413,
                            content={
                                "detail": {
                                    "error": "payload_too_large",
                                    "message": (
                                        f"Request body exceeds maximum allowed size of {max_bytes} bytes."
                                    ),
                                }
                            },
                        )
                        resp.headers["X-Correlation-ID"] = corr_id
                        return resp
                except ValueError:
                    pass

            if request.method in ("POST", "PUT", "PATCH"):
                body_bytes = await request.body()
                if len(body_bytes) > max_bytes:
                    resp = JSONResponse(
                        status_code=413,
                        content={
                            "detail": {
                                "error": "payload_too_large",
                                "message": (
                                    f"Request body exceeds maximum allowed size of {max_bytes} bytes."
                                ),
                            }
                        },
                    )
                    resp.headers["X-Correlation-ID"] = corr_id
                    return resp

            response = await call_next(request)
            response.headers["X-Correlation-ID"] = corr_id
            response.headers["X-Content-Type-Options"] = "nosniff"
            response.headers["X-Frame-Options"] = "DENY"
            return response
        finally:
            correlation_id_ctx.reset(token)

    # ------------------------------------------------------------------ #
    # Routers                                                              #
    # ------------------------------------------------------------------ #
    app.include_router(router)            # Phase 1: GET /, /health, /diagnostics
    app.include_router(providers_router)  # Phase 2: Provider generation endpoints
    app.include_router(routing_router)    # Phase 3: Prompt analysis & routing
    app.include_router(analytics_router)  # Phase 4: Usage tracking & analytics
    app.include_router(dashboard_router)  # Phase 4: Web dashboard
    app.include_router(pipeline_router)   # Phase 5: Pipeline (caching + rate limiting)
    app.include_router(ml_routing_router) # Phase 6: Intelligent ML Routing
    app.include_router(evaluation_router) # Phase 7: Evaluation & Strategy Comparison
    app.include_router(monitoring_router) # Phase 8: Runtime Observability & Probes
    app.include_router(demo_router)       # Phase 9: Safe Demonstration Mode

    # ------------------------------------------------------------------ #
    # Global exception handlers                                           #
    # ------------------------------------------------------------------ #
    @app.exception_handler(Exception)
    async def unhandled_exception_handler(
        request: Request, exc: Exception
    ) -> JSONResponse:
        active_settings = get_settings()
        safe_msg = redact_secrets(
            str(exc), extra_secrets=collect_configured_secrets(active_settings)
        )
        logger.error(
            "Unhandled exception on %s %s (%s): %s",
            request.method,
            request.url.path,
            type(exc).__name__,
            safe_msg,
        )
        return JSONResponse(
            status_code=500,
            content={
                "detail": {
                    "error": "internal_server_error",
                    "message": "An internal server error occurred.",
                    "correlation_id": correlation_id_ctx.get(),
                }
            },
            headers={"X-Correlation-ID": correlation_id_ctx.get()},
        )

    return app


# Module-level application instance used by Uvicorn.
app: FastAPI = create_app()
