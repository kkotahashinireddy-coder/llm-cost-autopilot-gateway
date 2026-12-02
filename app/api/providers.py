"""
API router for LLM provider endpoints — Phase 2, Step 1: Gemini.

Exposes:
    POST /providers/gemini/generate  — Send a prompt to Gemini, receive text.
"""
from __future__ import annotations

import logging
import time

from fastapi import APIRouter, HTTPException, status

from app.api.schemas import GenerateRequest, GenerateResponse, TokenUsage
from app.providers.gemini import (
    GeminiAPIError,
    GeminiConfigError,
    GeminiError,
    GeminiProvider,
    GeminiTimeoutError,
)
from app.providers.openai import (
    OpenAIAPIError,
    OpenAIConfigError,
    OpenAIError,
    OpenAIProvider,
    OpenAITimeoutError,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/providers", tags=["providers"])


@router.post(
    "/gemini/generate",
    response_model=GenerateResponse,
    status_code=status.HTTP_200_OK,
    summary="Generate text via Gemini",
    description=(
        "Sends a text prompt to the Google Gemini API and returns the generated "
        "response along with token usage and latency metrics. "
        "Requires ``GEMINI_API_KEY`` to be configured in the server environment."
    ),
)
async def gemini_generate(body: GenerateRequest) -> GenerateResponse:
    """Route handler: forward *prompt* to Gemini and return structured response."""
    logger.info(
        "POST /providers/gemini/generate | model_override=%s max_tokens_override=%s",
        body.model,
        body.max_output_tokens,
    )

    start = time.monotonic()

    async with GeminiProvider() as provider:
        try:
            result = await provider.generate(
                body.prompt,
                model=body.model,
                max_output_tokens=body.max_output_tokens,
            )
        except GeminiConfigError as exc:
            logger.error("Gemini not configured: %s", exc)
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={
                    "error": "provider_not_configured",
                    "message": (
                        "The Gemini provider is not configured. "
                        "Please set GEMINI_API_KEY in the server environment."
                    ),
                },
            ) from exc
        except GeminiTimeoutError as exc:
            logger.warning("Gemini request timed out: %s", exc)
            raise HTTPException(
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                detail={
                    "error": "provider_timeout",
                    "message": str(exc),
                },
            ) from exc
        except GeminiAPIError as exc:
            logger.error("Gemini API error (status=%s): %s", exc.status_code, exc)
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail={
                    "error": "provider_api_error",
                    "message": str(exc),
                },
            ) from exc
        except GeminiError as exc:
            logger.error("Gemini error: %s", exc)
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail={
                    "error": "provider_error",
                    "message": str(exc),
                },
            ) from exc

    latency_ms = (time.monotonic() - start) * 1000.0

    return GenerateResponse(
        text=result.text,
        model=result.model,
        usage=TokenUsage(
            prompt_tokens=result.prompt_token_count,
            candidate_tokens=result.candidates_token_count,
            total_tokens=result.total_token_count,
        ),
        latency_ms=round(latency_ms, 2),
    )


@router.post(
    "/openai/generate",
    response_model=GenerateResponse,
    status_code=status.HTTP_200_OK,
    summary="Generate text via OpenAI",
    description=(
        "Sends a text prompt to the OpenAI API and returns the generated "
        "response along with token usage and latency metrics. "
        "Requires ``OPENAI_API_KEY`` to be configured in the server environment."
    ),
)
async def openai_generate(body: GenerateRequest) -> GenerateResponse:
    """Route handler: forward *prompt* to OpenAI and return structured response."""
    logger.info(
        "POST /providers/openai/generate | model_override=%s max_tokens_override=%s",
        body.model,
        body.max_output_tokens,
    )

    start = time.monotonic()

    async with OpenAIProvider() as provider:
        try:
            result = await provider.generate(
                body.prompt,
                model=body.model,
                max_output_tokens=body.max_output_tokens,
            )
        except OpenAIConfigError as exc:
            logger.error("OpenAI not configured: %s", exc)
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={
                    "error": "provider_not_configured",
                    "message": (
                        "The OpenAI provider is not configured. "
                        "Please set OPENAI_API_KEY in the server environment."
                    ),
                },
            ) from exc
        except OpenAITimeoutError as exc:
            logger.warning("OpenAI request timed out: %s", exc)
            raise HTTPException(
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                detail={
                    "error": "provider_timeout",
                    "message": str(exc),
                },
            ) from exc
        except OpenAIAPIError as exc:
            logger.error("OpenAI API error (status=%s): %s", exc.status_code, exc)
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail={
                    "error": "provider_api_error",
                    "message": str(exc),
                },
            ) from exc
        except OpenAIError as exc:
            logger.error("OpenAI error: %s", exc)
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail={
                    "error": "provider_error",
                    "message": str(exc),
                },
            ) from exc

    latency_ms = (time.monotonic() - start) * 1000.0

    return GenerateResponse(
        text=result.text,
        model=result.model,
        usage=TokenUsage(
            prompt_tokens=result.prompt_token_count,
            candidate_tokens=result.candidates_token_count,
            total_tokens=result.total_token_count,
        ),
        latency_ms=round(latency_ms, 2),
    )
