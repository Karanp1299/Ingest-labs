from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from app.agents.graph import ImageGenerationPipeline
from app.api.routes.generate import router as generate_router
from app.config import get_settings
from app.core.exceptions import AppError
from app.core.logging_config import get_logger, setup_logging
from app.services.bedrock import BedrockImageClient
from app.services.claude_classifier import ClaudeClassifier
from app.services.claude_reviewer import ClaudeImageReviewer
from app.services.gemini import GeminiImageClient
from app.services.byteplus_ark import BytePlusArkClient
from app.services.minimax import MinimaxClient
from app.services.guardrails import GuardrailService
from app.services.prompt_engine import PromptEngine
from app.services.s3 import S3ImageStore

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Initialize all services at startup, tear down on shutdown."""
    settings = get_settings()

    setup_logging(
        log_level=settings.log_level,
        json_output=settings.is_production,
    )

    logger.info(
        "app_starting",
        env=settings.app_env,
        region=settings.aws_region,
        model_id=settings.bedrock_model_id,
    )

    guardrail_service = GuardrailService(
        guardrails_dir=settings.guardrails_dir,
        enabled_tier3=settings.enabled_tier3_list,
        max_prompt_length=settings.max_prompt_length,
    )

    prompt_engine = PromptEngine(
        guardrails_dir=settings.guardrails_dir,
        max_prompt_length=settings.max_prompt_length,
    )

    bedrock_client = BedrockImageClient(
        region=settings.aws_region,
        model_id=settings.bedrock_model_id,
        aws_access_key_id=settings.aws_access_key_id,
        aws_secret_access_key=settings.aws_secret_access_key,
    )

    gemini_client: GeminiImageClient | None = None
    if settings.gemini_api_key:
        gemini_client = GeminiImageClient(
            api_key=settings.gemini_api_key,
            model_id=settings.gemini_model_id,
        )

    byteplus_ark_client: BytePlusArkClient | None = None
    if settings.byteplus_ark_api_key:
        byteplus_ark_client = BytePlusArkClient(
            api_key=settings.byteplus_ark_api_key,
            model_id=settings.byteplus_ark_model_id,
        )

    minimax_client: MinimaxClient | None = None
    if settings.minimax_api_key:
        minimax_client = MinimaxClient(
            api_key=settings.minimax_api_key,
            model_id=settings.minimax_model_id,
        )

    claude_classifier = ClaudeClassifier(
        region=settings.aws_region,
        aws_access_key_id=settings.aws_access_key_id,
        aws_secret_access_key=settings.aws_secret_access_key,
    )

    claude_reviewer = ClaudeImageReviewer(
        region=settings.aws_region,
        aws_access_key_id=settings.aws_access_key_id,
        aws_secret_access_key=settings.aws_secret_access_key,
    )

    logger.info(
        "model_clients_config",
        gemini_api_key_set=bool(settings.gemini_api_key),
        gemini_model_id=settings.gemini_model_id,
        byteplus_ark_api_key_set=bool(settings.byteplus_ark_api_key),
        byteplus_ark_model_id=settings.byteplus_ark_model_id,
        minimax_api_key_set=bool(settings.minimax_api_key),
        minimax_model_id=settings.minimax_model_id,
    )

    s3_store: S3ImageStore | None = None
    if settings.s3_bucket_name:
        s3_region = settings.s3_region or settings.aws_region
        s3_store = S3ImageStore(
            region=s3_region,
            bucket_name=settings.s3_bucket_name,
            prefix=settings.s3_prefix,
            aws_access_key_id=settings.aws_access_key_id,
            aws_secret_access_key=settings.aws_secret_access_key,
            presigned_url_expiry=settings.s3_presigned_url_expiry,
        )

    pipeline = ImageGenerationPipeline(
        settings=settings,
        guardrail_service=guardrail_service,
        prompt_engine=prompt_engine,
        bedrock_client=bedrock_client,
        gemini_client=gemini_client,
        byteplus_ark_client=byteplus_ark_client,
        minimax_client=minimax_client,
        claude_classifier=claude_classifier,
        claude_reviewer=claude_reviewer,
        s3_store=s3_store,
    )

    app.state.pipeline = pipeline
    app.state.settings = settings
    app.state.gemini_client = gemini_client
    app.state.byteplus_ark_client = byteplus_ark_client
    app.state.minimax_client = minimax_client

    logger.info("app_ready")
    yield
    logger.info("app_shutting_down")


def create_app() -> FastAPI:
    settings = get_settings()

    app = FastAPI(
        title="Ingest Labs - Ad Creative Generation API",
        description="Backend pipeline for generating ad creative images using AWS Bedrock Titan, "
        "with LangGraph orchestration and content guardrails.",
        version="0.1.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(generate_router, prefix=settings.api_prefix)

    @app.exception_handler(AppError)
    async def app_error_handler(request: Request, exc: AppError) -> JSONResponse:
        status_map: dict[str, int] = {
            "VALIDATION_ERROR": 400,
            "PROMPT_TOO_LONG": 400,
            "UNSUPPORTED_LANGUAGE": 400,
            "GUARDRAIL_VIOLATION": 403,
            "CATEGORY_NOT_ENABLED": 403,
            "INJECTION_DETECTED": 403,
            "PRODUCT_MODIFICATION_BLOCKED": 403,
            "GENERATION_FAILED": 422,
            "MODEL_UNAVAILABLE": 503,
        }
        return JSONResponse(
            status_code=status_map.get(exc.code, 500),
            content={
                "error": {
                    "code": exc.code,
                    "message": exc.message,
                    "details": exc.details,
                    "timestamp": datetime.now(UTC).isoformat(),
                }
            },
        )

    @app.get("/health", include_in_schema=False)
    @app.get("/api/health", include_in_schema=False)
    async def health() -> dict:
        return {"status": "healthy", "timestamp": datetime.now(UTC).isoformat()}

    frontend_dir = Path(__file__).resolve().parent.parent / "frontend"
    if frontend_dir.is_dir():
        from fastapi.responses import FileResponse

        @app.get("/", include_in_schema=False)
        async def serve_frontend() -> FileResponse:
            return FileResponse(frontend_dir / "index.html")

        app.mount(
            "/static",
            StaticFiles(directory=str(frontend_dir)),
            name="frontend",
        )

    return app


app = create_app()
