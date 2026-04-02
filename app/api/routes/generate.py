from __future__ import annotations

import base64
import uuid
from datetime import UTC, datetime
from typing import Annotated

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from app.api.schemas.request import GenerateRequest, get_content_tier
from app.api.schemas.response import (
    GeneratedImage,
    GenerateResponse,
    GenerationStatus,
    GuardrailReport,
    ImageStatus,
)
from app.core.exceptions import AppError
from app.core.logging_config import get_logger

logger = get_logger(__name__)

router = APIRouter()


@router.post(
    "/generate",
    response_model=GenerateResponse,
    summary="Generate ad creative images",
    description="Accepts structured inputs and a text prompt, applies guardrails, "
    "and generates ad creative images via AWS Bedrock Titan.",
)
async def generate_images(body: GenerateRequest, request: Request) -> GenerateResponse | JSONResponse:
    pipeline = request.app.state.pipeline
    request_id = f"req_{uuid.uuid4()}"
    created_at = datetime.now(UTC)

    logger.info(
        "generate_request_received",
        request_id=request_id,
        category=body.product_category.value,
        platforms=[p.value for p in body.target_platforms],
        num_images=body.image_config.number_of_images,
    )

    try:
        result = await pipeline.run(request=body, request_id=request_id)
    except AppError as e:
        logger.warning(
            "generate_request_failed",
            request_id=request_id,
            error_code=e.code,
        )
        return JSONResponse(
            status_code=_error_status_code(e.code),
            content={
                "error": {
                    "code": e.code,
                    "message": e.message,
                    "details": e.details,
                    "request_id": request_id,
                    "timestamp": datetime.now(UTC).isoformat(),
                }
            },
        )

    if result.get("error_code"):
        return JSONResponse(
            status_code=_error_status_code(result["error_code"]),
            content={
                "error": {
                    "code": result["error_code"],
                    "message": result.get("error_message", "An error occurred."),
                    "details": result.get("error_details", {}),
                    "request_id": request_id,
                    "timestamp": datetime.now(UTC).isoformat(),
                }
            },
        )

    generated_images = result.get("generated_images", [])
    s3_results = result.get("s3_results", [])
    completed_at = datetime.now(UTC)

    images: list[GeneratedImage] = []
    for idx, img_result in enumerate(generated_images):
        image_id = f"img_{uuid.uuid4()}"
        img_b64 = base64.b64encode(img_result.image_data).decode("utf-8")

        s3_info = s3_results[idx] if idx < len(s3_results) else {}

        images.append(
            GeneratedImage(
                image_id=image_id,
                status=ImageStatus.APPROVED,
                width=img_result.width,
                height=img_result.height,
                format="png",
                file_size_bytes=len(img_result.image_data),
                watermarked=False,
                model_used=result.get("model_used", "unknown"),
                base64_data=img_b64,
                s3_url=s3_info.get("url"),
                s3_key=s3_info.get("s3_key"),
            )
        )

    all_modifications = result.get("guardrail_modifications", []) + result.get(
        "prompt_modifications", []
    )

    status = GenerationStatus.COMPLETED if images else GenerationStatus.FAILED

    response = GenerateResponse(
        request_id=request_id,
        status=status,
        created_at=created_at,
        completed_at=completed_at,
        generation_time_ms=result.get("generation_time_ms", 0),
        images=images,
        images_requested=body.image_config.number_of_images,
        images_approved=len(images),
        images_disapproved=body.image_config.number_of_images - len(images),
        guardrail_report=GuardrailReport(
            content_tier=f"tier_{result.get('content_tier', 1)}",
            product_category=body.product_category.value,
            prompt_filtered=result.get("prompt_filtered", False),
            prompt_modified=bool(all_modifications),
            modifications_applied=all_modifications,
            text_overlays=result.get("text_overlays", []),
        ),
        metadata=body.metadata.model_dump() if body.metadata else None,
    )

    logger.info(
        "generate_request_complete",
        request_id=request_id,
        status=status.value,
        images_generated=len(images),
        generation_time_ms=result.get("generation_time_ms", 0),
    )

    return response


class EditRequest(BaseModel):
    image_base64: str
    edit_prompt: Annotated[str, Field(min_length=1, max_length=2000)]


@router.post(
    "/edit",
    summary="Edit a generated image using Gemini",
    description="Sends an existing image and an edit prompt to Gemini to produce a modified version.",
)
async def edit_image(body: EditRequest, request: Request) -> JSONResponse:
    gemini_client = getattr(request.app.state, "gemini_client", None)
    if not gemini_client:
        return JSONResponse(
            status_code=503,
            content={"error": {"code": "MODEL_UNAVAILABLE", "message": "Gemini client is not configured."}},
        )

    request_id = f"edit_{uuid.uuid4()}"
    logger.info("edit_request_received", request_id=request_id, prompt_length=len(body.edit_prompt))

    try:
        result = gemini_client.edit_image(
            image_b64=body.image_base64,
            edit_prompt=body.edit_prompt,
        )
    except AppError as e:
        return JSONResponse(
            status_code=_error_status_code(e.code),
            content={"error": {"code": e.code, "message": e.message, "details": e.details}},
        )

    edited_b64 = base64.b64encode(result.image_data).decode("utf-8")

    return JSONResponse(
        status_code=200,
        content={
            "request_id": request_id,
            "image": {
                "base64_data": edited_b64,
                "width": result.width,
                "height": result.height,
            },
        },
    )


def _error_status_code(error_code: str) -> int:
    mapping: dict[str, int] = {
        "VALIDATION_ERROR": 400,
        "PROMPT_TOO_LONG": 400,
        "UNSUPPORTED_LANGUAGE": 400,
        "INVALID_ASPECT_RATIO": 400,
        "INVALID_DIMENSIONS": 400,
        "GUARDRAIL_VIOLATION": 403,
        "CATEGORY_NOT_ENABLED": 403,
        "INJECTION_DETECTED": 403,
        "PRODUCT_MODIFICATION_BLOCKED": 403,
        "GENERATION_FAILED": 422,
        "MODEL_UNAVAILABLE": 503,
    }
    return mapping.get(error_code, 500)
