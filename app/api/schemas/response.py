from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel


class GenerationStatus(StrEnum):
    COMPLETED = "completed"
    PARTIAL = "partial"
    FAILED = "failed"
    PROCESSING = "processing"


class ImageStatus(StrEnum):
    APPROVED = "approved"
    REJECTED = "rejected"
    PENDING_REVIEW = "pending_review"


class ReviewCheckResult(BaseModel):
    passed: bool
    detail: str


class ImageReview(BaseModel):
    passed: bool
    quality_score: int = 0
    checks: dict[str, ReviewCheckResult] = {}
    attempts: int = 1


class GeneratedImage(BaseModel):
    image_id: str
    preview_url: str | None = None
    thumbnail_url: str | None = None
    s3_url: str | None = None
    s3_key: str | None = None
    status: ImageStatus = ImageStatus.APPROVED
    width: int
    height: int
    format: str = "png"
    file_size_bytes: int = 0
    watermarked: bool = False
    model_used: str
    review: ImageReview | None = None
    base64_data: str | None = None


class GuardrailReport(BaseModel):
    content_tier: str
    product_category: str
    prompt_filtered: bool = False
    prompt_modified: bool = False
    modifications_applied: list[str] = []
    text_overlays: list[str] = []


class GenerateResponse(BaseModel):
    request_id: str
    status: GenerationStatus
    created_at: datetime
    completed_at: datetime | None = None
    generation_time_ms: int = 0
    images: list[GeneratedImage] = []
    images_requested: int = 0
    images_approved: int = 0
    images_disapproved: int = 0
    guardrail_report: GuardrailReport | None = None
    metadata: dict | None = None


class ErrorDetail(BaseModel):
    triggered_rules: list[str] = []
    rule_descriptions: list[str] = []
    suggestion: str = ""


class ErrorResponse(BaseModel):
    code: str
    message: str
    details: dict = {}
    request_id: str | None = None
    timestamp: datetime
