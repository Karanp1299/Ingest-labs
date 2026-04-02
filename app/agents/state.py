from __future__ import annotations

from typing import Any, TypedDict

from app.api.schemas.request import GenerateRequest
from app.services.bedrock import GeneratedImageResult


class PipelineState(TypedDict, total=False):
    """State flowing through the LangGraph image generation pipeline.

    Each node reads from and writes to this shared state dict.
    """

    # Input
    request: GenerateRequest
    request_id: str

    # Validation
    is_valid: bool
    validation_error: str | None

    # Tier classification
    content_tier: int

    # Guardrails (JSON rule-based)
    guardrail_passed: bool
    guardrail_error: dict[str, Any] | None
    prompt_filtered: bool
    guardrail_modifications: list[str]

    # LLM classification (Claude Sonnet)
    llm_classification_passed: bool
    llm_classification_tier: int
    llm_classification_rules: list[str]
    llm_safety_injections: list[str]

    # Post-generation image review (Claude Sonnet vision)
    review_passed: bool
    review_approved_indices: list[int]
    review_hard_failures: list[dict]
    review_soft_failures: list[dict]
    review_quality_score: int

    # Prompt engine
    final_prompt: str
    final_negative_prompt: str | None
    prompt_modifications: list[str]
    text_overlays: list[str]
    resolved_width: int
    resolved_height: int
    aspect_ratio: str

    # Compositing mode (preserve product/logo pixel-perfect)
    compositing_mode: bool
    composite_overlay_specs: list[dict]  # [{base64, position, size_pct, margin_pct}, ...]

    # Generation
    generated_images: list[GeneratedImageResult]
    generation_time_ms: int
    model_used: str

    # S3 uploads
    s3_results: list[dict[str, str]]

    # Error tracking
    error_code: str | None
    error_message: str | None
    error_details: dict[str, Any] | None
