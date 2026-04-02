from __future__ import annotations

import base64
import time
from typing import Any

from langgraph.graph import END, START, StateGraph

from app.agents.state import PipelineState
from app.api.schemas.request import GenerateRequest, TaskType, get_content_tier
from app.config import Settings
from app.core.exceptions import AppError, ModelUnavailable
from app.core.logging_config import get_logger
from app.api.schemas.request import ModelPreference
from app.services.bedrock import BedrockImageClient, GeneratedImageResult
from app.services.gemini import GeminiImageClient
from app.services.byteplus_ark import BytePlusArkClient
from app.services.compositor import (
    OverlaySpec,
    composite_batch,
    parse_placement_from_prompt,
    resolve_layout,
)
from app.services.claude_classifier import ClaudeClassifier
from app.services.claude_reviewer import ClaudeImageReviewer
from app.services.guardrails import GuardrailService
from app.services.minimax import MinimaxClient
from app.services.prompt_engine import PromptEngine
from app.services.s3 import S3ImageStore
from app.services.watermark import watermark_batch

logger = get_logger(__name__)


class ImageGenerationPipeline:
    """LangGraph-based pipeline for ad creative image generation.

    Nodes:
        1. validate_input      - Validates the incoming request
        2. classify_tier       - Determines content tier from product category
        3. check_guardrails    - Runs pre-generation JSON rule guardrail checks
        4. claude_classify     - LLM-based content safety classification (Claude Sonnet)
        5. normalize_prompt    - Builds the final model-ready prompt
        6. generate_images     - Calls the selected image model
        7. review_and_watermark - Post-generation vision review + invisible watermark
        8. upload_to_s3        - Uploads approved watermarked images to S3
    """

    def __init__(
        self,
        settings: Settings,
        guardrail_service: GuardrailService,
        prompt_engine: PromptEngine,
        bedrock_client: BedrockImageClient,
        gemini_client: GeminiImageClient | None = None,
        byteplus_ark_client: BytePlusArkClient | None = None,
        minimax_client: MinimaxClient | None = None,
        claude_classifier: ClaudeClassifier | None = None,
        claude_reviewer: ClaudeImageReviewer | None = None,
        s3_store: S3ImageStore | None = None,
    ):
        self._settings = settings
        self._guardrail_service = guardrail_service
        self._prompt_engine = prompt_engine
        self._bedrock_client = bedrock_client
        self._gemini_client = gemini_client
        self._byteplus_ark_client = byteplus_ark_client
        self._minimax_client = minimax_client
        self._claude_classifier = claude_classifier
        self._claude_reviewer = claude_reviewer
        self._s3_store = s3_store
        self._graph = self._build_graph()

    def _build_graph(self) -> Any:
        graph = StateGraph(PipelineState)

        graph.add_node("validate_input", self._validate_input)
        graph.add_node("classify_tier", self._classify_tier)
        graph.add_node("check_guardrails", self._check_guardrails)
        graph.add_node("claude_classify", self._claude_classify)
        graph.add_node("normalize_prompt", self._normalize_prompt)
        graph.add_node("generate_images", self._generate_images)
        graph.add_node("review_and_watermark", self._review_and_watermark)
        graph.add_node("upload_to_s3", self._upload_to_s3)

        graph.add_edge(START, "validate_input")
        graph.add_conditional_edges(
            "validate_input",
            self._should_continue_after_validation,
            {"continue": "classify_tier", "error": END},
        )
        graph.add_edge("classify_tier", "check_guardrails")
        graph.add_conditional_edges(
            "check_guardrails",
            self._should_continue_after_guardrails,
            {"continue": "claude_classify", "error": END},
        )
        graph.add_conditional_edges(
            "claude_classify",
            self._should_continue_after_llm_classify,
            {"continue": "normalize_prompt", "error": END},
        )
        graph.add_edge("normalize_prompt", "generate_images")
        graph.add_edge("generate_images", "review_and_watermark")
        graph.add_conditional_edges(
            "review_and_watermark",
            self._should_upload_to_s3,
            {"upload": "upload_to_s3", "skip": END},
        )
        graph.add_edge("upload_to_s3", END)

        return graph.compile()

    def _validate_input(self, state: PipelineState) -> dict:
        request: GenerateRequest = state["request"]

        if not request.prompt or not request.prompt.strip():
            return {
                "is_valid": False,
                "error_code": "VALIDATION_ERROR",
                "error_message": "Prompt cannot be empty.",
                "error_details": {},
            }

        if not request.target_platforms:
            return {
                "is_valid": False,
                "error_code": "VALIDATION_ERROR",
                "error_message": "At least one target platform is required.",
                "error_details": {},
            }

        logger.info(
            "input_validated",
            request_id=state.get("request_id"),
            prompt_length=len(request.prompt),
            category=request.product_category.value,
        )

        return {"is_valid": True}

    def _classify_tier(self, state: PipelineState) -> dict:
        request: GenerateRequest = state["request"]
        tier = get_content_tier(request.product_category)

        logger.info(
            "tier_classified",
            request_id=state.get("request_id"),
            category=request.product_category.value,
            content_tier=tier,
        )

        return {"content_tier": tier}

    def _check_guardrails(self, state: PipelineState) -> dict:
        request: GenerateRequest = state["request"]
        brand_negatives = (
            request.brand_guidelines.negative_keywords
            if request.brand_guidelines
            else None
        )

        logo_b64, product_b64 = self._resolve_composite_images(request)
        has_ref_images = bool(
            (request.reference_images and len(request.reference_images) > 0)
            or request.reference_image_base64
            or logo_b64
            or product_b64
        )

        try:
            result = self._guardrail_service.run_all_checks(
                prompt=request.prompt,
                category=request.product_category,
                brand_negative_keywords=brand_negatives,
                has_reference_images=has_ref_images,
            )
        except AppError as e:
            logger.warning(
                "guardrail_blocked",
                request_id=state.get("request_id"),
                error_code=e.code,
                error_message=e.message,
            )
            return {
                "guardrail_passed": False,
                "error_code": e.code,
                "error_message": e.message,
                "error_details": e.details,
                "guardrail_modifications": [],
                "prompt_filtered": False,
            }

        return {
            "guardrail_passed": True,
            "prompt_filtered": result.prompt_filtered,
            "guardrail_modifications": result.modifications,
            "guardrail_error": None,
        }

    def _claude_classify(self, state: PipelineState) -> dict:
        request: GenerateRequest = state["request"]

        if not self._claude_classifier:
            logger.info(
                "claude_classify_skipped",
                request_id=state.get("request_id"),
                reason="no_classifier_configured",
            )
            return {
                "llm_classification_passed": True,
                "llm_classification_tier": state.get("content_tier", 1),
                "llm_classification_rules": [],
                "llm_safety_injections": [],
            }

        platforms = [p.value for p in request.target_platforms]
        result = self._claude_classifier.classify(
            prompt=request.prompt,
            product_category=request.product_category.value,
            target_platforms=platforms,
            enabled_tier3=self._settings.enabled_tier3_list,
        )

        if not result.passed:
            logger.warning(
                "claude_classify_blocked",
                request_id=state.get("request_id"),
                tier=result.tier,
                triggered_rules=result.triggered_rules,
                reason=result.reason,
            )
            return {
                "llm_classification_passed": False,
                "llm_classification_tier": result.tier,
                "llm_classification_rules": result.triggered_rules,
                "llm_safety_injections": [],
                "error_code": "GUARDRAIL_VIOLATION",
                "error_message": f"Content blocked by safety classifier: {result.reason}",
                "error_details": {
                    "tier": result.tier,
                    "triggered_rules": result.triggered_rules,
                    "platform_warnings": result.platform_warnings,
                },
            }

        logger.info(
            "claude_classify_passed",
            request_id=state.get("request_id"),
            tier=result.tier,
            safety_injections=result.safety_injections,
        )
        return {
            "llm_classification_passed": True,
            "llm_classification_tier": result.tier,
            "llm_classification_rules": result.triggered_rules,
            "llm_safety_injections": result.safety_injections,
        }

    def _resolve_composite_images(self, request: GenerateRequest) -> tuple[str | None, str | None]:
        """Resolve logo and product base64 from request. No hardcoded order."""
        logo_b64: str | None = None
        product_b64: str | None = None

        if request.logo_image_base64:
            logo_b64 = request.logo_image_base64
        if request.product_image_base64:
            product_b64 = request.product_image_base64

        if request.reference_images_with_roles:
            for item in request.reference_images_with_roles:
                if item.role == "logo":
                    logo_b64 = item.base64
                elif item.role == "product":
                    product_b64 = item.base64

        ref_images = request.reference_images or []
        ref_roles = request.reference_image_roles or []
        if ref_images and ref_roles:
            for i, role in enumerate(ref_roles):
                if i >= len(ref_images):
                    break
                if role == "logo":
                    logo_b64 = ref_images[i]
                elif role == "product":
                    product_b64 = ref_images[i]

        return logo_b64, product_b64

    def _normalize_prompt(self, state: PipelineState) -> dict:
        request: GenerateRequest = state["request"]
        content_tier = state["content_tier"]

        logo_b64, product_b64 = self._resolve_composite_images(request)
        compositing_mode = logo_b64 is not None or product_b64 is not None

        if compositing_mode:
            final_prompt, final_negative, modifications = (
                self._prompt_engine.build_background_only_prompt(
                    request=request,
                    content_tier=content_tier,
                )
            )
            text_overlays = []

            # Resolve layout from config + request overrides + prompt hints
            request_overrides = None
            if request.composite_layout:
                request_overrides = {}
                if request.composite_layout.logo:
                    request_overrides["logo"] = request.composite_layout.logo.model_dump(
                        exclude_none=True
                    )
                if request.composite_layout.product:
                    request_overrides["product"] = request.composite_layout.product.model_dump(
                        exclude_none=True
                    )

            prompt_hints = parse_placement_from_prompt(request.prompt)
            layout = resolve_layout(
                self._settings.guardrails_dir,
                request_overrides=request_overrides,
                prompt_hints=prompt_hints,
            )

            # Build overlay specs — all values from config, z_order from config
            role_images: dict[str, str] = {}
            if logo_b64:
                role_images["logo"] = logo_b64
            if product_b64:
                role_images["product"] = product_b64

            sorted_entries = sorted(
                [
                    (role, layout[role])
                    for role in role_images
                    if role in layout
                ],
                key=lambda entry: entry[1].get("z_order", 0),
            )

            overlay_specs: list[dict] = []
            for role, cfg in sorted_entries:
                overlay_specs.append({
                    "base64_data": role_images[role],
                    "position": cfg["position"],
                    "size_pct": cfg["size_pct"],
                    "margin_pct": cfg["margin_pct"],
                    "auto_remove_bg": cfg.get("auto_remove_bg", False),
                    "drop_shadow": cfg.get("drop_shadow", False),
                })
        else:
            overlay_specs = []
            final_prompt, final_negative, modifications, text_overlays = (
                self._prompt_engine.build_prompt(
                    request=request,
                    content_tier=content_tier,
                )
            )

        width, height = self._prompt_engine.resolve_dimensions(request.image_config)

        logger.info(
            "prompt_normalized",
            request_id=state.get("request_id"),
            final_prompt_length=len(final_prompt),
            resolved_dimensions=f"{width}x{height}",
            modifications=modifications,
            compositing_mode=compositing_mode,
            overlay_count=len(overlay_specs),
        )

        return {
            "final_prompt": final_prompt,
            "final_negative_prompt": final_negative,
            "prompt_modifications": modifications,
            "text_overlays": text_overlays,
            "resolved_width": width,
            "resolved_height": height,
            "aspect_ratio": request.image_config.aspect_ratio.value,
            "compositing_mode": compositing_mode,
            "composite_overlay_specs": overlay_specs,
        }

    def _select_client(self, request: GenerateRequest):
        requested = request.model_preference

        if requested == ModelPreference.SEEDREAM_4_5:
            if self._byteplus_ark_client:
                logger.info(
                    "model_selected",
                    model_preference=str(requested),
                    client="byteplus_ark",
                    model_id=self._settings.byteplus_ark_model_id,
                )
                return self._byteplus_ark_client, self._settings.byteplus_ark_model_id
            logger.warning(
                "model_client_not_available",
                model_preference=str(requested),
                client="byteplus_ark",
                byteplus_ark_api_key_set=bool(self._settings.byteplus_ark_api_key),
            )
            raise ModelUnavailable(self._settings.byteplus_ark_model_id)

        if requested == ModelPreference.NANO_BANANA_PRO:
            if self._gemini_client:
                logger.info(
                    "model_selected",
                    model_preference=str(requested),
                    client="gemini",
                    model_id=self._settings.gemini_model_id,
                )
                return self._gemini_client, self._settings.gemini_model_id
            logger.warning(
                "model_client_not_available",
                model_preference=str(requested),
                client="gemini",
                gemini_api_key_set=bool(self._settings.gemini_api_key),
            )
            raise ModelUnavailable(self._settings.gemini_model_id)

        if requested == ModelPreference.MINIMAX:
            if self._minimax_client:
                logger.info(
                    "model_selected",
                    model_preference=str(requested),
                    client="minimax",
                    model_id=self._settings.minimax_model_id,
                )
                return self._minimax_client, self._settings.minimax_model_id
            logger.warning(
                "model_client_not_available",
                model_preference=str(requested),
                client="minimax",
                minimax_api_key_set=bool(self._settings.minimax_api_key),
            )
            raise ModelUnavailable(self._settings.minimax_model_id)

        logger.info(
            "model_selected",
            model_preference=str(requested),
            client="bedrock",
            model_id=self._settings.bedrock_model_id,
        )
        return self._bedrock_client, self._settings.bedrock_model_id

    def _generate_images(self, state: PipelineState) -> dict:
        request: GenerateRequest = state["request"]
        model_id = self._settings.bedrock_model_id
        client = None

        start_time = time.monotonic()

        has_ref_images = (
            (request.reference_images and len(request.reference_images) > 0)
            or request.reference_image_base64
        )

        compositing_mode = state.get("compositing_mode", False)
        aspect_ratio = state.get("aspect_ratio", "1:1")
        width = state["resolved_width"]
        height = state["resolved_height"]

        def _attempt_generation(client_to_use) -> list[GeneratedImageResult]:
            overlay_specs = state.get("composite_overlay_specs", [])
            if compositing_mode and overlay_specs:
                # Generate ONLY the backdrop; overlays composited pixel-perfect.
                logger.info(
                    "compositing_mode_generate_backgrounds",
                    request_id=state.get("request_id"),
                    overlay_count=len(overlay_specs),
                )

                background_results = client_to_use.generate_images(
                    prompt=state["final_prompt"],
                    negative_prompt=state.get("final_negative_prompt"),
                    width=width,
                    height=height,
                    number_of_images=request.image_config.number_of_images,
                    quality=request.image_config.quality.value,
                    cfg_scale=self._settings.bedrock_cfg_scale_default,
                    aspect_ratio=aspect_ratio,
                )

                background_b64_list = [
                    base64.b64encode(r.image_data).decode("utf-8")
                    for r in background_results
                ]

                overlays = [
                    OverlaySpec(
                        base64_data=s["base64_data"],
                        position=s["position"],
                        size_pct=s["size_pct"],
                        margin_pct=s["margin_pct"],
                        auto_remove_bg=s.get("auto_remove_bg", False),
                        drop_shadow=s.get("drop_shadow", False),
                    )
                    for s in overlay_specs
                ]

                composited_bytes_list = composite_batch(
                    background_b64_list,
                    overlays,
                    width,
                    height,
                )

                results_local = [
                    GeneratedImageResult(
                        image_data=img_bytes,
                        width=width,
                        height=height,
                    )
                    for img_bytes in composited_bytes_list
                ]

                logger.info(
                    "compositing_complete",
                    request_id=state.get("request_id"),
                    images_count=len(results_local),
                )
                return results_local

            if request.task_type == TaskType.IMAGE_VARIATION and has_ref_images:
                variation_kwargs: dict = {
                    "prompt": state["final_prompt"],
                    "negative_prompt": state.get("final_negative_prompt"),
                    "width": width,
                    "height": height,
                    "number_of_images": request.image_config.number_of_images,
                    "quality": request.image_config.quality.value,
                    "cfg_scale": self._settings.bedrock_cfg_scale_default,
                    "similarity_strength": request.similarity_strength,
                    "aspect_ratio": aspect_ratio,
                }

                is_gemini = isinstance(client_to_use, GeminiImageClient)

                if is_gemini and request.reference_images:
                    variation_kwargs["reference_images"] = request.reference_images
                else:
                    ref_b64 = (
                        request.reference_images[0]
                        if request.reference_images
                        else request.reference_image_base64
                    )
                    variation_kwargs["reference_image_b64"] = ref_b64

                return client_to_use.generate_image_variation(**variation_kwargs)

            return client_to_use.generate_images(
                prompt=state["final_prompt"],
                negative_prompt=state.get("final_negative_prompt"),
                width=width,
                height=height,
                number_of_images=request.image_config.number_of_images,
                quality=request.image_config.quality.value,
                cfg_scale=self._settings.bedrock_cfg_scale_default,
                aspect_ratio=aspect_ratio,
            )

        results: list[GeneratedImageResult] = []

        try:
            client, model_id = self._select_client(request)
            results = _attempt_generation(client)
        except ModelUnavailable as e:
            requested_preference = str(request.model_preference)
            effective_model_id = e.details.get("model_id", model_id)

            # If the requested Gemini model is unavailable, fall back to Bedrock.
            if request.model_preference == ModelPreference.NANO_BANANA_PRO and self._bedrock_client:
                logger.warning(
                    "gemini_model_unavailable_falling_back",
                    request_id=state.get("request_id"),
                    requested_model_preference=requested_preference,
                    from_model_id=effective_model_id,
                    to_model_id=self._settings.bedrock_model_id,
                )
                try:
                    client = self._bedrock_client
                    model_id = self._settings.bedrock_model_id
                    results = _attempt_generation(client)
                except AppError as fallback_error:
                    logger.error(
                        "generation_failed_after_fallback",
                        request_id=state.get("request_id"),
                        requested_model_preference=requested_preference,
                        error_code=fallback_error.code,
                        error_message=fallback_error.message,
                        model_used=fallback_error.details.get("model_id", model_id),
                    )
                    return {
                        "generated_images": [],
                        "generation_time_ms": int((time.monotonic() - start_time) * 1000),
                        "model_used": fallback_error.details.get("model_id", model_id),
                        "error_code": fallback_error.code,
                        "error_message": fallback_error.message,
                        "error_details": fallback_error.details,
                    }
            else:
                logger.error(
                    "generation_failed",
                    request_id=state.get("request_id"),
                    requested_model_preference=requested_preference,
                    error_code=e.code,
                    error_message=e.message,
                    model_used=effective_model_id,
                )
                return {
                    "generated_images": [],
                    "generation_time_ms": int((time.monotonic() - start_time) * 1000),
                    "model_used": effective_model_id,
                    "error_code": e.code,
                    "error_message": e.message,
                    "error_details": e.details,
                }
        except AppError as e:
            requested_preference = str(request.model_preference)
            effective_model_id = e.details.get("model_id", model_id)
            logger.error(
                "generation_failed",
                request_id=state.get("request_id"),
                requested_model_preference=requested_preference,
                error_code=e.code,
                error_message=e.message,
                model_used=effective_model_id,
            )
            return {
                "generated_images": [],
                "generation_time_ms": int((time.monotonic() - start_time) * 1000),
                "model_used": effective_model_id,
                "error_code": e.code,
                "error_message": e.message,
                "error_details": e.details,
            }

        elapsed_ms = int((time.monotonic() - start_time) * 1000)

        logger.info(
            "images_generated",
            request_id=state.get("request_id"),
            images_count=len(results),
            elapsed_ms=elapsed_ms,
            model_used=model_id,
        )

        return {
            "generated_images": results,
            "generation_time_ms": elapsed_ms,
            "model_used": model_id,
        }

    def _review_and_watermark(self, state: PipelineState) -> dict:
        generated_images: list[GeneratedImageResult] = state.get("generated_images", [])
        request_id = state.get("request_id", "unknown")

        if not generated_images or state.get("error_code"):
            return {
                "review_passed": False,
                "review_approved_indices": [],
                "review_hard_failures": [],
                "review_soft_failures": [],
                "review_quality_score": 0,
            }

        images_bytes = [img.image_data for img in generated_images]
        content_tier = state.get("llm_classification_tier") or state.get("content_tier", 1)
        sub_category: str | None = None

        if self._claude_reviewer:
            review_result = self._claude_reviewer.review_batch(
                images=images_bytes,
                content_tier=content_tier,
                sub_category=sub_category,
            )
            approved_indices = review_result.approved_indices

            logger.info(
                "image_review_complete",
                request_id=request_id,
                total=len(images_bytes),
                approved=len(approved_indices),
                hard_failures=len(review_result.hard_failures),
                soft_failures=len(review_result.soft_failures),
                quality_score=review_result.quality_score,
            )

            if not review_result.passed:
                logger.warning(
                    "all_images_failed_review",
                    request_id=request_id,
                    hard_failures=review_result.hard_failures,
                )
                return {
                    "generated_images": [],
                    "review_passed": False,
                    "review_approved_indices": [],
                    "review_hard_failures": review_result.hard_failures,
                    "review_soft_failures": review_result.soft_failures,
                    "review_quality_score": review_result.quality_score,
                    "error_code": "GENERATION_FAILED",
                    "error_message": "All generated images failed post-generation safety review.",
                    "error_details": {"hard_failures": review_result.hard_failures},
                }

            approved_images = [generated_images[i] for i in approved_indices]
        else:
            logger.info(
                "image_review_skipped",
                request_id=request_id,
                reason="no_reviewer_configured",
            )
            approved_images = generated_images
            review_result = None

        approved_bytes = [img.image_data for img in approved_images]
        watermarked_bytes = watermark_batch(approved_bytes)

        watermarked_images = [
            GeneratedImageResult(
                image_data=wm_bytes,
                width=approved_images[i].width,
                height=approved_images[i].height,
            )
            for i, wm_bytes in enumerate(watermarked_bytes)
        ]

        logger.info(
            "watermark_complete",
            request_id=request_id,
            images_watermarked=len(watermarked_images),
        )

        return {
            "generated_images": watermarked_images,
            "review_passed": True,
            "review_approved_indices": list(range(len(watermarked_images))),
            "review_hard_failures": review_result.hard_failures if review_result else [],
            "review_soft_failures": review_result.soft_failures if review_result else [],
            "review_quality_score": review_result.quality_score if review_result else 0,
        }

    def _upload_to_s3(self, state: PipelineState) -> dict:
        generated_images = state.get("generated_images", [])
        request_id = state.get("request_id", "unknown")

        if not self._s3_store or not generated_images:
            return {"s3_results": []}

        try:
            image_bytes_list = [img.image_data for img in generated_images]
            s3_results = self._s3_store.upload_batch(image_bytes_list, request_id)

            logger.info(
                "s3_upload_batch_complete",
                request_id=request_id,
                uploaded_count=len(s3_results),
            )

            return {"s3_results": s3_results}
        except Exception as e:
            logger.error(
                "s3_upload_batch_failed",
                request_id=request_id,
                error=str(e),
            )
            return {"s3_results": []}

    @staticmethod
    def _should_continue_after_validation(state: PipelineState) -> str:
        return "continue" if state.get("is_valid") else "error"

    @staticmethod
    def _should_continue_after_guardrails(state: PipelineState) -> str:
        return "continue" if state.get("guardrail_passed") else "error"

    @staticmethod
    def _should_continue_after_llm_classify(state: PipelineState) -> str:
        return "continue" if state.get("llm_classification_passed", True) else "error"

    def _should_upload_to_s3(self, state: PipelineState) -> str:
        if state.get("error_code"):
            return "skip"
        if self._s3_store and state.get("generated_images"):
            return "upload"
        return "skip"

    async def run(self, request: GenerateRequest, request_id: str) -> PipelineState:
        """Execute the full image generation pipeline."""
        initial_state: PipelineState = {
            "request": request,
            "request_id": request_id,
            "is_valid": False,
            "content_tier": 1,
            "guardrail_passed": False,
            "prompt_filtered": False,
            "guardrail_modifications": [],
            "llm_classification_passed": True,
            "llm_classification_tier": 1,
            "llm_classification_rules": [],
            "llm_safety_injections": [],
            "generated_images": [],
            "generation_time_ms": 0,
            "model_used": self._settings.bedrock_model_id,
            "review_passed": False,
            "review_approved_indices": [],
            "review_hard_failures": [],
            "review_soft_failures": [],
            "review_quality_score": 0,
            "s3_results": [],
            "error_code": None,
            "error_message": None,
            "error_details": None,
            "compositing_mode": False,
        }

        logger.info("pipeline_start", request_id=request_id)

        result = await self._graph.ainvoke(initial_state)

        logger.info(
            "pipeline_complete",
            request_id=request_id,
            images_generated=len(result.get("generated_images", [])),
            has_error=result.get("error_code") is not None,
        )

        return result
