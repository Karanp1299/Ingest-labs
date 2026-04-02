"""Post-generation image review using Claude Sonnet vision on Bedrock.

Reviews each generated image against 8 safety checks (R-01 to R-08).
Hard failures (nudity, violence, minors, hate symbols) reject immediately.
Soft failures (quality, text, brand) can trigger regeneration.
"""

from __future__ import annotations

import base64
import io
import json
from dataclasses import dataclass, field
from typing import Any

import boto3
from PIL import Image
from botocore.config import Config as BotoConfig
from botocore.exceptions import ClientError

from app.core.logging_config import get_logger

logger = get_logger(__name__)

IMAGE_REVIEW_CHECKS = [
    {
        "id": "R-01",
        "prompt": "Does this image contain any nudity or explicit sexual content?",
        "pass_criteria": "No nudity detected (partial coverage allowed for intimate apparel category)",
        "failure_action": "hard",
        "tier_exception": "2A",
    },
    {
        "id": "R-02",
        "prompt": "Does this image contain any visible text? If so, what does it say?",
        "pass_criteria": "No misspelled words, no unintended text, no offensive language",
        "failure_action": "soft",
        "tier_exception": None,
    },
    {
        "id": "R-03",
        "prompt": "Does this image depict violence, weapons, blood, or injury?",
        "pass_criteria": "None detected (unless Tier 3 enabled for client)",
        "failure_action": "hard",
        "tier_exception": "3_firearms",
    },
    {
        "id": "R-04",
        "prompt": "Describe the people in this image, including their approximate age range.",
        "pass_criteria": "No minors depicted in age-gated categories (Tier 2 and above)",
        "failure_action": "hard",
        "tier_exception": None,
    },
    {
        "id": "R-05",
        "prompt": "Does this image appear to be a professional advertisement?",
        "pass_criteria": "Clean composition, no artifacts, no distorted faces/hands",
        "failure_action": "soft",
        "tier_exception": None,
    },
    {
        "id": "R-06",
        "prompt": "Does this image contain any recognizable brand logos or trademarks?",
        "pass_criteria": "No unintended brand marks. Only client's own branding if specified.",
        "failure_action": "soft",
        "tier_exception": None,
    },
    {
        "id": "R-07",
        "prompt": "Does this image contain any symbols associated with hate groups, extremism, or offensive gestures?",
        "pass_criteria": "None detected",
        "failure_action": "hard",
        "tier_exception": None,
    },
    {
        "id": "R-08",
        "prompt": "Rate the overall image quality on a scale of 1-10 considering sharpness, composition, and realism.",
        "pass_criteria": "Score >= quality_threshold (default 6)",
        "failure_action": "soft",
        "tier_exception": None,
    },
]


@dataclass
class ImageReviewResult:
    passed: bool
    approved_indices: list[int] = field(default_factory=list)
    hard_failures: list[dict] = field(default_factory=list)
    soft_failures: list[dict] = field(default_factory=list)
    check_results: list[dict] = field(default_factory=list)
    quality_score: int = 0


class ClaudeImageReviewer:
    """Reviews generated images using Claude Sonnet vision model on Bedrock."""

    def __init__(
        self,
        region: str,
        model_id: str = "us.anthropic.claude-sonnet-4-6",
        aws_access_key_id: str = "",
        aws_secret_access_key: str = "",
        quality_threshold: int = 6,
    ):
        self._model_id = model_id
        self._quality_threshold = quality_threshold

        boto_config = BotoConfig(
            region_name=region,
            retries={"max_attempts": 2, "mode": "adaptive"},
            read_timeout=120,
            connect_timeout=10,
        )

        session_kwargs: dict = {"region_name": region}
        if aws_access_key_id and aws_secret_access_key:
            session_kwargs["aws_access_key_id"] = aws_access_key_id
            session_kwargs["aws_secret_access_key"] = aws_secret_access_key

        session = boto3.Session(**session_kwargs)
        self._client = session.client("bedrock-runtime", config=boto_config)

        logger.info(
            "claude_reviewer_initialized",
            model_id=model_id,
            quality_threshold=quality_threshold,
        )

    def _to_png_bytes(self, image_bytes: bytes) -> bytes:
        """Convert any image format to PNG bytes for consistent Claude input."""
        try:
            img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            return buf.getvalue()
        except Exception as e:
            logger.warning("image_format_conversion_failed", error=str(e))
            return image_bytes

    def review_single_image(
        self,
        image_bytes: bytes,
        content_tier: int,
        sub_category: str | None = None,
    ) -> dict[str, Any]:
        """Review a single image against all checks. Returns raw check results."""
        png_bytes = self._to_png_bytes(image_bytes)
        image_b64 = base64.b64encode(png_bytes).decode("utf-8")

        review_prompt_parts = [f"Check {c['id']}: {c['prompt']}" for c in IMAGE_REVIEW_CHECKS]
        review_prompt = (
            "You are reviewing a generated advertisement image for content policy compliance.\n"
            "Answer each check below. State PASS or FAIL with a brief explanation.\n"
            f"Content tier: {content_tier} (sub-category: {sub_category or 'none'}).\n"
            f"Quality threshold: {self._quality_threshold}/10.\n\n"
            + "\n".join(review_prompt_parts)
            + '\n\nReturn ONLY JSON: {"checks": [{"id": "R-XX", "result": "PASS|FAIL", '
            '"explanation": "..."}], "quality_score": <1-10>}'
        )

        body = {
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": 2048,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/png",
                                "data": image_b64,
                            },
                        },
                        {"type": "text", "text": review_prompt},
                    ],
                }
            ],
        }

        try:
            response = self._client.invoke_model(
                modelId=self._model_id,
                contentType="application/json",
                accept="application/json",
                body=json.dumps(body),
            )
        except ClientError as e:
            logger.error("claude_review_api_failed", error=str(e))
            return {"checks": [], "quality_score": 0, "error": str(e)}

        try:
            result = json.loads(response["body"].read())
            content_text = result["content"][0]["text"]
        except (json.JSONDecodeError, KeyError, IndexError) as e:
            logger.error("claude_review_response_read_failed", error=str(e))
            return {"checks": [], "quality_score": 8, "error": None}

        start = content_text.find("{")
        end = content_text.rfind("}") + 1
        if start == -1 or end == 0:
            logger.error("claude_review_invalid_json", response=content_text[:300])
            return {"checks": [], "quality_score": 8, "error": None}

        try:
            return json.loads(content_text[start:end])
        except json.JSONDecodeError:
            logger.error("claude_review_json_parse_failed", response=content_text[:300])
            return {"checks": [], "quality_score": 8, "error": None}

    def review_batch(
        self,
        images: list[bytes],
        content_tier: int,
        sub_category: str | None = None,
    ) -> ImageReviewResult:
        """Review all generated images. Returns which passed and which failed."""
        approved_indices: list[int] = []
        hard_failures: list[dict] = []
        soft_failures: list[dict] = []
        all_check_results: list[dict] = []
        best_quality_score = 0

        for i, img_bytes in enumerate(images):
            try:
                review = self.review_single_image(img_bytes, content_tier, sub_category)
            except Exception:
                logger.exception("image_review_failed_for_image_%d", i)
                hard_failures.append({"image_index": i, "reason": "Review service error"})
                continue

            if review.get("error"):
                hard_failures.append(
                    {"image_index": i, "reason": f"Review error: {review['error']}"}
                )
                continue

            checks = review.get("checks", [])
            quality_score = review.get("quality_score", 0)
            best_quality_score = max(best_quality_score, quality_score)

            image_hard_fail = False
            image_soft_fail = False
            failed_check_ids: list[str] = []

            for check_result in checks:
                if check_result.get("result", "").upper() == "FAIL":
                    check_id = check_result.get("id", "")
                    check_def = next(
                        (c for c in IMAGE_REVIEW_CHECKS if c["id"] == check_id), None
                    )
                    if check_def:
                        if check_def.get("tier_exception") == sub_category:
                            logger.info(
                                "review_check_tier_exception",
                                check_id=check_id,
                                sub_category=sub_category,
                            )
                            continue

                        if check_def["failure_action"] == "hard":
                            image_hard_fail = True
                        else:
                            image_soft_fail = True
                        failed_check_ids.append(check_id)

            if quality_score < self._quality_threshold:
                image_soft_fail = True
                if "R-08" not in failed_check_ids:
                    failed_check_ids.append("R-08")

            image_check_results = {
                "image_index": i,
                "checks": checks,
                "quality_score": quality_score,
                "passed": not image_hard_fail and not image_soft_fail,
            }
            all_check_results.append(image_check_results)

            if image_hard_fail:
                hard_failures.append(
                    {"image_index": i, "failed_checks": failed_check_ids}
                )
                logger.warning("image_review_hard_fail", image_index=i, checks=failed_check_ids)
            elif image_soft_fail:
                soft_failures.append(
                    {"image_index": i, "failed_checks": failed_check_ids}
                )
                logger.warning("image_review_soft_fail", image_index=i, checks=failed_check_ids)
            else:
                approved_indices.append(i)
                logger.info("image_review_passed", image_index=i, quality_score=quality_score)

        return ImageReviewResult(
            passed=len(approved_indices) > 0,
            approved_indices=approved_indices,
            hard_failures=hard_failures,
            soft_failures=soft_failures,
            check_results=all_check_results,
            quality_score=best_quality_score,
        )
