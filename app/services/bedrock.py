from __future__ import annotations

import base64
import json
import time
from dataclasses import dataclass

import boto3
from botocore.config import Config as BotoConfig
from botocore.exceptions import ClientError

from app.core.exceptions import ImageGenerationFailed, ModelUnavailable
from app.core.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class GeneratedImageResult:
    image_data: bytes
    width: int
    height: int
    seed: int | None = None


class BedrockImageClient:
    """Client for AWS Bedrock Amazon Nova Canvas image generation.

    Uses the Nova Canvas API format (amazon.nova-canvas-v1:0).
    Supports TEXT_IMAGE and IMAGE_VARIATION task types.
    """

    def __init__(
        self,
        region: str,
        model_id: str,
        aws_access_key_id: str = "",
        aws_secret_access_key: str = "",
    ):
        self._model_id = model_id

        boto_config = BotoConfig(
            region_name=region,
            retries={"max_attempts": 3, "mode": "adaptive"},
            read_timeout=300,
            connect_timeout=10,
        )

        session_kwargs: dict = {"region_name": region}
        if aws_access_key_id and aws_secret_access_key:
            session_kwargs["aws_access_key_id"] = aws_access_key_id
            session_kwargs["aws_secret_access_key"] = aws_secret_access_key

        session = boto3.Session(**session_kwargs)
        self._client = session.client("bedrock-runtime", config=boto_config)

        logger.info(
            "bedrock_client_initialized",
            region=region,
            model_id=model_id,
        )

    def _invoke(self, body: dict) -> dict:
        try:
            response = self._client.invoke_model(
                modelId=self._model_id,
                contentType="application/json",
                accept="application/json",
                body=json.dumps(body),
            )
        except ClientError as e:
            error_code = e.response["Error"]["Code"]
            error_message = e.response["Error"]["Message"]

            if error_code in ("AccessDeniedException", "ResourceNotFoundException"):
                logger.error(
                    "bedrock_model_unavailable",
                    model_id=self._model_id,
                    error_code=error_code,
                    error_message=error_message,
                )
                raise ModelUnavailable(model_id=self._model_id) from e

            logger.error(
                "bedrock_invoke_failed",
                model_id=self._model_id,
                error_code=error_code,
                error_message=error_message,
            )
            raise ImageGenerationFailed(
                message=f"Bedrock invocation failed: {error_message}",
                details={"error_code": error_code},
            ) from e

        result = json.loads(response["body"].read())

        if "error" in result and result["error"]:
            logger.warning(
                "bedrock_content_moderation",
                model_id=self._model_id,
                error=result["error"],
            )
            raise ImageGenerationFailed(
                message="Image generation was blocked by content moderation.",
                details={"bedrock_error": result["error"]},
            )

        return result

    def generate_images(
        self,
        prompt: str,
        negative_prompt: str | None = None,
        width: int = 1024,
        height: int = 1024,
        number_of_images: int = 3,
        quality: str = "standard",
        cfg_scale: float = 6.5,
        seed: int | None = None,
        aspect_ratio: str = "1:1",
    ) -> list[GeneratedImageResult]:
        text_params: dict = {"text": prompt[:1024]}
        if negative_prompt:
            text_params["negativeText"] = negative_prompt[:1024]

        image_config: dict = {
            "numberOfImages": min(number_of_images, 5),
            "quality": quality,
            "width": width,
            "height": height,
            "cfgScale": cfg_scale,
        }
        if seed is not None:
            image_config["seed"] = seed

        body = {
            "taskType": "TEXT_IMAGE",
            "textToImageParams": text_params,
            "imageGenerationConfig": image_config,
        }

        logger.info(
            "bedrock_invoke_start",
            model_id=self._model_id,
            prompt_length=len(prompt),
            width=width,
            height=height,
            number_of_images=number_of_images,
            quality=quality,
        )

        start_time = time.monotonic()
        result = self._invoke(body)
        elapsed_ms = int((time.monotonic() - start_time) * 1000)

        images_b64 = result.get("images", [])
        if not images_b64:
            raise ImageGenerationFailed(
                message="Nova Canvas returned no images.",
                details={"response_keys": list(result.keys())},
            )

        results: list[GeneratedImageResult] = []
        for img_b64 in images_b64:
            image_bytes = base64.b64decode(img_b64)
            results.append(
                GeneratedImageResult(
                    image_data=image_bytes,
                    width=width,
                    height=height,
                    seed=seed,
                )
            )

        logger.info(
            "bedrock_invoke_complete",
            model_id=self._model_id,
            images_generated=len(results),
            elapsed_ms=elapsed_ms,
        )

        return results

    def generate_image_variation(
        self,
        prompt: str,
        reference_image_b64: str,
        negative_prompt: str | None = None,
        width: int = 1024,
        height: int = 1024,
        number_of_images: int = 3,
        quality: str = "standard",
        cfg_scale: float = 6.5,
        similarity_strength: float = 1.0,
        aspect_ratio: str = "1:1",
    ) -> list[GeneratedImageResult]:
        """Generate image variations using Nova Canvas IMAGE_VARIATION task.

        Takes 1-5 reference images and a text prompt to guide the variation.
        """
        body = {
            "taskType": "IMAGE_VARIATION",
            "imageVariationParams": {
                "text": prompt[:1024],
                "negativeText": (negative_prompt or "")[:1024],
                "images": [reference_image_b64],
                "similarityStrength": max(0.2, min(1.0, similarity_strength)),
            },
            "imageGenerationConfig": {
                "numberOfImages": min(number_of_images, 5),
                "quality": quality,
                "width": width,
                "height": height,
                "cfgScale": cfg_scale,
            },
        }

        logger.info(
            "bedrock_variation_start",
            model_id=self._model_id,
            prompt_length=len(prompt),
            width=width,
            height=height,
            number_of_images=number_of_images,
            similarity_strength=similarity_strength,
        )

        start_time = time.monotonic()
        result = self._invoke(body)
        elapsed_ms = int((time.monotonic() - start_time) * 1000)

        images_b64 = result.get("images", [])
        if not images_b64:
            raise ImageGenerationFailed(
                message="Nova Canvas returned no images for variation.",
                details={"response_keys": list(result.keys())},
            )

        results: list[GeneratedImageResult] = []
        for img_b64 in images_b64:
            image_bytes = base64.b64decode(img_b64)
            results.append(
                GeneratedImageResult(
                    image_data=image_bytes,
                    width=width,
                    height=height,
                )
            )

        logger.info(
            "bedrock_variation_complete",
            model_id=self._model_id,
            images_generated=len(results),
            elapsed_ms=elapsed_ms,
        )

        return results
