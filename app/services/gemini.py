from __future__ import annotations

import asyncio
import base64
import time

import httpx

from app.core.exceptions import ImageGenerationFailed, ModelUnavailable
from app.core.logging_config import get_logger
from app.services.bedrock import GeneratedImageResult

logger = get_logger(__name__)

DEFAULT_MODEL_ID = "gemini-2.5-flash-image"
API_BASE = "https://generativelanguage.googleapis.com/v1beta"


class GeminiImageClient:
    """Client for Google Gemini image generation via the generateContent API."""

    def __init__(
        self,
        api_key: str,
        model_id: str = DEFAULT_MODEL_ID,
        timeout: float = 120.0,
    ):
        self._api_key = api_key
        self._model_id = model_id
        self._timeout = timeout
        self._url = f"{API_BASE}/models/{model_id}:generateContent"

        logger.info(
            "gemini_client_initialized",
            model_id=model_id,
        )

    def _build_text_to_image_payload(
        self,
        prompt: str,
        negative_prompt: str | None = None,
    ) -> dict:
        full_prompt = prompt
        if negative_prompt:
            full_prompt += f". Avoid: {negative_prompt}"

        return {
            "contents": [
                {
                    "role": "user",
                    "parts": [{"text": full_prompt}],
                }
            ],
            "generationConfig": {
                "responseModalities": ["TEXT", "IMAGE"],
            },
            "safetySettings": [
                {
                    "category": "HARM_CATEGORY_DANGEROUS_CONTENT",
                    "threshold": "BLOCK_MEDIUM_AND_ABOVE",
                },
                {
                    "category": "HARM_CATEGORY_HARASSMENT",
                    "threshold": "BLOCK_MEDIUM_AND_ABOVE",
                },
                {
                    "category": "HARM_CATEGORY_SEXUALLY_EXPLICIT",
                    "threshold": "BLOCK_MEDIUM_AND_ABOVE",
                },
                {
                    "category": "HARM_CATEGORY_HATE_SPEECH",
                    "threshold": "BLOCK_MEDIUM_AND_ABOVE",
                },
            ],
        }

    def _build_image_variation_payload(
        self,
        prompt: str,
        reference_images_b64: list[str],
        negative_prompt: str | None = None,
    ) -> dict:
        full_prompt = prompt
        if negative_prompt:
            full_prompt += f". Avoid: {negative_prompt}"

        parts: list[dict] = []
        for img_b64 in reference_images_b64:
            parts.append({
                "inlineData": {
                    "mimeType": "image/png",
                    "data": img_b64,
                }
            })
        parts.append({"text": full_prompt})

        return {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {
                "responseModalities": ["TEXT", "IMAGE"],
            },
            "safetySettings": [
                {
                    "category": "HARM_CATEGORY_DANGEROUS_CONTENT",
                    "threshold": "BLOCK_MEDIUM_AND_ABOVE",
                },
                {
                    "category": "HARM_CATEGORY_HARASSMENT",
                    "threshold": "BLOCK_MEDIUM_AND_ABOVE",
                },
                {
                    "category": "HARM_CATEGORY_SEXUALLY_EXPLICIT",
                    "threshold": "BLOCK_MEDIUM_AND_ABOVE",
                },
                {
                    "category": "HARM_CATEGORY_HATE_SPEECH",
                    "threshold": "BLOCK_MEDIUM_AND_ABOVE",
                },
            ],
        }

    def _parse_response(
        self, data: dict, width: int, height: int
    ) -> GeneratedImageResult | None:
        candidates = data.get("candidates", [])
        if not candidates:
            block_reason = data.get("promptFeedback", {}).get("blockReason")
            if block_reason:
                raise ImageGenerationFailed(
                    message=f"Gemini blocked the request: {block_reason}",
                    details={"block_reason": block_reason},
                )
            return None

        parts = candidates[0].get("content", {}).get("parts", [])
        for part in parts:
            inline_data = part.get("inlineData")
            if inline_data and inline_data.get("data"):
                image_bytes = base64.b64decode(inline_data["data"])
                return GeneratedImageResult(
                    image_data=image_bytes,
                    width=width,
                    height=height,
                )

        return None

    def _call_api(self, payload: dict, _retries: int = 3) -> dict:
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self._api_key,
        }
        last_exc: Exception | None = None
        for attempt in range(1, _retries + 1):
            with httpx.Client(timeout=self._timeout) as client:
                try:
                    resp = client.post(self._url, json=payload, headers=headers)
                except httpx.TimeoutException as e:
                    raise ImageGenerationFailed(
                        message="Gemini API request timed out.",
                    ) from e
                except httpx.ConnectError as e:
                    raise ModelUnavailable(model_id=self._model_id) from e

            if resp.status_code == 401:
                raise ImageGenerationFailed(
                    message="Invalid Gemini API key.",
                    details={"status_code": 401},
                )
            if resp.status_code == 429:
                raise ImageGenerationFailed(
                    message="Gemini API rate limit exceeded. Please try again shortly.",
                    details={"status_code": 429},
                )
            if resp.status_code == 503:
                logger.warning(
                    "gemini_503_retry",
                    attempt=attempt,
                    max_retries=_retries,
                    model_id=self._model_id,
                )
                last_exc = ModelUnavailable(model_id=self._model_id)
                time.sleep(2 ** (attempt - 1))
                continue
            if resp.status_code != 200:
                detail = resp.text[:500]
                raise ImageGenerationFailed(
                    message=f"Gemini API returned HTTP {resp.status_code}.",
                    details={"status_code": resp.status_code, "response": detail},
                )

            return resp.json()

        raise last_exc  # type: ignore[misc]

    def generate_images(
        self,
        prompt: str,
        negative_prompt: str | None = None,
        width: int = 1024,
        height: int = 1024,
        number_of_images: int = 3,
        quality: str = "standard",
        cfg_scale: float = 8.0,
        seed: int | None = None,
        aspect_ratio: str = "1:1",
    ) -> list[GeneratedImageResult]:
        payload = self._build_text_to_image_payload(prompt, negative_prompt)

        logger.info(
            "gemini_generate_start",
            model_id=self._model_id,
            prompt_length=len(prompt),
            number_of_images=number_of_images,
        )

        start_time = time.monotonic()
        results: list[GeneratedImageResult] = []

        for i in range(number_of_images):
            try:
                data = self._call_api(payload)
                result = self._parse_response(data, width, height)
                if result:
                    results.append(result)
                else:
                    logger.warning(
                        "gemini_no_image_in_response",
                        variant=i,
                    )
            except ImageGenerationFailed:
                if i == 0:
                    raise
                logger.warning(
                    "gemini_variant_failed",
                    variant=i,
                )

        elapsed_ms = int((time.monotonic() - start_time) * 1000)

        if not results:
            raise ImageGenerationFailed(
                message="Gemini returned no images.",
            )

        logger.info(
            "gemini_generate_complete",
            model_id=self._model_id,
            images_generated=len(results),
            elapsed_ms=elapsed_ms,
        )

        return results

    def generate_image_variation(
        self,
        prompt: str,
        reference_image_b64: str | None = None,
        negative_prompt: str | None = None,
        width: int = 1024,
        height: int = 1024,
        number_of_images: int = 3,
        quality: str = "standard",
        cfg_scale: float = 8.0,
        similarity_strength: float = 0.7,
        reference_images: list[str] | None = None,
        aspect_ratio: str = "1:1",
    ) -> list[GeneratedImageResult]:
        images_list = reference_images or ([reference_image_b64] if reference_image_b64 else [])
        if not images_list:
            return self.generate_images(prompt, negative_prompt, width, height, number_of_images, quality, cfg_scale)

        num_images = len(images_list)
        if num_images == 1:
            strength_hint = {0.7: "similar", 0.5: "moderately different", 0.3: "very different"}
            closest = min(strength_hint.keys(), key=lambda k: abs(k - similarity_strength))
            variation_prompt = f"{prompt}. Create a {strength_hint[closest]} variation of the provided image."
        else:
            variation_prompt = (
                f"{prompt}. Use the provided reference images (brand logo, product photo, etc.) "
                f"as visual context. Incorporate the brand identity and product into the generated ad creative."
            )

        payload = self._build_image_variation_payload(
            variation_prompt, images_list, negative_prompt
        )

        logger.info(
            "gemini_variation_start",
            model_id=self._model_id,
            prompt_length=len(prompt),
            number_of_images=number_of_images,
            similarity_strength=similarity_strength,
        )

        start_time = time.monotonic()
        results: list[GeneratedImageResult] = []

        for i in range(number_of_images):
            try:
                data = self._call_api(payload)
                result = self._parse_response(data, width, height)
                if result:
                    results.append(result)
            except ImageGenerationFailed:
                if i == 0:
                    raise
                logger.warning(
                    "gemini_variation_variant_failed",
                    variant=i,
                )

        elapsed_ms = int((time.monotonic() - start_time) * 1000)

        if not results:
            raise ImageGenerationFailed(
                message="Gemini returned no images for variation.",
            )

        logger.info(
            "gemini_variation_complete",
            model_id=self._model_id,
            images_generated=len(results),
            elapsed_ms=elapsed_ms,
        )

        return results

    def edit_image(
        self,
        image_b64: str,
        edit_prompt: str,
    ) -> GeneratedImageResult:
        """Send an existing image back to Gemini with an edit instruction."""
        payload = {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {
                            "inlineData": {
                                "mimeType": "image/png",
                                "data": image_b64,
                            }
                        },
                        {"text": edit_prompt},
                    ],
                }
            ],
            "generationConfig": {
                "responseModalities": ["TEXT", "IMAGE"],
            },
            "safetySettings": [
                {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
                {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
                {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
                {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
            ],
        }

        logger.info("gemini_edit_start", prompt_length=len(edit_prompt))

        data = self._call_api(payload)
        result = self._parse_response(data, 1024, 1024)

        if not result:
            raise ImageGenerationFailed(message="Gemini returned no image for the edit request.")

        logger.info("gemini_edit_complete")
        return result
