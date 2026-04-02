from __future__ import annotations

import base64
import time
from typing import Any

import httpx

from app.core.exceptions import ImageGenerationFailed, ModelUnavailable
from app.core.logging_config import get_logger
from app.services.bedrock import GeneratedImageResult

logger = get_logger(__name__)

DEFAULT_MODEL_ID = "image-01"
API_BASE = "https://api.minimax.io/v1"


class MinimaxClient:
    """Client for Minimax image generation API."""

    def __init__(
        self,
        api_key: str,
        model_id: str = DEFAULT_MODEL_ID,
        timeout: float = 600.0,
    ):
        self._api_key = api_key
        self._model_id = model_id
        self._timeout = timeout
        self._headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

        logger.info(
            "minimax_client_initialized",
            model_id=model_id,
        )

    def _build_text_to_image_payload(
        self,
        prompt: str,
        width: int = 1024,
        height: int = 1024,
        number_of_images: int = 1,
        negative_prompt: str | None = None,
        quality: str = "standard",
    ) -> dict[str, Any]:
        """Build payload for text-to-image generation."""
        # Minimax uses aspect ratio string instead of width/height directly
        aspect_ratio = self._resolve_aspect_ratio(width, height)
        
        payload: dict[str, Any] = {
            "model": self._model_id,
            "prompt": prompt,
            "aspect_ratio": aspect_ratio,
            "n": number_of_images,
        }
        
        if negative_prompt:
            payload["negative_prompt"] = negative_prompt
            
        return payload

    def _build_image_to_image_payload(
        self,
        prompt: str,
        reference_image_b64: str,
        width: int = 1024,
        height: int = 1024,
        number_of_images: int = 1,
        negative_prompt: str | None = None,
        quality: str = "standard",
    ) -> dict[str, Any]:
        """Build payload for image-to-image variation."""
        aspect_ratio = self._resolve_aspect_ratio(width, height)

        payload: dict[str, Any] = {
            "model": self._model_id,
            "prompt": prompt,
            "aspect_ratio": aspect_ratio,
            "n": number_of_images,
            "subject_reference": [
                {
                    "type": "character",
                    "image_file": f"data:image/png;base64,{reference_image_b64}",
                }
            ],
        }

        if negative_prompt:
            payload["negative_prompt"] = negative_prompt

        return payload

    def _resolve_aspect_ratio(self, width: int, height: int) -> str:
        """Resolve width/height to Minimax aspect ratio."""
        ratio = width / height
        
        # Map common ratios
        if abs(ratio - 1.0) < 0.1:
            return "1:1"
        elif abs(ratio - 0.8) < 0.1:  # 4:5
            return "4:5"
        elif abs(ratio - 1.25) < 0.1:  # 5:4
            return "5:4"
        elif abs(ratio - 1.777) < 0.1:  # 16:9
            return "16:9"
        elif abs(ratio - 0.5625) < 0.1:  # 9:16
            return "9:16"
        elif abs(ratio - 0.667) < 0.1:  # 2:3
            return "2:3"
        elif abs(ratio - 1.5) < 0.1:  # 3:2
            return "3:2"
        else:
            return "1:1"  # Default

    def _parse_response(self, data: dict) -> list[GeneratedImageResult]:
        """Parse API response and extract image data."""
        results: list[GeneratedImageResult] = []

        # Check for error in response
        if data.get("error"):
            error_code = data.get("error", {}).get("code", "unknown")
            error_msg = data.get("error", {}).get("message", "Unknown error")
            raise ImageGenerationFailed(
                message=f"Minimax API error: {error_msg}",
                details={"error_code": error_code},
            )

        # Check for base_resp error (Minimax specific format)
        base_resp = data.get("base_resp", {})
        if base_resp.get("status_code") != 0:
            error_msg = base_resp.get("status_msg", "Unknown error")
            raise ImageGenerationFailed(
                message=f"Minimax API error: {error_msg}",
                details={"status_code": base_resp.get("status_code")},
            )

        # Extract images from response
        images_data = data.get("data", {}).get("image_urls", [])
        if not images_data:
            images_data = data.get("images", [])
        
        if not images_data:
            raise ImageGenerationFailed(
                message="No images in Minimax response",
                details={"response_keys": list(data.keys()), "response_preview": str(data)[:500]},
            )

        # Parse dimensions from aspect_ratio or use defaults
        width, height = 1024, 1024
        aspect_ratio = data.get("data", {}).get("aspect_ratio", "")
        if aspect_ratio and ":" in aspect_ratio:
            try:
                parts = aspect_ratio.split(":")
                w_ratio = int(parts[0])
                h_ratio = int(parts[1])
                # Use standard resolution based on ratio
                if w_ratio > h_ratio:
                    width = 1024
                    height = int(1024 * h_ratio / w_ratio)
                else:
                    height = 1024
                    width = int(1024 * w_ratio / h_ratio)
            except (ValueError, IndexError):
                pass

        for idx, img_url in enumerate(images_data):
            image_bytes = None
            
            if isinstance(img_url, str):
                # Fetch image from URL
                image_bytes = self._fetch_image_bytes_from_url(img_url)
            elif isinstance(img_url, dict):
                # Handle dict format with url key
                url = img_url.get("url") or img_url.get("image_url")
                if url:
                    image_bytes = self._fetch_image_bytes_from_url(url)
                # Try base64 if available
                b64_content = img_url.get("base64") or img_url.get("b64_json")
                if b64_content and not image_bytes:
                    try:
                        image_bytes = base64.b64decode(b64_content)
                    except Exception as e:
                        logger.error("failed_to_decode_base64", index=idx, error=str(e))
            
            if image_bytes:
                results.append(GeneratedImageResult(
                    image_data=image_bytes,
                    width=width,
                    height=height,
                ))
                logger.info("image_extracted", index=idx, width=width, height=height, size_bytes=len(image_bytes))
            else:
                logger.warning("no_image_data_found", index=idx, img_data_type=type(img_url).__name__)

        if not results:
            raise ImageGenerationFailed(
                message="Could not extract any valid images from Minimax response",
                details={"response_keys": list(data.keys()), "images_attempted": len(images_data)},
            )

        return results

    def _fetch_image_bytes_from_url(self, url: str) -> bytes | None:
        """Fetch image from URL and return raw bytes."""
        try:
            with httpx.Client(timeout=60.0, follow_redirects=True) as client:
                # Don't send auth header to pre-signed URLs
                resp = client.get(url)
                if resp.status_code == 200:
                    logger.info("image_fetched_from_url", url=url[:100], size_bytes=len(resp.content))
                    return resp.content
                else:
                    logger.warning("image_fetch_failed", url=url[:100], status_code=resp.status_code)
        except Exception as e:
            logger.warning("failed_to_fetch_image_from_url", url=url[:100], error=str(e))
        return None

    def generate_images(
        self,
        prompt: str,
        width: int = 1024,
        height: int = 1024,
        number_of_images: int = 1,
        negative_prompt: str | None = None,
        quality: str = "standard",
        **kwargs,  # Accept extra params
    ) -> list[GeneratedImageResult]:
        """Generate images from text prompt."""
        url = f"{API_BASE}/image_generation"
        payload = self._build_text_to_image_payload(
            prompt=prompt,
            width=width,
            height=height,
            number_of_images=number_of_images,
            negative_prompt=negative_prompt,
            quality=quality,
        )

        try:
            with httpx.Client(timeout=self._timeout, follow_redirects=True) as client:
                resp = client.post(url, json=payload, headers=self._headers)
        except httpx.ConnectError as e:
            logger.error("minimax_connect_error", error=str(e), url=url)
            raise ModelUnavailable(model_id=self._model_id) from e
        except httpx.TimeoutException as e:
            logger.error("minimax_timeout", error=str(e), timeout=self._timeout)
            raise ImageGenerationFailed(
                message=f"Minimax request timed out after {self._timeout}s.",
            ) from e
        except httpx.HTTPError as e:
            logger.error("minimax_http_error", error=str(e), url=url)
            raise ImageGenerationFailed(
                message=f"Minimax HTTP error: {str(e)}",
                details={"error_type": "http_error"},
            ) from e
        except Exception as e:
            logger.error("minimax_request_error", error=str(e), error_type=type(e).__name__)
            raise ImageGenerationFailed(
                message=f"Minimax request failed: {str(e)}",
                details={"error_type": type(e).__name__},
            ) from e

        if resp.status_code == 401:
            raise ImageGenerationFailed(
                message="Invalid Minimax API key.",
                details={"status_code": 401},
            )
        if resp.status_code == 429:
            raise ImageGenerationFailed(
                message="Minimax rate limit exceeded. Please try again shortly.",
                details={"status_code": 429},
            )
        if resp.status_code != 200:
            detail = resp.text[:500]
            raise ImageGenerationFailed(
                message=f"Minimax API returned HTTP {resp.status_code}.",
                details={"status_code": resp.status_code, "response": detail},
            )

        data = resp.json()
        logger.info(
            "minimax_text_to_image_complete",
            model=self._model_id,
            images_generated=len(data.get("data", {}).get("image_urls", [])),
        )
        return self._parse_response(data)

    def generate_image_variation(
        self,
        prompt: str,
        reference_image_b64: str,
        width: int = 1024,
        height: int = 1024,
        number_of_images: int = 1,
        negative_prompt: str | None = None,
        quality: str = "standard",
        **kwargs,  # Accept extra params
    ) -> list[GeneratedImageResult]:
        """Generate image variation from reference image."""
        url = f"{API_BASE}/image_generation"
        payload = self._build_image_to_image_payload(
            prompt=prompt,
            reference_image_b64=reference_image_b64,
            width=width,
            height=height,
            number_of_images=number_of_images,
            negative_prompt=negative_prompt,
            quality=quality,
        )

        try:
            with httpx.Client(timeout=self._timeout, follow_redirects=True) as client:
                resp = client.post(url, json=payload, headers=self._headers)
        except httpx.ConnectError as e:
            logger.error("minimax_connect_error", error=str(e), url=url)
            raise ModelUnavailable(model_id=self._model_id) from e
        except httpx.TimeoutException as e:
            logger.error("minimax_timeout", error=str(e), timeout=self._timeout)
            raise ImageGenerationFailed(
                message=f"Minimax request timed out after {self._timeout}s.",
            ) from e
        except httpx.HTTPError as e:
            logger.error("minimax_http_error", error=str(e), url=url)
            raise ImageGenerationFailed(
                message=f"Minimax HTTP error: {str(e)}",
                details={"error_type": "http_error"},
            ) from e
        except Exception as e:
            logger.error("minimax_request_error", error=str(e), error_type=type(e).__name__)
            raise ImageGenerationFailed(
                message=f"Minimax request failed: {str(e)}",
                details={"error_type": type(e).__name__},
            ) from e

        if resp.status_code == 401:
            raise ImageGenerationFailed(
                message="Invalid Minimax API key.",
                details={"status_code": 401},
            )
        if resp.status_code == 429:
            raise ImageGenerationFailed(
                message="Minimax rate limit exceeded. Please try again shortly.",
                details={"status_code": 429},
            )
        if resp.status_code != 200:
            detail = resp.text[:500]
            raise ImageGenerationFailed(
                message=f"Minimax API returned HTTP {resp.status_code}.",
                details={"status_code": resp.status_code, "response": detail},
            )

        data = resp.json()
        logger.info(
            "minimax_image_to_image_complete",
            model=self._model_id,
            images_generated=len(data.get("data", {}).get("image_urls", [])),
        )
        return self._parse_response(data)
