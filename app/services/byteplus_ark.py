from __future__ import annotations

import base64
import json
from typing import Any

import httpx

from app.core.exceptions import ImageGenerationFailed, ModelUnavailable
from app.core.logging_config import get_logger
from app.services.bedrock import GeneratedImageResult

logger = get_logger(__name__)

DEFAULT_MODEL_ID = "seedream-4-5-251128"
API_BASE = "https://ark.ap-southeast.bytepluses.com/api/v3"


class BytePlusArkClient:
    """Client for BytePlus Ark image generation (Seedream 4.5)."""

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
            "byteplus_ark_client_initialized",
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
        # Align the request shape with the BytePlus Ark examples you provided.
        full_prompt = prompt
        if negative_prompt:
            full_prompt += f". Avoid: {negative_prompt}"

        # Ark examples:
        # - single image: sequential_image_generation = "disabled", stream = false
        # - multiple images: sequential_image_generation = "auto", stream = true + max_images
        sequential_mode = "disabled" if number_of_images <= 1 else "auto"

        payload: dict[str, Any] = {
            "model": self._model_id,
            "prompt": full_prompt,
            "sequential_image_generation": sequential_mode,
            "response_format": "url",
            "size": "2K",
            "watermark": True,
        }

        if number_of_images > 1:
            payload["sequential_image_generation_options"] = {"max_images": number_of_images}

        # width/height/quality are intentionally ignored since the Ark API in your curl uses `size`.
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
        # Best-effort: Ark examples show `image: [url, ...]`. We send the uploaded image as base64.
        # (The front-end sends raw base64 without a data URL prefix.)
        full_prompt = prompt
        if negative_prompt:
            full_prompt += f". Avoid: {negative_prompt}"

        sequential_mode = "disabled" if number_of_images <= 1 else "auto"

        payload: dict[str, Any] = {
            "model": self._model_id,
            "prompt": full_prompt,
            "image": [f"data:image/png;base64,{reference_image_b64}"],
            "sequential_image_generation": sequential_mode,
            "response_format": "url",
            "size": "2K",
            "watermark": True,
        }

        if number_of_images > 1:
            payload["sequential_image_generation_options"] = {"max_images": number_of_images}

        return payload

    def _parse_response(self, data: dict) -> list[GeneratedImageResult]:
        results: list[GeneratedImageResult] = []

        if data.get("error"):
            error_code = data.get("error", {}).get("code", "unknown")
            error_msg = data.get("error", {}).get("message", "Unknown error")
            raise ImageGenerationFailed(
                message=f"BytePlus Ark API error: {error_msg}",
                details={"error_code": error_code},
            )

        images_container = data.get("data")

        # Ark responses vary by `stream` and `response_format`.
        # Normalize to a list of per-image objects.
        images_data: list[Any] = []
        if isinstance(images_container, list):
            images_data = images_container
        elif isinstance(images_container, dict):
            if isinstance(images_container.get("urls"), list):
                images_data = [{"url": u} for u in images_container["urls"]]
            elif isinstance(images_container.get("images"), list):
                images_data = images_container["images"]
            elif isinstance(images_container.get("url"), str):
                images_data = [{"url": images_container["url"]}]
            else:
                # Best-effort: find a list in the dict values.
                for v in images_container.values():
                    if isinstance(v, list) and v and isinstance(v[0], dict):
                        images_data = v
                        break
                    if isinstance(v, list) and v and isinstance(v[0], str):
                        images_data = [{"url": x} for x in v]
                        break

        if not images_data:
            raise ImageGenerationFailed(
                message="No images in BytePlus Ark response",
                details={
                    "response_keys": list(data.keys()),
                    "data_type": type(images_container).__name__,
                    "response_preview": str(data)[:500],
                },
            )

        for idx, img_data in enumerate(images_data):
            if not isinstance(img_data, dict):
                logger.warning(
                    "byteplus_ark_unexpected_image_item_type",
                    index=idx,
                    item_type=type(img_data).__name__,
                )
                continue

            image_url = img_data.get("url") or img_data.get("image_url")
            b64_content = img_data.get("b64_json") or img_data.get("base64")

            image_bytes: bytes | None = None
            width, height = 1024, 1024

            size_str = img_data.get("size", "")
            if size_str and "x" in size_str:
                try:
                    parts = size_str.split("x")
                    width = int(parts[0])
                    height = int(parts[1])
                except (ValueError, IndexError):
                    pass
            else:
                width = img_data.get("width", 1024)
                height = img_data.get("height", 1024)

            if b64_content:
                try:
                    image_bytes = base64.b64decode(b64_content)
                except Exception as e:
                    logger.error("failed_to_decode_base64", index=idx, error=str(e))
            elif image_url:
                image_bytes = self._fetch_image_bytes_from_url(image_url)

            if image_bytes:
                results.append(
                    GeneratedImageResult(
                        image_data=image_bytes,
                        width=width,
                        height=height,
                    )
                )
                logger.info(
                    "image_extracted",
                    index=idx,
                    width=width,
                    height=height,
                    size_bytes=len(image_bytes),
                )
            else:
                logger.warning(
                    "no_image_data_found",
                    index=idx,
                    available_keys=list(img_data.keys()),
                )

        if not results:
            raise ImageGenerationFailed(
                message="Could not extract any valid images from BytePlus Ark response",
                details={"response_keys": list(data.keys()), "images_attempted": len(images_data)},
            )

        return results

    def _extract_partial_succeeded_urls_from_sse(
        self, raw_text: str
    ) -> list[tuple[str, int, int]]:
        """
        BytePlus Ark can return `stream: true` as an event-stream (SSE-like) body:
        event: image_generation.partial_succeeded
        data: {...}

        We parse every `data:` JSON line for partial_succeeded and return (url, width, height).
        """
        extracted: list[tuple[str, int, int]] = []
        for line in raw_text.splitlines():
            line = line.strip()
            if not line.startswith("data:"):
                continue
            payload = line[len("data:") :].strip()
            if not payload or payload == "[DONE]":
                continue
            try:
                obj = json.loads(payload)
            except json.JSONDecodeError:
                continue

            if not isinstance(obj, dict):
                continue
            if obj.get("type") != "image_generation.partial_succeeded":
                continue

            url = obj.get("url")
            size_str = obj.get("size", "")
            width, height = 1024, 1024
            if isinstance(size_str, str) and "x" in size_str:
                try:
                    w_str, h_str = size_str.split("x", 1)
                    width = int(w_str)
                    height = int(h_str)
                except (ValueError, TypeError):
                    pass

            if isinstance(url, str) and url:
                extracted.append((url, width, height))

        return extracted

    def _fetch_image_bytes_from_url(self, url: str) -> bytes | None:
        try:
            with httpx.Client(timeout=60.0, follow_redirects=True) as client:
                resp = client.get(url)
                if resp.status_code == 200:
                    logger.info(
                        "image_fetched_from_url",
                        url=url[:100],
                        size_bytes=len(resp.content),
                    )
                    return resp.content
                logger.warning(
                    "image_fetch_failed",
                    url=url[:100],
                    status_code=resp.status_code,
                )
        except Exception as e:
            logger.warning(
                "failed_to_fetch_image_from_url",
                url=url[:100],
                error=str(e),
            )
        return None

    def generate_images(
        self,
        prompt: str,
        width: int = 1024,
        height: int = 1024,
        number_of_images: int = 1,
        negative_prompt: str | None = None,
        quality: str = "standard",
        **kwargs,  # Accept extra params (cfg_scale, aspect_ratio, etc.)
    ) -> list[GeneratedImageResult]:
        url = f"{API_BASE}/images/generations"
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
            logger.error("byteplus_ark_connect_error", error=str(e), url=url)
            raise ModelUnavailable(model_id=self._model_id) from e
        except httpx.TimeoutException as e:
            logger.error("byteplus_ark_timeout", error=str(e), timeout=self._timeout)
            raise ImageGenerationFailed(
                message=f"BytePlus Ark request timed out after {self._timeout}s.",
            ) from e
        except httpx.HTTPError as e:
            logger.error("byteplus_ark_http_error", error=str(e), url=url)
            raise ImageGenerationFailed(
                message=f"BytePlus Ark HTTP error: {str(e)}",
                details={"error_type": "http_error"},
            ) from e
        except Exception as e:
            logger.error(
                "byteplus_ark_request_error",
                error=str(e),
                error_type=type(e).__name__,
            )
            raise ImageGenerationFailed(
                message=f"BytePlus Ark request failed: {str(e)}",
                details={"error_type": type(e).__name__},
            ) from e

        if resp.status_code == 401:
            raise ImageGenerationFailed(
                message="Invalid BytePlus Ark API key.",
                details={"status_code": 401},
            )
        if resp.status_code == 429:
            raise ImageGenerationFailed(
                message="BytePlus Ark rate limit exceeded. Please try again shortly.",
                details={"status_code": 429},
            )
        if resp.status_code != 200:
            detail = resp.text[:500]
            raise ImageGenerationFailed(
                message=f"BytePlus Ark API returned HTTP {resp.status_code}.",
                details={"status_code": resp.status_code, "response": detail},
            )

        # Ark with `stream: true` returns event-stream body, not JSON.
        try:
            data = resp.json()
        except Exception as e:
            raw_preview = resp.text[:800]
            partials = self._extract_partial_succeeded_urls_from_sse(resp.text)
            if not partials:
                logger.error(
                    "byteplus_ark_json_decode_failed_and_no_partials",
                    error=str(e),
                    response_preview=raw_preview,
                )
                raise ImageGenerationFailed(
                    message="BytePlus Ark returned non-JSON response and no partial images could be extracted.",
                    details={"response_preview": raw_preview},
                )

            results: list[GeneratedImageResult] = []
            for url, w, h in partials:
                img_bytes = self._fetch_image_bytes_from_url(url)
                if img_bytes:
                    results.append(GeneratedImageResult(image_data=img_bytes, width=w, height=h))

            logger.info(
                "byteplus_ark_text_to_image_complete_sse",
                model=self._model_id,
                images_generated=len(results),
                partials_found=len(partials),
            )

            if not results:
                raise ImageGenerationFailed(
                    message="BytePlus Ark SSE parsing succeeded but URLs could not be fetched.",
                    details={"partials_found": len(partials)},
                )
            return results

        images_container = data.get("data")
        images_count = 0
        if isinstance(images_container, list):
            images_count = len(images_container)
        elif isinstance(images_container, dict):
            urls = images_container.get("urls")
            if isinstance(urls, list):
                images_count = len(urls)
            else:
                images = images_container.get("images")
                images_count = len(images) if isinstance(images, list) else 0

        logger.info(
            "byteplus_ark_text_to_image_complete",
            model=self._model_id,
            images_generated=images_count,
            data_type=type(images_container).__name__,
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
        url = f"{API_BASE}/images/generations"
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
            logger.error("byteplus_ark_connect_error", error=str(e), url=url)
            raise ModelUnavailable(model_id=self._model_id) from e
        except httpx.TimeoutException as e:
            logger.error("byteplus_ark_timeout", error=str(e), timeout=self._timeout)
            raise ImageGenerationFailed(
                message=f"BytePlus Ark request timed out after {self._timeout}s.",
            ) from e
        except httpx.HTTPError as e:
            logger.error("byteplus_ark_http_error", error=str(e), url=url)
            raise ImageGenerationFailed(
                message=f"BytePlus Ark HTTP error: {str(e)}",
                details={"error_type": "http_error"},
            ) from e
        except Exception as e:
            logger.error(
                "byteplus_ark_request_error",
                error=str(e),
                error_type=type(e).__name__,
            )
            raise ImageGenerationFailed(
                message=f"BytePlus Ark request failed: {str(e)}",
                details={"error_type": type(e).__name__},
            ) from e

        if resp.status_code == 401:
            raise ImageGenerationFailed(
                message="Invalid BytePlus Ark API key.",
                details={"status_code": 401},
            )
        if resp.status_code == 429:
            raise ImageGenerationFailed(
                message="BytePlus Ark rate limit exceeded. Please try again shortly.",
                details={"status_code": 429},
            )
        if resp.status_code != 200:
            detail = resp.text[:500]
            raise ImageGenerationFailed(
                message=f"BytePlus Ark API returned HTTP {resp.status_code}.",
                details={"status_code": resp.status_code, "response": detail},
            )

        # Variation may also stream; reuse the same JSON->SSE parsing strategy.
        try:
            data = resp.json()
        except Exception as e:
            raw_preview = resp.text[:800]
            partials = self._extract_partial_succeeded_urls_from_sse(resp.text)
            if not partials:
                logger.error(
                    "byteplus_ark_variation_json_decode_failed_and_no_partials",
                    error=str(e),
                    response_preview=raw_preview,
                )
                raise ImageGenerationFailed(
                    message="BytePlus Ark returned non-JSON response for variation and no partial images could be extracted.",
                    details={"response_preview": raw_preview},
                )

            results: list[GeneratedImageResult] = []
            for url, w, h in partials:
                img_bytes = self._fetch_image_bytes_from_url(url)
                if img_bytes:
                    results.append(GeneratedImageResult(image_data=img_bytes, width=w, height=h))

            logger.info(
                "byteplus_ark_variation_complete_sse",
                model=self._model_id,
                images_generated=len(results),
                partials_found=len(partials),
            )
            if not results:
                raise ImageGenerationFailed(
                    message="BytePlus Ark variation SSE parsing succeeded but URLs could not be fetched.",
                    details={"partials_found": len(partials)},
                )
            return results

        logger.info(
            "byteplus_ark_image_to_image_complete",
            model=self._model_id,
            images_generated=len(data.get("data", [])),
        )
        return self._parse_response(data)

