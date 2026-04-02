"""Invisible watermark embedding using LSB steganography.

Embeds "IngestLabs" into every generated image before delivery.
Uses Least Significant Bit modification — imperceptible to the human eye
but detectable via the verification endpoint.
"""

from __future__ import annotations

import io

from PIL import Image

from app.core.logging_config import get_logger

logger = get_logger(__name__)

WATERMARK_PAYLOAD = "IngestLabs"


def embed_watermark(image_bytes: bytes, payload: str = WATERMARK_PAYLOAD) -> bytes:
    """Embed an invisible watermark into image bytes using LSB steganography."""
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    pixels = img.load()
    width, height = img.size

    binary_payload = "".join(format(ord(c), "08b") for c in payload)
    length_header = format(len(binary_payload), "016b")
    full_payload = length_header + binary_payload

    if len(full_payload) > width * height * 3:
        logger.warning("watermark_image_too_small", payload_bits=len(full_payload))
        full_payload = full_payload[: width * height * 3]

    bit_idx = 0
    for y in range(height):
        for x in range(width):
            if bit_idx >= len(full_payload):
                break
            r, g, b = pixels[x, y]
            if bit_idx < len(full_payload):
                r = (r & ~1) | int(full_payload[bit_idx])
                bit_idx += 1
            if bit_idx < len(full_payload):
                g = (g & ~1) | int(full_payload[bit_idx])
                bit_idx += 1
            if bit_idx < len(full_payload):
                b = (b & ~1) | int(full_payload[bit_idx])
                bit_idx += 1
            pixels[x, y] = (r, g, b)
        if bit_idx >= len(full_payload):
            break

    output = io.BytesIO()
    img.save(output, format="PNG")
    return output.getvalue()


def detect_watermark(image_bytes: bytes) -> str | None:
    """Detect and extract watermark from image bytes. Returns payload or None."""
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    pixels = img.load()
    width, height = img.size

    bits: list[str] = []
    max_bits = 16 + 8 * 100
    for y in range(height):
        for x in range(width):
            r, g, b = pixels[x, y]
            bits.append(str(r & 1))
            bits.append(str(g & 1))
            bits.append(str(b & 1))
            if len(bits) >= max_bits:
                break
        if len(bits) >= max_bits:
            break

    if len(bits) < 16:
        return None

    length_bits = "".join(bits[:16])
    payload_length = int(length_bits, 2)

    if payload_length <= 0 or payload_length > len(bits) - 16:
        return None

    payload_bits = bits[16 : 16 + payload_length]
    chars = []
    for i in range(0, len(payload_bits), 8):
        byte = payload_bits[i : i + 8]
        if len(byte) == 8:
            chars.append(chr(int("".join(byte), 2)))

    result = "".join(chars)
    if result.startswith("Ingest"):
        return result
    return None


def watermark_batch(images_bytes: list[bytes]) -> list[bytes]:
    """Embed watermark into a batch of images. Falls back to original on error."""
    watermarked: list[bytes] = []
    for i, img_bytes in enumerate(images_bytes):
        try:
            wm_bytes = embed_watermark(img_bytes)
            watermarked.append(wm_bytes)
            logger.info("watermark_embedded", image_index=i, size_bytes=len(wm_bytes))
        except Exception:
            logger.exception("watermark_failed_using_original", image_index=i)
            watermarked.append(img_bytes)
    return watermarked
