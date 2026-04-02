"""Image compositing service for pixel-perfect overlay of reference images.

Fully config-driven: no hardcoded positions, sizes, or role-specific behavior.
Layout is loaded from guardrails/composite_layout.json and can be overridden
per-request via composite_layout in the API. All overlay processing flags
(auto_remove_bg, drop_shadow, z_order) are read from config.
"""

from __future__ import annotations

import base64
import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageFilter

from app.core.logging_config import get_logger

logger = get_logger(__name__)

_EDGE_SAMPLE_PX = 5


@dataclass
class OverlaySpec:
    """Spec for a single overlay. All behavior driven by config flags."""

    base64_data: str
    position: str
    size_pct: float
    margin_pct: float
    auto_remove_bg: bool = False
    drop_shadow: bool = False


def _has_real_alpha(img: Image.Image) -> bool:
    """Check if image actually uses its alpha channel (has non-trivial transparency)."""
    if img.mode != "RGBA":
        return False
    alpha = img.getchannel("A")
    extrema = alpha.getextrema()
    return extrema[0] < 250


def _detect_solid_bg_color(img: Image.Image, sample_px: int = _EDGE_SAMPLE_PX) -> tuple[int, ...] | None:
    """Sample the edges of the image to detect a uniform background color.

    Returns the average color if edge pixels are sufficiently uniform, else None.
    """
    w, h = img.size
    if w < sample_px * 3 or h < sample_px * 3:
        return None

    edge_pixels: list[tuple[int, ...]] = []
    for x in range(sample_px):
        for y in range(h):
            edge_pixels.append(img.getpixel((x, y))[:3])
    for x in range(w - sample_px, w):
        for y in range(h):
            edge_pixels.append(img.getpixel((x, y))[:3])
    for y in range(sample_px):
        for x in range(sample_px, w - sample_px):
            edge_pixels.append(img.getpixel((x, y))[:3])
    for y in range(h - sample_px, h):
        for x in range(sample_px, w - sample_px):
            edge_pixels.append(img.getpixel((x, y))[:3])

    if not edge_pixels:
        return None

    avg_r = sum(p[0] for p in edge_pixels) // len(edge_pixels)
    avg_g = sum(p[1] for p in edge_pixels) // len(edge_pixels)
    avg_b = sum(p[2] for p in edge_pixels) // len(edge_pixels)

    variance = sum(
        (p[0] - avg_r) ** 2 + (p[1] - avg_g) ** 2 + (p[2] - avg_b) ** 2
        for p in edge_pixels
    ) / len(edge_pixels)

    if variance < 800:
        return (avg_r, avg_g, avg_b)
    return None


def _remove_solid_background(img: Image.Image, bg_color: tuple[int, ...], tolerance: int = 40) -> Image.Image:
    """Remove a detected solid background color and replace with transparency."""
    img = img.convert("RGBA")
    data = img.getdata()
    new_data = []
    for pixel in data:
        r, g, b, a = pixel
        dist = abs(r - bg_color[0]) + abs(g - bg_color[1]) + abs(b - bg_color[2])
        if dist < tolerance:
            new_data.append((r, g, b, 0))
        elif dist < tolerance * 2:
            fade = max(0, min(255, int(255 * (dist - tolerance) / tolerance)))
            new_data.append((r, g, b, fade))
        else:
            new_data.append(pixel)
    img.putdata(new_data)
    return img


def _maybe_remove_bg(img: Image.Image) -> Image.Image:
    """Attempt to auto-detect and remove a solid background color.

    Only acts if the image has no real alpha and the edges share a uniform color.
    """
    if _has_real_alpha(img):
        return img

    bg_color = _detect_solid_bg_color(img)
    if bg_color is not None:
        logger.info("auto_removing_background", detected_bg_color=bg_color)
        return _remove_solid_background(img, bg_color)

    return img


def _add_drop_shadow(
    img: Image.Image, offset: tuple[int, int] = (8, 8), blur_radius: int = 10, opacity: int = 120
) -> Image.Image:
    """Add a drop shadow behind an RGBA image for natural depth."""
    alpha = img.getchannel("A")
    shadow_layer = Image.new("RGBA", img.size, (0, 0, 0, opacity))
    shadow_layer.putalpha(alpha)
    shadow_layer = shadow_layer.filter(ImageFilter.GaussianBlur(blur_radius))

    canvas_w = img.width + abs(offset[0]) + blur_radius * 2
    canvas_h = img.height + abs(offset[1]) + blur_radius * 2
    canvas = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))

    shadow_x = max(0, offset[0]) + blur_radius
    shadow_y = max(0, offset[1]) + blur_radius
    canvas.paste(shadow_layer, (shadow_x, shadow_y), shadow_layer)

    img_x = max(0, -offset[0]) + blur_radius
    img_y = max(0, -offset[1]) + blur_radius
    canvas.paste(img, (img_x, img_y), img)

    return canvas


def _decode_image(b64: str, auto_remove_bg: bool = False) -> Image.Image:
    """Decode base64 to PIL Image, optionally auto-removing solid backgrounds."""
    data = base64.b64decode(b64)
    img = Image.open(io.BytesIO(data)).convert("RGBA")
    if auto_remove_bg:
        img = _maybe_remove_bg(img)
    return img


def _encode_image(img: Image.Image, format: str = "PNG") -> bytes:
    """Encode PIL Image to PNG bytes."""
    buf = io.BytesIO()
    img.save(buf, format=format, optimize=True)
    return buf.getvalue()


def _compute_placement(
    position: str,
    img_width: int,
    img_height: int,
    canvas_width: int,
    canvas_height: int,
    margin_pct: float,
) -> tuple[int, int]:
    """Compute (x, y) for placing an image of given size on canvas.

    position: top_left, top_right, top_center, bottom_left, bottom_right,
              bottom_center, center_left, center_right, center,
              foreground_center, foreground_left, foreground_right
    """
    margin = int(min(canvas_width, canvas_height) * margin_pct)
    margin = max(0, margin)

    if "left" in position or position == "foreground_left":
        anchor_x = margin
    elif "right" in position or position == "foreground_right":
        anchor_x = canvas_width - img_width - margin
    else:
        anchor_x = (canvas_width - img_width) // 2

    if position.startswith("top"):
        anchor_y = margin
    elif position.startswith("bottom"):
        anchor_y = canvas_height - img_height - margin
    elif "foreground" in position:
        anchor_y = canvas_height - img_height - int(canvas_height * 0.08)
    else:
        anchor_y = (canvas_height - img_height) // 2

    x = max(0, min(anchor_x, canvas_width - img_width))
    y = max(0, min(anchor_y, canvas_height - img_height))
    return x, y


def load_layout_config(guardrails_dir: Path) -> dict[str, Any]:
    """Load composite layout from config file. No defaults in code."""
    path = guardrails_dir / "composite_layout.json"
    if not path.exists():
        raise FileNotFoundError(f"Composite layout config not found: {path}")
    with open(path) as f:
        data = json.load(f)
    return {k: v for k, v in data.items() if not k.startswith("_")}


def resolve_layout(
    guardrails_dir: Path,
    request_overrides: dict[str, Any] | None = None,
    prompt_hints: dict[str, str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Resolve final layout: config base + request overrides + prompt hints.

    Iterates over all roles defined in the config (not hardcoded). Request
    overrides and prompt hints are merged on top of config defaults.
    """
    base = load_layout_config(guardrails_dir)
    result: dict[str, dict[str, Any]] = {}

    for role, role_config in base.items():
        spec = dict(role_config)
        if request_overrides and role in request_overrides:
            spec.update(request_overrides[role])
        if prompt_hints and role in prompt_hints:
            spec["position"] = prompt_hints[role]
        result[role] = spec

    return result


def parse_placement_from_prompt(prompt: str) -> dict[str, str]:
    """Extract placement hints from user prompt. Returns {role: position}."""
    import re

    prompt_lower = prompt.lower()
    hints: dict[str, str] = {}

    logo_patterns = [
        (r"logo\s+(?:on|in|at)\s+(?:the\s+)?(top[- ]?left)", "top_left"),
        (r"logo\s+(?:on|in|at)\s+(?:the\s+)?(top[- ]?right)", "top_right"),
        (r"logo\s+(?:on|in|at)\s+(?:the\s+)?(bottom[- ]?left)", "bottom_left"),
        (r"logo\s+(?:on|in|at)\s+(?:the\s+)?(bottom[- ]?right)", "bottom_right"),
        (r"logo\s+(?:on|in|at)\s+(?:the\s+)?(top[- ]?center)", "top_center"),
        (r"logo\s+(?:on|in|at)\s+(?:the\s+)?(bottom[- ]?center)", "bottom_center"),
        (r"(?:top[- ]?left)\s+logo", "top_left"),
        (r"(?:top[- ]?right)\s+logo", "top_right"),
        (r"display\s+logo\s+(?:on\s+)?(?:the\s+)?(top[- ]?left)", "top_left"),
        (r"display\s+logo\s+(?:on\s+)?(?:the\s+)?(top[- ]?right)", "top_right"),
    ]

    for pattern, pos in logo_patterns:
        if re.search(pattern, prompt_lower):
            hints["logo"] = pos
            break

    product_patterns = [
        (r"product\s+(?:on|in)\s+(?:the\s+)?(foreground)", "foreground_center"),
        (r"product\s+(?:on|in)\s+(?:the\s+)?(left)", "foreground_left"),
        (r"product\s+(?:on|in)\s+(?:the\s+)?(right)", "foreground_right"),
        (r"product\s+(?:on|in)\s+(?:the\s+)?(center)", "foreground_center"),
        (r"(?:foreground|display)\s+product", "foreground_center"),
        (r"display\s+product\s+(?:on\s+)?(?:the\s+)?(foreground)", "foreground_center"),
        (r"display\s+product\s+(?:on\s+)?(?:the\s+)?(left)", "foreground_left"),
        (r"display\s+product\s+(?:on\s+)?(?:the\s+)?(right)", "foreground_right"),
    ]

    for pattern, pos in product_patterns:
        if re.search(pattern, prompt_lower):
            hints["product"] = pos
            break

    return hints


def composite_creative(
    background_b64: str,
    overlays: list[OverlaySpec],
    width: int,
    height: int,
) -> bytes:
    """Composite overlays onto background. Order = z-order (first = behind)."""
    bg = _decode_image(background_b64)
    if bg.size != (width, height):
        bg = bg.resize((width, height), Image.Resampling.LANCZOS)
    canvas = bg.convert("RGBA")

    for spec in overlays:
        img = _decode_image(spec.base64_data, auto_remove_bg=spec.auto_remove_bg)

        target_w = int(width * spec.size_pct)
        img_aspect = img.height / img.width if img.width else 1
        target_h = int(target_w * img_aspect)
        resized = img.resize((target_w, target_h), Image.Resampling.LANCZOS)

        if spec.drop_shadow:
            resized = _add_drop_shadow(resized)
            target_w, target_h = resized.size

        x, y = _compute_placement(
            spec.position,
            target_w,
            target_h,
            width,
            height,
            spec.margin_pct,
        )
        canvas.paste(resized, (x, y), resized)

    return _encode_image(canvas.convert("RGB"), "PNG")


def composite_batch(
    background_b64_list: list[str],
    overlays: list[OverlaySpec],
    width: int,
    height: int,
) -> list[bytes]:
    """Composite same overlays onto multiple backgrounds."""
    return [
        composite_creative(bg_b64, overlays, width, height)
        for bg_b64 in background_b64_list
    ]
