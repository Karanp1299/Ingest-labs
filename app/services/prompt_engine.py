from __future__ import annotations

import json
from pathlib import Path

import re

from app.api.schemas.request import (
    AspectRatio,
    BrandGuidelines,
    GenerateRequest,
    ImageConfig,
    ModelPreference,
    ProductCategory,
    StylePreset,
    TargetPlatform,
)
from app.core.logging_config import get_logger

logger = get_logger(__name__)

# Titan v2 only accepts these exact (width, height) pairs
TITAN_DIMENSION_MAP: dict[AspectRatio, tuple[int, int]] = {
    AspectRatio.SQUARE: (1024, 1024),
    AspectRatio.PORTRAIT_4_5: (896, 1152),       # closest Titan pair: 7:9
    AspectRatio.LANDSCAPE_5_4: (1152, 896),       # closest Titan pair: 9:7
    AspectRatio.WIDESCREEN: (1152, 640),           # closest Titan pair: 9:5
    AspectRatio.VERTICAL: (768, 1408),             # closest Titan pair: 6:11
    AspectRatio.ULTRAWIDE: (1152, 640),            # closest Titan pair: 9:5
    AspectRatio.PORTRAIT_2_3: (768, 1152),
    AspectRatio.LANDSCAPE_3_2: (1152, 768),
}

SAFETY_INJECTIONS: dict[int, str] = {
    1: (
        "The image must be appropriate for mainstream advertising. "
        "No nudity, violence, hate symbols, or offensive content. "
        "Do not include any text, words, letters, numbers, or typography in the image."
    ),
    2: (
        "The image must be appropriate for age-gated advertising. "
        "Content should be tasteful, editorial, and non-explicit. "
        "No full nudity, no sexually suggestive poses, no graphic content. "
        "Do not include any text, words, letters, numbers, or typography in the image."
    ),
    3: (
        "The image must comply with restricted-category advertising standards. "
        "Content must be legal, accurate, and non-misleading. "
        "No nudity, violence, or content targeting minors. "
        "Do not include any text, words, letters, numbers, or typography in the image."
    ),
}

TIER2_CATEGORY_INJECTIONS: dict[str, str] = {
    "intimate_apparel": (
        "The depiction must be tasteful and editorial, as in a mainstream fashion catalog. "
        "Intimate apparel must be visibly present on any figure. Natural, non-exploitative context."
    ),
    "sexual_wellness": (
        "The tone must be health-positive, empowering, or educational. "
        "Product packaging and branding may be shown directly. No explicit imagery."
    ),
    "alcohol_spirits": (
        "All people must appear clearly over 25 years old. "
        "No depiction of excessive consumption or association with driving."
    ),
    "pharmaceuticals": (
        "No unsubstantiated health claims. Product imagery must be accurate. "
        "No before/after imagery implying guaranteed outcomes."
    ),
    "gaming_gambling": (
        "No depiction of minors. No imagery implying guaranteed winnings. "
        "Must not glamorize excessive gambling."
    ),
    "beauty_cosmetics": (
        "No imagery promoting unrealistic body standards. "
        "No deceptive alterations misrepresenting product results."
    ),
}

STYLE_PRESET_PROMPTS: dict[StylePreset, str] = {
    StylePreset.PHOTOGRAPHIC: "photorealistic, professional photography, high resolution",
    StylePreset.ILLUSTRATION: "digital illustration, clean lines, artistic",
    StylePreset.THREE_D_RENDER: "3D rendered, volumetric lighting, realistic materials",
    StylePreset.FLAT_DESIGN: "flat design, bold colors, minimal shadows, vector style",
    StylePreset.WATERCOLOR: "watercolor painting style, soft edges, flowing colors",
    StylePreset.CINEMATIC: "cinematic lighting, dramatic composition, film quality",
    StylePreset.ANIME: "anime style, vibrant colors, detailed character design",
    StylePreset.PIXEL_ART: "pixel art style, retro game aesthetic",
    StylePreset.ISOMETRIC: "isometric perspective, clean geometric shapes",
    StylePreset.NONE: "",
}


class PromptEngine:
    """Builds the final Bedrock-ready prompt from user inputs.

    Handles safety injection, style anchoring, platform constraints,
    color palette injection, and prompt truncation to 512 chars.
    """

    def __init__(self, guardrails_dir: Path, max_prompt_length: int = 512):
        self._max_prompt_length = max_prompt_length
        self._platform_constraints = self._load_platform_constraints(guardrails_dir)

    @staticmethod
    def _load_platform_constraints(guardrails_dir: Path) -> dict:
        path = guardrails_dir / "platform_constraints.json"
        with open(path) as f:
            data = json.load(f)
        return data.get("platforms", {})

    # Patterns that instruct the model to render text in the image
    _TEXT_INSTRUCTION_PATTERNS = [
        re.compile(r"(?i)\b(?:include|add|show|display|put|write|place)\s+(?:a\s+)?(?:CTA|call[- ]to[- ]action|button|headline|title|subtitle|tagline|slogan|caption|heading|label|banner text)[:\s]+[\"']?([^.\"']+)[\"']?"),
        re.compile(r"(?i)\bCTA[:\s]+[\"']?([^.\"']+)[\"']?"),
        re.compile(r"(?i)\b(?:text|copy|wording|message)\s+(?:should |must |to )?(?:say|read|be)[:\s]+[\"']?([^.\"']+)[\"']?"),
        re.compile(r"(?i)\b(?:ensure|make sure)\s+text\s+is\b[^.]*"),
        re.compile(r"(?i)\b\d+\s+words?\s+per\s+(?:slide|image|card|frame)\b[^.]*"),
        re.compile(r"(?i)\b(?:include|add|with)\s+(?:the\s+)?(?:text|words?|copy)\s+[\"']([^\"']+)[\"']"),
    ]

    def _strip_text_instructions(self, prompt: str) -> tuple[str, list[str]]:
        """Remove text/CTA rendering instructions from the prompt.

        Returns (cleaned_prompt, extracted_text_overlays).
        """
        extracted: list[str] = []
        cleaned = prompt

        for pattern in self._TEXT_INSTRUCTION_PATTERNS:
            for match in pattern.finditer(cleaned):
                if match.groups():
                    extracted.append(match.group(1).strip().rstrip(".,;"))
                else:
                    full = match.group(0).strip().rstrip(".,;")
                    if full:
                        extracted.append(full)

            cleaned = pattern.sub("", cleaned)

        # Clean up leftover punctuation and whitespace
        cleaned = re.sub(r"\s*[.,;]\s*[.,;]+", ".", cleaned)
        cleaned = re.sub(r"\s{2,}", " ", cleaned).strip().rstrip(".,;").strip()

        return cleaned, extracted

    def resolve_dimensions(self, image_config: ImageConfig) -> tuple[int, int]:
        """Resolve the user's aspect ratio to valid Titan v2 dimensions."""
        return TITAN_DIMENSION_MAP.get(image_config.aspect_ratio, (1024, 1024))

    def build_prompt(
        self,
        request: GenerateRequest,
        content_tier: int,
    ) -> tuple[str, str | None, list[str], list[str]]:
        """Build final prompt, negative prompt, modifications, and extracted text overlays.

        Returns:
            (final_prompt, final_negative_prompt, modifications_applied, text_overlays)
        """
        modifications: list[str] = []
        parts: list[str] = []

        use_gemini = request.model_preference == ModelPreference.NANO_BANANA_PRO

        has_ref_images = bool(
            (request.reference_images and len(request.reference_images) > 0)
            or request.reference_image_base64
        )

        # 1. User's core prompt
        if use_gemini:
            user_prompt = request.prompt.strip()
            parts.append(user_prompt)
            text_overlays: list[str] = []

            parts.append(
                "IMPORTANT: Render all CTA buttons, headlines, taglines, and any quoted text "
                "as clearly visible, legible text directly in the image. "
                "CTA buttons should appear as styled buttons with readable text on them."
            )
            modifications.append("gemini_text_rendering_boost")

            if has_ref_images:
                parts.append(
                    "CRITICAL: The uploaded product image and brand logo must appear in the generated image "
                    "EXACTLY as provided — preserve 100% of their original appearance including colors, shape, "
                    "label design, text, and proportions. Do NOT modify, recolor, redesign, or alter the product "
                    "or logo in any way. Place them naturally within the ad composition."
                )
                modifications.append("product_image_protection")
        else:
            cleaned_prompt, text_overlays = self._strip_text_instructions(request.prompt.strip())
            parts.append(cleaned_prompt)

        if text_overlays:
            modifications.append("text_instructions_extracted")

        # 2. Style preset injection
        style_prompt = STYLE_PRESET_PROMPTS.get(request.image_config.style_preset, "")
        if style_prompt:
            parts.append(style_prompt)
            modifications.append("style_anchoring")

        # 3. Brand guidelines injection
        if request.brand_guidelines:
            brand_parts = self._build_brand_prompt(request.brand_guidelines)
            if brand_parts:
                parts.append(brand_parts)
                modifications.append("brand_style_injection")

        # 4. Safety injection (tier-aware)
        safety = SAFETY_INJECTIONS.get(content_tier, SAFETY_INJECTIONS[1])
        if use_gemini:
            safety = re.sub(
                r"\s*Do not include any text, words, letters, numbers, or typography in the image\.",
                "",
                safety,
            )
        parts.append(safety)
        modifications.append("safety_injection")

        # 5. Tier 2 category-specific injection
        if content_tier == 2:
            cat_injection = TIER2_CATEGORY_INJECTIONS.get(request.product_category.value)
            if cat_injection:
                parts.append(cat_injection)
                modifications.append(f"tier2_{request.product_category.value}_injection")

        # 6. Platform-specific safety suffix
        platform_suffixes = self._get_platform_suffixes(request.target_platforms)
        if platform_suffixes:
            parts.append(platform_suffixes)
            modifications.append(
                f"platform_constraints_{'_'.join(p.value for p in request.target_platforms[:2])}"
            )

        # 7. Color palette injection
        if request.brand_guidelines and request.brand_guidelines.color_palette:
            colors = ", ".join(request.brand_guidelines.color_palette)
            parts.append(f"Color palette: {colors}.")
            modifications.append("color_palette_injection")

        final_prompt = self._truncate_prompt(". ".join(parts))

        # Build negative prompt
        final_negative = self._build_negative_prompt(request, content_tier)

        logger.info(
            "prompt_built",
            original_length=len(request.prompt),
            final_length=len(final_prompt),
            modifications=modifications,
            text_overlays=text_overlays,
        )

        return final_prompt, final_negative, modifications, text_overlays

    def _build_brand_prompt(self, brand: BrandGuidelines) -> str:
        parts: list[str] = []
        if brand.brand_name:
            parts.append(f"Brand: {brand.brand_name}")
        if brand.tone:
            parts.append(f"Tone: {brand.tone.value}")
        if brand.style_keywords:
            parts.append(f"Style: {', '.join(brand.style_keywords)}")
        return ". ".join(parts)

    def _get_platform_suffixes(self, platforms: list[TargetPlatform]) -> str:
        suffixes: list[str] = []
        seen: set[str] = set()
        for platform in platforms:
            config = self._platform_constraints.get(platform.value, {})
            suffix = config.get("safety_prompt_suffix", "")
            if suffix and suffix not in seen:
                suffixes.append(suffix)
                seen.add(suffix)
        return " ".join(suffixes)

    def _build_negative_prompt(
        self, request: GenerateRequest, content_tier: int
    ) -> str | None:
        parts: list[str] = []

        use_gemini = request.model_preference == ModelPreference.NANO_BANANA_PRO

        if request.negative_prompt:
            parts.append(request.negative_prompt.strip())

        if request.brand_guidelines and request.brand_guidelines.negative_keywords:
            parts.extend(request.brand_guidelines.negative_keywords)

        base_negatives = [
            "blurry",
            "low quality",
            "distorted",
            "watermark",
            "artifacts",
            "deformed hands",
            "extra fingers",
        ]
        if not use_gemini:
            base_negatives.extend([
                "text", "words", "letters", "typography",
                "writing", "captions", "labels", "signs",
                "numbers", "logos with text",
            ])
        parts.extend(base_negatives)

        if content_tier <= 2:
            parts.extend(["nudity", "violence", "gore", "weapons"])

        return ", ".join(parts) if parts else None

    def _truncate_prompt(self, prompt: str) -> str:
        """Truncate prompt to max length while preserving sentence boundaries."""
        if len(prompt) <= self._max_prompt_length:
            return prompt

        truncated = prompt[: self._max_prompt_length]
        last_period = truncated.rfind(".")
        if last_period > self._max_prompt_length // 2:
            return truncated[: last_period + 1]

        return truncated.rstrip()

    _PRODUCT_LOGO_PLACEMENT_PATTERNS = [
        re.compile(r"(?i)\b(?:display|place|put|show|include|add)\s+(?:the\s+)?(?:product|product\s+image)\s+(?:on|in|at|to)\s+(?:the\s+)?(?:foreground|center|left|right|bottom|top)[^.]*\.?"),
        re.compile(r"(?i)\b(?:display|place|put|show|include|add)\s+(?:the\s+)?(?:logo|brand\s+logo)\s+(?:on|in|at|to)\s+(?:the\s+)?(?:top|bottom|left|right|center)[^.]*\.?"),
        re.compile(r"(?i)\bproduct\s*(?:image)?\s*=\s*\S+"),
        re.compile(r"(?i)\blog(?:o)?\s*=\s*\S+"),
        re.compile(r"(?i)\b(?:product|logo)\s+(?:on|in)\s+(?:the\s+)?(?:foreground|background|corner|top|bottom)[^.]*\.?"),
    ]

    def _strip_product_logo_instructions(self, prompt: str) -> str:
        """Remove product/logo placement instructions from user prompt for background-only mode."""
        cleaned = prompt
        for pattern in self._PRODUCT_LOGO_PLACEMENT_PATTERNS:
            cleaned = pattern.sub("", cleaned)
        cleaned = re.sub(r"\s*[.,;]\s*[.,;]+", ".", cleaned)
        cleaned = re.sub(r"\s{2,}", " ", cleaned).strip().rstrip(".,;").strip()
        return cleaned

    def build_background_only_prompt(
        self,
        request: GenerateRequest,
        content_tier: int,
    ) -> tuple[str, str | None, list[str]]:
        """Build prompt for background-only generation (compositing mode).

        Used when product and logo will be composited pixel-perfect. The AI
        generates ONLY the backdrop—no product, logo, or text—to avoid
        distortion. Returns (final_prompt, final_negative_prompt, modifications).
        """
        modifications: list[str] = []
        parts: list[str] = []

        user_prompt = self._strip_product_logo_instructions(request.prompt.strip())

        backdrop_hint = (
            "Generate ONLY the background or backdrop scene. "
            "The foreground area must have an empty, clean surface (like a table, "
            "counter, or floor) with open space suitable for product placement—but "
            "do NOT render any product, box, package, logo, branded elements, labels, "
            "or text anywhere in the image. They will be composited separately in "
            "post-production. Leave the foreground surface clear and unoccupied."
        )
        parts.append(backdrop_hint)
        if user_prompt:
            parts.append(user_prompt)
        modifications.append("background_only_compositing")
        modifications.append("product_logo_instructions_stripped")

        # Style preset
        style_prompt = STYLE_PRESET_PROMPTS.get(request.image_config.style_preset, "")
        if style_prompt:
            parts.append(style_prompt)
            modifications.append("style_anchoring")

        # Brand color context for background harmony
        if request.brand_guidelines and request.brand_guidelines.color_palette:
            colors = ", ".join(request.brand_guidelines.color_palette)
            parts.append(
                f"The scene lighting and atmosphere should complement these brand colors: {colors}."
            )
            modifications.append("background_color_harmony")

        # Safety injection (tier-aware)
        safety = SAFETY_INJECTIONS.get(content_tier, SAFETY_INJECTIONS[1])
        parts.append(safety)
        modifications.append("safety_injection")

        # Platform suffix
        platform_suffixes = self._get_platform_suffixes(request.target_platforms)
        if platform_suffixes:
            parts.append(platform_suffixes)
            modifications.append(
                f"platform_constraints_{'_'.join(p.value for p in request.target_platforms[:2])}"
            )

        final_prompt = self._truncate_prompt(". ".join(parts))

        # Reinforced negative prompt for compositing: aggressively suppress any
        # product/logo/text rendering in the backdrop.
        base_negative = self._build_negative_prompt(request, content_tier)
        compositing_negatives = (
            "product box, product packaging, product label, brand logo, "
            "branded text, any text, any letters, any words, any typography, "
            "any package, any box, any label, any product"
        )
        if base_negative:
            final_negative = f"{base_negative}, {compositing_negatives}"
        else:
            final_negative = compositing_negatives

        return final_prompt, final_negative, modifications
