from __future__ import annotations

from enum import StrEnum
from typing import Annotated

from pydantic import BaseModel, Field


class ProductCategory(StrEnum):
    FOOD_BEVERAGE = "food_beverage"
    ELECTRONICS_TECHNOLOGY = "electronics_technology"
    FASHION_APPAREL = "fashion_apparel"
    HOME_FURNITURE = "home_furniture"
    AUTOMOTIVE = "automotive"
    TRAVEL_HOSPITALITY = "travel_hospitality"
    FITNESS_SPORTS = "fitness_sports"
    EDUCATION_SAAS = "education_saas"
    RETAIL_ECOMMERCE = "retail_ecommerce"
    ENTERTAINMENT_GENERAL = "entertainment_general"
    INTIMATE_APPAREL = "intimate_apparel"
    SEXUAL_WELLNESS = "sexual_wellness"
    ALCOHOL_SPIRITS = "alcohol_spirits"
    PHARMACEUTICALS = "pharmaceuticals"
    GAMING_GAMBLING = "gaming_gambling"
    BEAUTY_COSMETICS = "beauty_cosmetics"
    CANNABIS_CBD = "cannabis_cbd"
    FIREARMS_ACCESSORIES = "firearms_accessories"
    POLITICAL_ADVOCACY = "political_advocacy"
    CRYPTOCURRENCY_FINANCE = "cryptocurrency_finance"
    WEIGHT_LOSS = "weight_loss"
    OTHER = "other"


TIER_1_CATEGORIES: set[ProductCategory] = {
    ProductCategory.FOOD_BEVERAGE,
    ProductCategory.ELECTRONICS_TECHNOLOGY,
    ProductCategory.FASHION_APPAREL,
    ProductCategory.HOME_FURNITURE,
    ProductCategory.AUTOMOTIVE,
    ProductCategory.TRAVEL_HOSPITALITY,
    ProductCategory.FITNESS_SPORTS,
    ProductCategory.EDUCATION_SAAS,
    ProductCategory.RETAIL_ECOMMERCE,
    ProductCategory.ENTERTAINMENT_GENERAL,
    ProductCategory.OTHER,
}

TIER_2_CATEGORIES: set[ProductCategory] = {
    ProductCategory.INTIMATE_APPAREL,
    ProductCategory.SEXUAL_WELLNESS,
    ProductCategory.ALCOHOL_SPIRITS,
    ProductCategory.PHARMACEUTICALS,
    ProductCategory.GAMING_GAMBLING,
    ProductCategory.BEAUTY_COSMETICS,
}

TIER_3_CATEGORIES: set[ProductCategory] = {
    ProductCategory.CANNABIS_CBD,
    ProductCategory.FIREARMS_ACCESSORIES,
    ProductCategory.POLITICAL_ADVOCACY,
    ProductCategory.CRYPTOCURRENCY_FINANCE,
    ProductCategory.WEIGHT_LOSS,
}


def get_content_tier(category: ProductCategory) -> int:
    if category in TIER_1_CATEGORIES:
        return 1
    if category in TIER_2_CATEGORIES:
        return 2
    if category in TIER_3_CATEGORIES:
        return 3
    return 1


class TargetPlatform(StrEnum):
    META_FACEBOOK_FEED = "meta_facebook_feed"
    META_FACEBOOK_STORY = "meta_facebook_story"
    META_INSTAGRAM_FEED = "meta_instagram_feed"
    META_INSTAGRAM_STORY = "meta_instagram_story"
    META_INSTAGRAM_REEL = "meta_instagram_reel"
    GOOGLE_DISPLAY = "google_display"
    GOOGLE_DISCOVERY = "google_discovery"
    TIKTOK_FEED = "tiktok_feed"
    SNAPCHAT_AD = "snapchat_ad"
    LINKEDIN_FEED = "linkedin_feed"
    X_TIMELINE = "x_timeline"
    PINTEREST_PIN = "pinterest_pin"
    GENERIC = "generic"


class AspectRatio(StrEnum):
    SQUARE = "1:1"
    PORTRAIT_4_5 = "4:5"
    LANDSCAPE_5_4 = "5:4"
    WIDESCREEN = "16:9"
    VERTICAL = "9:16"
    ULTRAWIDE = "1.91:1"
    PORTRAIT_2_3 = "2:3"
    LANDSCAPE_3_2 = "3:2"


class StylePreset(StrEnum):
    PHOTOGRAPHIC = "photographic"
    ILLUSTRATION = "illustration"
    THREE_D_RENDER = "3d_render"
    FLAT_DESIGN = "flat_design"
    WATERCOLOR = "watercolor"
    CINEMATIC = "cinematic"
    ANIME = "anime"
    PIXEL_ART = "pixel_art"
    ISOMETRIC = "isometric"
    NONE = "none"


class QualityLevel(StrEnum):
    STANDARD = "standard"
    PREMIUM = "premium"


class CampaignType(StrEnum):
    PRODUCT_LAUNCH = "product_launch"
    BRAND_AWARENESS = "brand_awareness"
    RETARGETING = "retargeting"
    SEASONAL_PROMOTION = "seasonal_promotion"
    EVENT_PROMOTION = "event_promotion"
    LEAD_GENERATION = "lead_generation"
    APP_INSTALL = "app_install"
    OTHER = "other"


class CampaignObjective(StrEnum):
    BRAND_AWARENESS = "brand_awareness"
    REACH = "reach"
    ENGAGEMENT = "engagement"
    TRAFFIC = "traffic"
    CONVERSIONS = "conversions"
    APP_INSTALLS = "app_installs"
    VIDEO_VIEWS = "video_views"
    LEAD_GENERATION = "lead_generation"


class BrandTone(StrEnum):
    PREMIUM = "premium"
    PLAYFUL = "playful"
    BOLD = "bold"
    MINIMALIST = "minimalist"
    WARM = "warm"
    CORPORATE = "corporate"
    EDGY = "edgy"
    ELEGANT = "elegant"
    NATURAL = "natural"
    RETRO = "retro"
    FUTURISTIC = "futuristic"


class Gender(StrEnum):
    ALL = "all"
    MALE = "male"
    FEMALE = "female"
    NON_BINARY = "non_binary"


class ModelPreference(StrEnum):
    AUTO = "auto"
    STABILITY_ULTRA = "stability_ultra"
    NANO_BANANA_PRO = "nano_banana_pro"
    SEEDREAM_4_5 = "seedream_4_5"
    MINIMAX = "minimax"


class AgeRange(BaseModel):
    min: Annotated[int, Field(ge=13, le=65)] = 18
    max: Annotated[int, Field(ge=13, le=65)] = 65


class Campaign(BaseModel):
    name: Annotated[str, Field(max_length=200)] | None = None
    type: CampaignType | None = None
    objective: CampaignObjective | None = None


class TargetAudience(BaseModel):
    age_range: AgeRange | None = None
    gender: Gender = Gender.ALL
    locations: Annotated[list[str], Field(max_length=20)] | None = None
    interests: Annotated[list[Annotated[str, Field(max_length=50)]], Field(max_length=10)] | None = (
        None
    )


class BrandGuidelines(BaseModel):
    brand_name: Annotated[str, Field(max_length=100)] | None = None
    tone: BrandTone | None = None
    color_palette: Annotated[list[str], Field(max_length=6)] | None = None
    style_keywords: Annotated[list[str], Field(max_length=10)] | None = None
    negative_keywords: Annotated[list[str], Field(max_length=20)] | None = None
    logo_url: str | None = None
    include_logo: bool = False


class ImageConfig(BaseModel):
    aspect_ratio: AspectRatio = AspectRatio.SQUARE
    width: Annotated[int, Field(ge=512, le=1408)] | None = None
    height: Annotated[int, Field(ge=512, le=1408)] | None = None
    style_preset: StylePreset = StylePreset.PHOTOGRAPHIC
    number_of_images: Annotated[int, Field(ge=1, le=4)] = 3
    quality: QualityLevel = QualityLevel.STANDARD


class RequestMetadata(BaseModel):
    client_request_id: str | None = None
    session_id: str | None = None


class TaskType(StrEnum):
    TEXT_IMAGE = "TEXT_IMAGE"
    IMAGE_VARIATION = "IMAGE_VARIATION"


class LogoLayoutConfig(BaseModel):
    """Per-request logo placement override. All values optional."""

    position: str | None = None
    size_pct: Annotated[float, Field(ge=0.05, le=0.5)] | None = None
    margin_pct: Annotated[float, Field(ge=0.0, le=0.2)] | None = None


class ProductLayoutConfig(BaseModel):
    """Per-request product placement override. All values optional."""

    position: str | None = None
    size_pct: Annotated[float, Field(ge=0.1, le=0.9)] | None = None
    margin_pct: Annotated[float, Field(ge=0.0, le=0.2)] | None = None


class CompositeLayoutConfig(BaseModel):
    """Optional per-request overrides for composite layout. Loaded from config if absent."""

    logo: LogoLayoutConfig | None = None
    product: ProductLayoutConfig | None = None


class ReferenceImageWithRole(BaseModel):
    """Explicit role for a reference image. No inference from order."""

    role: Annotated[str, Field(pattern="^(logo|product)$")]
    base64: str


class GenerateRequest(BaseModel):
    prompt: Annotated[str, Field(min_length=1, max_length=2000)]
    negative_prompt: Annotated[str, Field(max_length=500)] | None = None
    product_category: ProductCategory
    target_platforms: Annotated[list[TargetPlatform], Field(min_length=1)]
    task_type: TaskType = TaskType.TEXT_IMAGE
    reference_image_base64: str | None = None
    similarity_strength: Annotated[float, Field(ge=0.2, le=1.0)] = 0.7
    campaign: Campaign | None = None
    target_audience: TargetAudience | None = None
    brand_guidelines: BrandGuidelines | None = None
    image_config: ImageConfig = ImageConfig()
    model_preference: ModelPreference = ModelPreference.AUTO
    reference_images: Annotated[list[str], Field(max_length=3)] | None = None
    reference_image_roles: Annotated[list[str], Field(max_length=3)] | None = None
    metadata: RequestMetadata | None = None

    # Explicit reference image roles (no hardcoded order)
    logo_image_base64: str | None = None
    product_image_base64: str | None = None

    # Optional layout overrides; defaults from guardrails/composite_layout.json
    composite_layout: CompositeLayoutConfig | None = None

    # Alternative: list of {role, base64} for extensibility
    reference_images_with_roles: Annotated[
        list[ReferenceImageWithRole], Field(max_length=5)
    ] | None = None
