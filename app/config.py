from __future__ import annotations

from pathlib import Path
from typing import Annotated

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # AWS (ECS often sets AWS_DEFAULT_REGION; Bedrock uses this region)
    aws_region: str = Field(
        default="us-east-1",
        validation_alias=AliasChoices("AWS_REGION", "AWS_DEFAULT_REGION"),
    )
    aws_access_key_id: str = ""
    aws_secret_access_key: str = ""

    # Bedrock (Amazon Nova Canvas)
    bedrock_model_id: str = "amazon.nova-canvas-v1:0"
    bedrock_max_images: Annotated[int, Field(ge=1, le=5)] = 3
    bedrock_quality_default: str = "standard"
    bedrock_cfg_scale_default: Annotated[float, Field(ge=1.1, le=10.0)] = 8.0

    # Gemini (Nano Banana Pro)
    gemini_api_key: str = ""
    gemini_model_id: str = "gemini-2.5-flash-image"

    # BytePlus Ark (Seedream 4.5)
    byteplus_ark_api_key: str = ""
    byteplus_ark_model_id: str = "seedream-4-5-251128"

    # Minimax (image generation)
    minimax_api_key: str = ""
    minimax_model_id: str = "image-01"

    # S3 (ECS may use S3_OUTPUT_BUCKET / S3_REGION when buckets differ from Bedrock region)
    s3_bucket_name: str = Field(
        default="ingest-labs-generated",
        validation_alias=AliasChoices("S3_BUCKET_NAME", "S3_OUTPUT_BUCKET"),
    )
    s3_region: str = Field(
        default="",
        validation_alias=AliasChoices("S3_REGION"),
    )
    s3_prefix: str = "generated"
    s3_presigned_url_expiry: int = 3600

    # Guardrails
    guardrails_dir: Path = Path("guardrails")
    enabled_tier3_categories: str = ""

    # Application
    app_env: str = "development"
    log_level: str = "INFO"
    api_prefix: str = "/v1"
    cors_origins: str = "*"
    max_prompt_length: int = 1024

    @property
    def enabled_tier3_list(self) -> list[str]:
        if not self.enabled_tier3_categories:
            return []
        return [item.strip() for item in self.enabled_tier3_categories.split(",") if item.strip()]

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def is_production(self) -> bool:
        return self.app_env == "production"


_settings: Settings | None = None


def get_settings() -> Settings:
    global _settings  # noqa: PLW0603
    if _settings is None:
        _settings = Settings()
    return _settings
