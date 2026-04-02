from __future__ import annotations

import uuid
from datetime import UTC, datetime

import boto3
from botocore.config import Config as BotoConfig
from botocore.exceptions import ClientError

from app.core.logging_config import get_logger

logger = get_logger(__name__)


class S3ImageStore:
    """Uploads generated images to S3 and returns public/presigned URLs."""

    def __init__(
        self,
        region: str,
        bucket_name: str,
        prefix: str = "generated",
        aws_access_key_id: str = "",
        aws_secret_access_key: str = "",
        presigned_url_expiry: int = 3600,
    ):
        self._bucket = bucket_name
        self._prefix = prefix
        self._presigned_url_expiry = presigned_url_expiry

        boto_config = BotoConfig(
            region_name=region,
            retries={"max_attempts": 3, "mode": "adaptive"},
        )

        session_kwargs: dict = {"region_name": region}
        if aws_access_key_id and aws_secret_access_key:
            session_kwargs["aws_access_key_id"] = aws_access_key_id
            session_kwargs["aws_secret_access_key"] = aws_secret_access_key

        session = boto3.Session(**session_kwargs)
        self._client = session.client("s3", config=boto_config)

        logger.info(
            "s3_store_initialized",
            bucket=bucket_name,
            prefix=prefix,
            region=region,
        )

    def upload_image(
        self,
        image_data: bytes,
        request_id: str,
        variant_index: int,
        content_type: str = "image/png",
    ) -> dict[str, str]:
        """Upload a single image to S3.

        Returns dict with 's3_key' and 'url'.
        """
        timestamp = datetime.now(UTC).strftime("%Y%m%d")
        unique_id = uuid.uuid4().hex[:8]
        s3_key = f"{self._prefix}/{timestamp}/{request_id}/variant_{variant_index}_{unique_id}.png"

        try:
            self._client.put_object(
                Bucket=self._bucket,
                Key=s3_key,
                Body=image_data,
                ContentType=content_type,
            )
        except ClientError as e:
            logger.error(
                "s3_upload_failed",
                bucket=self._bucket,
                key=s3_key,
                error=str(e),
            )
            raise

        url = self._generate_presigned_url(s3_key)

        logger.info(
            "s3_upload_complete",
            bucket=self._bucket,
            key=s3_key,
            size_bytes=len(image_data),
        )

        return {"s3_key": s3_key, "url": url}

    def upload_batch(
        self,
        images: list[bytes],
        request_id: str,
    ) -> list[dict[str, str]]:
        """Upload multiple images and return their S3 metadata."""
        results = []
        for idx, image_data in enumerate(images):
            result = self.upload_image(image_data, request_id, idx)
            results.append(result)
        return results

    def _generate_presigned_url(self, s3_key: str) -> str:
        try:
            url = self._client.generate_presigned_url(
                "get_object",
                Params={"Bucket": self._bucket, "Key": s3_key},
                ExpiresIn=self._presigned_url_expiry,
            )
            return url
        except ClientError:
            return f"https://{self._bucket}.s3.amazonaws.com/{s3_key}"
