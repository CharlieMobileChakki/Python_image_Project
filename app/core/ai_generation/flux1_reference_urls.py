"""Temporary, opt-in HTTPS reference transport for URL-only Flux1 models."""
from contextlib import contextmanager
from io import BytesIO
import logging
import os
from uuid import uuid4


logger = logging.getLogger(__name__)


@contextmanager
def stage_flux_reference_urls(images):
    bucket = os.getenv("TRYON_REFERENCE_S3_BUCKET", "").strip()
    if not bucket:
        raise RuntimeError("Seedream 4.5 requires HTTPS references. Configure TRYON_REFERENCE_S3_BUCKET.")
    try:
        import boto3
    except ImportError as exc:
        raise RuntimeError("Install boto3 to enable temporary Seedream 4.5 references.") from exc

    client = boto3.client("s3", endpoint_url=os.getenv("TRYON_REFERENCE_S3_ENDPOINT") or None)
    prefix = f"tryon-temporary/{uuid4().hex}"
    keys = []
    try:
        urls = []
        for index, image in enumerate(images):
            key = f"{prefix}/{index}.png"
            keys.append(key)
            with BytesIO() as buffer:
                image.save(buffer, format="PNG")
                client.put_object(Bucket=bucket, Key=key, Body=buffer.getvalue(), ContentType="image/png")
            urls.append(client.generate_presigned_url(
                "get_object", Params={"Bucket": bucket, "Key": key}, ExpiresIn=600,
            ))
        yield urls
    finally:
        if keys:
            try:
                response = client.delete_objects(Bucket=bucket, Delete={"Objects": [{"Key": key} for key in keys]})
                if response.get("Errors"):
                    logger.warning("Some staged Try-On references could not be deleted.")
            except Exception:
                logger.warning("Unable to delete staged Try-On references.")
