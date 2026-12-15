"""Shared upload validation, concurrency limits and public URL handling."""
from __future__ import annotations

import asyncio
import os

from fastapi import HTTPException, Request, UploadFile
from starlette.concurrency import run_in_threadpool

from app.core.image_processing import content_validation
from app.integrations.flux1.client import FLUX1_PARALLEL_JOBS

MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(15 * 1024 * 1024)))
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp"}

_semaphore: asyncio.Semaphore | None = None
_semaphore_loop: asyncio.AbstractEventLoop | None = None
_semaphore_limit: int = 0


def _resolve_concurrency_limit() -> int:
    raw = os.getenv("MAX_CONCURRENT_JOBS", "auto").strip().lower()
    if raw and raw != "auto":
        try:
            return max(1, int(raw))
        except ValueError:
            pass
    return FLUX1_PARALLEL_JOBS


def get_semaphore() -> asyncio.Semaphore:
    global _semaphore, _semaphore_loop, _semaphore_limit
    try:
        current_loop = asyncio.get_running_loop()
    except RuntimeError:
        current_loop = None

    target_limit = _resolve_concurrency_limit()
    if _semaphore is None or _semaphore_loop != current_loop:
        _semaphore = asyncio.Semaphore(target_limit)
        _semaphore_loop = current_loop
        _semaphore_limit = target_limit
    return _semaphore


async def _read_image_upload(file: UploadFile) -> bytes:
    """Validate the upload type and size, returning raw bytes."""
    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(status_code=415, detail="Supported image formats are JPG, PNG, and WEBP.")
    image_bytes = await file.read(MAX_UPLOAD_BYTES + 1)
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(image_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Image exceeds upload limit of {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.",
        )
    return image_bytes


async def validate_and_read_image(file: UploadFile, expected: str = "product") -> bytes:
    image_bytes = await _read_image_upload(file)

    await run_in_threadpool(content_validation.validate_image_subject, image_bytes, expected)
    return image_bytes


def _resolve_base_url(request: Request) -> str:
    public_url = os.getenv("PUBLIC_BASE_URL", "").strip().rstrip("/")
    if public_url:
        return public_url
    fwd_host = request.headers.get("x-forwarded-host", "").strip()
    if fwd_host:
        proto = request.headers.get("x-forwarded-proto", "https").strip() or "https"
        return f"{proto}://{fwd_host}".rstrip("/")
    base_url = str(request.base_url).rstrip("/")
    if "localhost" in base_url or "127.0.0.1" in base_url:
        return "https://bg.arangtik.com"
    if request.headers.get("x-forwarded-proto", "").lower() == "https" and base_url.startswith("http://"):
        return base_url.replace("http://", "https://", 1)
    return base_url
