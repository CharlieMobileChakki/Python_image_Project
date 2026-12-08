"""Hosted Seedream image editing for the studio pipelines."""
from __future__ import annotations

import base64
import io
import json
import logging
import math
import os
import re
import time
from uuid import uuid4

import httpx
from PIL import Image, ImageOps, UnidentifiedImageError

_GENERATIONS_URL = "https://flux1.ai/api/v1/generations"
_MODEL_ID = "seedream-5-0-flash"
FLUX1_MODEL_LABEL = "Seedream 5.0 Flash (Flux1.ai)"
FLUX1_PARALLEL_JOBS = 2
_ASPECT_RATIOS = ("1:1", "4:3", "3:4", "16:9", "9:16", "3:2", "2:3", "2:1", "1:2", "21:9")
_TRANSIENT = {429, 500, 502, 503, 504}
_TERMINAL = {"succeeded", "failed", "rejected"}
# Keep the complete JSON below a conservative proxy budget, including base64 overhead.
_MAX_SUBMIT_BYTES = 4_000_000
logger = logging.getLogger(__name__)


def is_flux1_configured() -> bool:
    return bool(os.getenv("FLUX1_API_KEY", "").strip())


def generate_image_via_flux1(
    *,
    reference_image: Image.Image | list[Image.Image],
    prompt: str,
    width: int = 2048,
    height: int = 2048,
    negative_prompt: str | None = None,
    require_native_size: bool = False,
    compact_reference: bool = False,
) -> tuple[Image.Image, dict]:
    """Submit one edit with the closest supported aspect ratio and requested output canvas."""
    key = os.getenv("FLUX1_API_KEY", "").strip()
    if not key:
        raise RuntimeError("Image generation requires FLUX1_API_KEY on the app server.")
    if min(width, height) <= 0:
        raise ValueError("Image dimensions must be positive.")

    references = [reference_image] if isinstance(reference_image, Image.Image) else reference_image
    if not 1 <= len(references) <= 10:
        raise ValueError("Flux1.ai needs one to ten reference photos.")

    instructions = re.sub(r"<image(\d+)>", r"reference image \1", prompt).strip()
    if not instructions:
        raise ValueError("The Flux1.ai prompt must not be empty.")
    exclusions = f"\nAvoid these changes or objects: {negative_prompt[:1000]}." if negative_prompt else ""
    available = 5000 - len(exclusions)
    if len(instructions) > available:
        # Keep both the leading reference instructions and the final output constraints.
        head = available * 3 // 4
        tail = available - head - 1
        instructions = instructions[:head].rstrip() + "\n" + instructions[-tail:].lstrip()
    instructions += exclusions

    def aspect_distance(value: str) -> float:
        w, h = map(int, value.split(":"))
        return abs(math.log((width / height) / (w / h)))

    long_edge = max(width, height)
    resolution = "1K" if long_edge <= 1024 else "1.5K" if long_edge <= 1536 else "2K"
    body = {
        "model": _MODEL_ID,
        "prompt": instructions,
        "aspect_ratio": min(_ASPECT_RATIOS, key=aspect_distance),
        "resolution": resolution,
    }
    encode_started = time.perf_counter()
    request_body = _encode_generation_body(body, references, compact_reference=compact_reference)
    encoded_at = time.perf_counter()
    auth = {"Authorization": f"Bearer {key}"}
    submit_headers = {**auth, "Content-Type": "application/json", "Idempotency-Key": uuid4().hex}
    deadline = time.monotonic() + 75
    try:
        with httpx.Client(timeout=15.0) as client:
            # The same key and request body make a network retry safe for credits.
            for attempt in range(2):
                try:
                    response = client.post(_GENERATIONS_URL, headers=submit_headers, content=request_body)
                except httpx.TransportError:
                    if attempt:
                        raise
                else:
                    if response.status_code not in _TRANSIENT or attempt:
                        break
                time.sleep(2.5)
            if response.status_code == 413:
                logger.warning("Flux1.ai rejected submission size | bytes=%s references=%s", len(request_body), len(references))
                raise RuntimeError("Flux1.ai rejected the combined reference photo size (HTTP 413). Try smaller reference photos.")
            response.raise_for_status()
            job = response.json()
            job_id = job.get("id")
            if not isinstance(job_id, str) or not re.fullmatch(r"gen_[A-Za-z0-9_-]+", job_id):
                raise RuntimeError("Flux1.ai returned an invalid generation ID.")
            submitted_at = time.perf_counter()

            while job.get("status") not in _TERMINAL and time.monotonic() < deadline:
                time.sleep(2.5)
                try:
                    response = client.get(f"{_GENERATIONS_URL}/{job_id}", headers=auth)
                except httpx.TransportError:
                    continue
                if response.status_code in _TRANSIENT:
                    continue
                response.raise_for_status()
                job = response.json()

            status = job.get("status")
            if status not in _TERMINAL:
                raise RuntimeError(f"Flux1.ai image generation timed out ({job_id}).")
            if status != "succeeded":
                error = (job.get("error") or {}).get("code", "provider_error")
                raise RuntimeError(f"Flux1.ai image generation {status} ({error}, {job_id}).")
            ready_at = time.perf_counter()

            results = (job.get("output") or {}).get("images") or []
            if not results or not isinstance(results[0].get("url"), str):
                raise RuntimeError(f"Flux1.ai returned no output image ({job_id}).")
            url = httpx.URL(results[0]["url"])
            if url.scheme != "https" or url.host != "r2.flux1.ai" or url.port not in (None, 443) or url.userinfo:
                raise RuntimeError(f"Flux1.ai returned an unexpected image URL ({job_id}).")
            # Retry the same completed image download without submitting a new paid generation.
            for attempt in range(2):
                try:
                    response = client.get(url)
                except httpx.TransportError:
                    if attempt:
                        raise
                else:
                    if response.status_code not in _TRANSIENT or attempt:
                        break
                time.sleep(2.5)
            response.raise_for_status()
            with Image.open(io.BytesIO(response.content)) as image:
                result = image.convert("RGB")
    except httpx.HTTPStatusError as exc:
        try:
            details = exc.response.json()
        except ValueError:
            details = {}
        if isinstance(details, dict):
            error = details.get("error")
            code = error.get("code") if isinstance(error, dict) else error
            issues = details.get("issues") or (error.get("issues") if isinstance(error, dict) else None)
            logger.warning("Flux1.ai request failed | status=%s code=%s issues=%s",
                           exc.response.status_code, code, issues)
        raise RuntimeError(f"Flux1.ai request returned HTTP {exc.response.status_code}.") from exc
    except (httpx.RequestError, ValueError, UnidentifiedImageError) as exc:
        raise RuntimeError("Flux1.ai request or image download could not be read.") from exc

    if result.size != (width, height):
        if require_native_size:
            raise RuntimeError(
                f"Flux1.ai returned {result.width}x{result.height} instead of {width}x{height} for job {job_id}."
            )
        result = ImageOps.fit(result, (width, height), Image.Resampling.LANCZOS)
    return result, {
        "model": FLUX1_MODEL_LABEL,
        "job_id": job_id,
        "conditioning_applied": True,
        "credits": job.get("credits"),
        "request_bytes": len(request_body),
        "timings_ms": {
            "encode": round((encoded_at - encode_started) * 1000, 2),
            "submit": round((submitted_at - encoded_at) * 1000, 2),
            "provider_wait": round((ready_at - submitted_at) * 1000, 2),
            "download": round((time.perf_counter() - ready_at) * 1000, 2),
        },
    }


def _encode_generation_body(
    body: dict, references: list[Image.Image], *, compact_reference: bool = False,
) -> bytes:
    """Keep reference order and dimensions when practical; prefer lossless for prepared products."""
    jpeg_attempts = ((1536, 95), (1536, 90), (1280, 90), (1024, 88), (768, 85))
    attempts = jpeg_attempts if compact_reference else ((1536, None), *jpeg_attempts)
    for edge, quality in attempts:
        images = []
        encoded_bytes = 0
        for photo in references:
            if photo.mode == "RGBA":
                reference = Image.new("RGB", photo.size, "white")
                reference.paste(photo, mask=photo.getchannel("A"))
            else:
                reference = photo.convert("RGB")
            reference.thumbnail((edge, edge), Image.Resampling.LANCZOS)
            with io.BytesIO() as buffer:
                if quality is None:
                    reference.save(buffer, format="PNG")
                    mime = "image/png"
                else:
                    reference.save(buffer, format="JPEG", quality=quality, subsampling=0)
                    mime = "image/jpeg"
                encoded = f"data:{mime};base64,{base64.b64encode(buffer.getvalue()).decode('ascii')}"
            encoded_bytes += len(encoded)
            if encoded_bytes >= _MAX_SUBMIT_BYTES:
                break
            images.append(encoded)
        else:
            request_body = json.dumps({**body, "images": images}, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            if len(request_body) <= _MAX_SUBMIT_BYTES:
                return request_body
    raise ValueError("The combined reference photos are too large for Flux1.ai. Use fewer or smaller photos.")
