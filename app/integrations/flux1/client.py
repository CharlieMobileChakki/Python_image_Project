"""Hosted Seedream image editing for the studio pipelines."""
from __future__ import annotations

import base64
from concurrent.futures import Future
import io
import json
import logging
import math
import os
import re
from statistics import median
import time
from typing import Callable
from uuid import uuid4

import httpx
from PIL import Image, ImageOps, UnidentifiedImageError

from app.integrations.prompt_store import record_call
from app.integrations.flux1.models import DEFAULT_TRYON_MODEL, FLUX_IMAGE_MODELS

_GENERATIONS_URL = "https://flux1.ai/api/v1/generations"
_MODEL_ID = DEFAULT_TRYON_MODEL
FLUX1_MODEL_LABEL = "Seedream 5.0 Flash (Flux1.ai)"
FLUX1_PARALLEL_JOBS = 2
_TRANSIENT = {429, 500, 502, 503, 504}
_TERMINAL = {"succeeded", "failed", "rejected"}
# Keep the complete JSON below a conservative proxy budget, including base64 overhead.
_MAX_SUBMIT_BYTES = 4_000_000
logger = logging.getLogger(__name__)


def _estimate_cost_usd(credits):
    """Convert Flux credits only when the operator has configured their USD rate."""
    try:
        rate = float(os.getenv("FLUX1_CREDIT_USD", ""))
        amount = float(credits)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(rate) or rate <= 0 or not math.isfinite(amount) or amount < 0:
        return None
    return round(rate * amount, 8)


class FluxGenerationError(RuntimeError):
    def __init__(self, message, job):
        super().__init__(message)
        self.job_id = job.get("id")
        self.provider_status = job.get("status")
        self.credits = job.get("credits")
        self.refunded = job.get("credits_refunded")


def is_flux1_configured() -> bool:
    return bool(os.getenv("FLUX1_API_KEY", "").strip())


def format_flux_prompt(prompt: str) -> str:
    return re.sub(r"<image(\d+)>", r"reference image \1", prompt).strip()


def fit_full_body_frame(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    """Keep the entire provider frame while matching the established output dimensions."""
    if image.size == size:
        return image
    contained = ImageOps.contain(image, size, Image.Resampling.LANCZOS)
    edges = [image.getpixel((x, y)) for x in (0, image.width - 1) for y in (0, image.height - 1)]
    fill = tuple(round(median(channel)) for channel in zip(*edges))
    canvas = Image.new("RGB", size, fill)
    canvas.paste(contained, ((size[0] - contained.width) // 2, (size[1] - contained.height) // 2))
    return canvas


def generate_image_via_flux1(
    *,
    reference_image: Image.Image | list[Image.Image],
    prompt: str,
    width: int = 2048,
    height: int = 2048,
    negative_prompt: str | None = None,
    require_native_size: bool = False,
    compact_reference: bool = False,
    model_id: str = _MODEL_ID,
    baseline: bool = False,
    reference_urls: list[str] | None = None,
    strict_prompt: bool = False,
    on_submit_prompt: Callable[[str], None] | None = None,
    on_native_image: Callable[[Image.Image], None] | None = None,
    preserve_frame: bool = False,
    idempotency_key: str | None = None,
) -> tuple[Image.Image, dict]:
    """Submit one edit with the closest supported aspect ratio and requested output canvas."""
    key = os.getenv("FLUX1_API_KEY", "").strip()
    if not key:
        raise RuntimeError("Image generation requires FLUX1_API_KEY on the app server.")
    if min(width, height) <= 0:
        raise ValueError("Image dimensions must be positive.")

    references = [reference_image] if isinstance(reference_image, Image.Image) else reference_image
    model = FLUX_IMAGE_MODELS[model_id]
    if not 1 <= len(references) <= model.max_references:
        raise ValueError(f"{model.label} accepts up to {model.max_references} reference photos.")

    instructions = format_flux_prompt(prompt)
    if not instructions:
        raise ValueError("The Flux1.ai prompt must not be empty.")
    exclusions = f"\nAvoid these changes or objects: {negative_prompt[:1000]}." if negative_prompt else ""
    available = min(model.prompt_limit, 3000) - len(exclusions) if baseline else model.prompt_limit - len(exclusions)
    if len(instructions) > available:
        if strict_prompt:
            raise ValueError("Try-On prompt exceeds the selected model's request limit.")
        # Keep both the leading reference instructions and the final output constraints.
        head = available * 3 // 4
        tail = available - head - 1
        instructions = instructions[:head].rstrip() + "\n" + instructions[-tail:].lstrip()
    instructions += exclusions

    params = model.parameters(width, height, baseline=baseline)
    body = {"model": model_id, "prompt": instructions, **params}
    encode_started = time.perf_counter()
    if model.https_only:
        if not reference_urls or len(reference_urls) != len(references) or any(
            not url.startswith("https://") or len(url) > 2048 for url in reference_urls
        ):
            raise ValueError(f"{model.label} requires a separate HTTPS URL for each reference.")
        request_body = json.dumps({**body, "images": reference_urls}).encode()
    else:
        request_body = _encode_generation_body(body, references, compact_reference=compact_reference)
    encoded_at = time.perf_counter()
    auth = {"Authorization": f"Bearer {key}"}
    submit_headers = {**auth, "Content-Type": "application/json", "Idempotency-Key": idempotency_key or uuid4().hex}
    deadline = time.monotonic() + model.timeout
    job = {}
    usage_completion = Future()
    usage_completion.set_running_or_notify_cancel()
    usage_started = time.perf_counter()
    usage_metrics = {
        "status": "pending",
        "provider_status": None,
        "provider_job_id": None,
        "reference_image_count": len(references),
        "image_count": len(references),
        "output_image_count": 0,
        "requested_width": width,
        "requested_height": height,
        "generation_parameters": params,
        "prompt_characters": len(instructions),
        "prompt_tokens": None,
        "estimated_credits": model.estimate(params, len(references)),
        "credits": None,
        "charged_credits": None,
        "credits_refunded": None,
        "cost_unit": "flux_credits",
        "estimated_cost_usd": None,
        "cost_source": "unavailable",
    }
    record_call(
        "flux1", model_id, "image_generation", instructions,
        completion=usage_completion, **usage_metrics,
    )
    try:
        with httpx.Client(timeout=15.0) as client:
            # The same key and request body make a network retry safe for credits.
            for attempt in range(2):
                try:
                    if attempt == 0 and on_submit_prompt is not None:
                        on_submit_prompt(instructions)
                    usage_metrics["attempts"] = attempt + 1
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
            usage_metrics.update(
                provider_job_id=job.get("id"),
                provider_status=status,
                credits=job.get("credits"),
                credits_refunded=job.get("credits_refunded"),
                charged_credits=(
                    0 if job.get("credits_refunded") is True
                    else job.get("credits")
                ),
            )
            cost_credits = usage_metrics["charged_credits"]
            if cost_credits is None:
                cost_credits = usage_metrics["estimated_credits"]
            usage_metrics["estimated_cost_usd"] = _estimate_cost_usd(cost_credits)
            if usage_metrics["estimated_cost_usd"] is not None:
                usage_metrics["cost_source"] = (
                    "provider_credits" if usage_metrics["charged_credits"] is not None
                    else "estimated_credits"
                )
            if status not in _TERMINAL:
                raise FluxGenerationError(f"Flux1.ai image generation timed out ({job_id}).", job)
            if status != "succeeded":
                error = (job.get("error") or {}).get("code", "provider_error")
                raise FluxGenerationError(f"Flux1.ai image generation {status} ({error}, {job_id}).", job)
            ready_at = time.perf_counter()

            results = (job.get("output") or {}).get("images") or []
            usage_metrics["output_image_count"] = len(results)
            if not results or not isinstance(results[0].get("url"), str):
                raise FluxGenerationError(f"Flux1.ai returned no output image ({job_id}).", job)
            url = httpx.URL(results[0]["url"])
            if url.scheme != "https" or url.host != "r2.flux1.ai" or url.port not in (None, 443) or url.userinfo:
                raise FluxGenerationError(f"Flux1.ai returned an unexpected image URL ({job_id}).", job)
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
            usage_metrics["native_width"], usage_metrics["native_height"] = result.size
            usage_metrics["status"] = "success"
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
        raise FluxGenerationError(f"Flux1.ai request returned HTTP {exc.response.status_code}.", job) from exc
    except (httpx.RequestError, ValueError, UnidentifiedImageError) as exc:
        raise FluxGenerationError("Flux1.ai request or image download could not be read.", job) from exc
    finally:
        usage_metrics["latency_ms"] = round((time.perf_counter() - usage_started) * 1000, 3)
        usage_metrics.setdefault("attempts", 0)
        if usage_metrics["status"] == "pending":
            usage_metrics["status"] = "failed"
        if job:
            usage_metrics.setdefault("provider_job_id", job.get("id"))
            usage_metrics.setdefault("provider_status", job.get("status"))
            usage_metrics.setdefault("credits", job.get("credits"))
            usage_metrics.setdefault("credits_refunded", job.get("credits_refunded"))
        usage_completion.set_result(usage_metrics)

    native_size = result.size
    if on_native_image is not None:
        on_native_image(result)
    if not baseline and result.size != (width, height):
        if require_native_size:
            raise RuntimeError(
                f"Flux1.ai returned {result.width}x{result.height} instead of {width}x{height} for job {job_id}."
            )
        result = (fit_full_body_frame(result, (width, height)) if preserve_frame else
                  ImageOps.fit(result, (width, height), Image.Resampling.LANCZOS))
    charged_credits = 0 if job.get("credits_refunded") is True else job.get("credits")
    estimated_credits = model.estimate(params, len(references))
    cost_credits = charged_credits if charged_credits is not None else estimated_credits
    estimated_cost_usd = _estimate_cost_usd(cost_credits)
    return result, {
        "submitted_prompt": instructions,
        "model": f"{model.label} (Flux1.ai)",
        "model_id": model_id,
        "job_id": job_id,
        "conditioning_applied": True,
        "credits": job.get("credits"),
        "charged_credits": charged_credits,
        "estimated_credits": estimated_credits,
        "credits_refunded": job.get("credits_refunded"),
        "cost_unit": "flux_credits",
        "estimated_cost_usd": estimated_cost_usd,
        "cost_source": (
            "provider_credits" if job.get("credits") is not None
            else "estimated_credits" if estimated_cost_usd is not None
            else "unavailable"
        ),
        "prompt_characters": len(instructions),
        "prompt_tokens": None,
        "reference_image_count": len(references),
        "output_image_count": 1,
        "requested_width": width,
        "requested_height": height,
        "native_size": native_size,
        "native_width": native_size[0],
        "native_height": native_size[1],
        "parameters": params,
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
