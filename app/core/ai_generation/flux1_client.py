"""Hosted Seedream image editing for Jewellery Studio."""
from __future__ import annotations

import base64
import io
import os
import re
import time
from uuid import uuid4

import httpx
from PIL import Image, UnidentifiedImageError

_GENERATIONS_URL = "https://flux1.ai/api/v1/generations"
_MODEL_ID = "seedream-5-0-flash"
_TRANSIENT = {429, 500, 502, 503, 504}
_TERMINAL = {"succeeded", "failed", "rejected"}


def generate_jewelry_via_flux1(
    *,
    reference_image: Image.Image | list[Image.Image],
    prompt: str,
    negative_prompt: str | None = None,
) -> tuple[Image.Image, dict]:
    """Submit one square 2K edit, wait for it, and download the image."""
    key = os.getenv("FLUX1_API_KEY", "").strip()
    if not key:
        raise RuntimeError("Jewelry Studio requires FLUX1_API_KEY on the app server.")

    references = [reference_image] if isinstance(reference_image, Image.Image) else reference_image
    if not 1 <= len(references) <= 10:
        raise ValueError("Flux1.ai needs one to ten jewelry reference photos.")

    instructions = re.sub(r"<image(\d+)>", r"reference image \1", prompt).strip()
    if negative_prompt:
        instructions += f"\nAvoid these changes or objects: {negative_prompt}."
    if not instructions.strip() or len(instructions) > 5000:
        raise ValueError("The Flux1.ai jewelry prompt must contain 1 to 5000 characters.")

    images = []
    for photo in references:
        reference = photo.convert("RGB")
        reference.thumbnail((1536, 1536), Image.Resampling.LANCZOS)
        buffer = io.BytesIO()
        reference.save(buffer, format="PNG")
        images.append(f"data:image/png;base64,{base64.b64encode(buffer.getvalue()).decode('ascii')}")

    body = {
        "model": _MODEL_ID,
        "prompt": instructions,
        "images": images,
        "aspect_ratio": "1:1",
        "resolution": "2K",
    }
    auth = {"Authorization": f"Bearer {key}"}
    submit_headers = {**auth, "Idempotency-Key": uuid4().hex}
    deadline = time.monotonic() + 75
    try:
        with httpx.Client(timeout=15.0) as client:
            # The same key and request body make a network retry safe for credits.
            for attempt in range(2):
                try:
                    response = client.post(_GENERATIONS_URL, headers=submit_headers, json=body)
                except httpx.TransportError:
                    if attempt:
                        raise
                else:
                    if response.status_code not in _TRANSIENT or attempt:
                        break
                time.sleep(2.5)
            response.raise_for_status()
            job = response.json()
            job_id = job.get("id")
            if not isinstance(job_id, str) or not re.fullmatch(r"gen_[A-Za-z0-9_-]+", job_id):
                raise RuntimeError("Flux1.ai returned an invalid generation ID.")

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
                raise RuntimeError(f"Flux1.ai jewelry generation timed out ({job_id}).")
            if status != "succeeded":
                error = (job.get("error") or {}).get("code", "provider_error")
                raise RuntimeError(f"Flux1.ai jewelry generation {status} ({error}, {job_id}).")

            results = (job.get("output") or {}).get("images") or []
            if not results or not isinstance(results[0].get("url"), str):
                raise RuntimeError(f"Flux1.ai returned no jewelry image ({job_id}).")
            url = httpx.URL(results[0]["url"])
            if url.scheme != "https" or url.host != "r2.flux1.ai" or url.port not in (None, 443) or url.userinfo:
                raise RuntimeError(f"Flux1.ai returned an unexpected jewelry image URL ({job_id}).")
            response = client.get(url)
            response.raise_for_status()
            with Image.open(io.BytesIO(response.content)) as image:
                result = image.convert("RGB")
    except httpx.HTTPStatusError as exc:
        raise RuntimeError(f"Flux1.ai jewelry request returned HTTP {exc.response.status_code}.") from exc
    except (httpx.RequestError, ValueError, UnidentifiedImageError) as exc:
        raise RuntimeError("Flux1.ai jewelry request or image download could not be read.") from exc

    return result, {
        "model": "Seedream 5.0 Flash (Flux1.ai)",
        "job_id": job_id,
        "conditioning_applied": True,
        "credits": job.get("credits"),
    }
