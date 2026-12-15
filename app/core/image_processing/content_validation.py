"""Fail-closed semantic upload validation before image generation."""
import base64
from collections import OrderedDict
import hashlib
import io
import json
import logging
import os
import threading

import httpx
from fastapi import HTTPException
from PIL import Image, ImageOps

from .validation_prompts import build_validation_prompt
from app.integrations.prompt_store import post_openai

logger = logging.getLogger(__name__)

_VALIDATION_CACHE_LOCK = threading.Lock()
_VALIDATION_CACHE: OrderedDict[tuple[str, str, str, str], dict] = OrderedDict()
_VALIDATION_CACHE_MAX = 512


class _RecognitionResponseError(ValueError):
    """An eligibility field was missing or had the wrong type."""


def validate_image_subject(
    source: bytes | Image.Image,
    expected: str = "product",
    *,
    prompt_instruction: str = "",
    model: str | None = None,
) -> dict:
    """Validate the subject and optionally collect prompt details in the same request."""
    try:
        if isinstance(source, Image.Image):
            image = source.copy()
        else:
            with Image.open(io.BytesIO(source)) as uploaded:
                image = ImageOps.exif_transpose(uploaded).convert("RGB")
        max_edge = 2048 if prompt_instruction else 1024
        image.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
        buffer = io.BytesIO()
        if prompt_instruction:
            image.save(buffer, format="JPEG", quality=95, subsampling=0)
        else:
            image.save(buffer, format="JPEG", quality=90)
    except Exception as exc:
        raise HTTPException(422, "Cannot decode uploaded image.") from exc
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise HTTPException(503, "Image recognition is unavailable. Please retry later; no image was generated.")
    resolved_model = model or os.getenv("OPENAI_VISION_MODEL", "gpt-4o-mini")
    use_cache = not os.getenv("PYTEST_CURRENT_TEST")
    cache_key = (hashlib.sha256(buffer.getvalue()).hexdigest(), expected, prompt_instruction, resolved_model)
    if use_cache:
        with _VALIDATION_CACHE_LOCK:
            cached = _VALIDATION_CACHE.get(cache_key)
            if cached is not None:
                _VALIDATION_CACHE.move_to_end(cache_key)
                return dict(cached)
    instruction = build_validation_prompt(expected, prompt_instruction)
    result = None
    try:
        with httpx.Client(timeout=60.0 if prompt_instruction else 35.0) as client:
            response = post_openai(
                client, "upload_validation_inventory" if prompt_instruction else "upload_validation",
                os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/") + "/chat/completions",
                subject=expected,
                headers={"Authorization": f"Bearer {api_key}"},
                json={
                    "model": model or os.getenv("OPENAI_VISION_MODEL", "gpt-4o-mini"),
                    "temperature": 0,
                    "max_tokens": 4096 if prompt_instruction else 300,
                    "response_format": {"type": "json_object"},
                    "messages": [
                        {"role": "system", "content": instruction},
                        {"role": "user", "content": [{"type": "image_url", "image_url": {
                            "url": "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode(),
                            "detail": "high",
                        }}]},
                    ],
                },
            )
            response.raise_for_status()
            result = json.loads(response.json()["choices"][0]["message"]["content"])
            if not isinstance(result, dict):
                raise _RecognitionResponseError("response is not an object")
            if not isinstance(result.get("face_visible"), bool):
                raise _RecognitionResponseError("missing or invalid face_visible")
            if expected == "photo_portrait":
                if result["face_visible"] and result.get("face_medium") not in (
                    "photographic", "illustrated", "uncertain",
                ):
                    raise _RecognitionResponseError("missing or invalid face_medium")
            else:
                if result.get("subject") not in {"garment", "jewelry", "accessory", "portrait", "unsupported", "uncertain"}:
                    raise _RecognitionResponseError("missing or invalid subject")
                if not isinstance(result.get("excluded_subject"), bool):
                    raise _RecognitionResponseError("missing or invalid excluded_subject")
                confidence = result.get("confidence")
                if isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not 0 <= confidence <= 1:
                    raise _RecognitionResponseError("missing or invalid confidence")
                if not isinstance(result.get("product_evidence"), str):
                    raise _RecognitionResponseError("missing or invalid product_evidence")
    except Exception as exc:
        status_code = exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else None
        response_error = isinstance(exc, (ValueError, KeyError, IndexError, TypeError))
        reason = str(exc) if isinstance(exc, _RecognitionResponseError) else (
            "invalid provider response" if response_error else "provider request failed"
        )
        logger.warning("Image recognition failed | expected=%s status=%s error=%s reason=%s",
                       expected, status_code, type(exc).__name__, reason)
        if status_code == 429:
            try:
                provider_error = exc.response.json()["error"]
                quota_exhausted = (
                    provider_error.get("code") in ("credit_balance_exhausted", "insufficient_quota")
                    or provider_error.get("type") == "insufficient_quota"
                )
            except (AttributeError, KeyError, TypeError, ValueError):
                quota_exhausted = False
            if quota_exhausted:
                raise HTTPException(
                    503, "OpenAI API quota is exhausted. Restore API credits before retrying. No image was generated."
                ) from exc
        if expected == "jewelry" and prompt_instruction and response_error:
            eligibility = validate_image_subject(source, expected="jewelry")
            if isinstance(result, dict) and isinstance(result.get("jewelry_item"), dict):
                eligibility["jewelry_item"] = result["jewelry_item"]
            return eligibility
        raise HTTPException(503, "Image recognition could not be completed. Please retry; no image was generated.") from exc
    if expected == "photo_portrait":
        accepted = result["face_visible"] and result.get("face_medium") == "photographic"
        message = "Please upload an original photograph or selfie with a clear photographic face."
    elif expected == "portrait":
        accepted = result["face_visible"]
        message = "No clear face detected. Please upload a clear portrait or selfie."
    elif expected in {"garment", "cloth"}:
        result["requires_extraction"] = result.get("requires_extraction") is True or result["face_visible"]
        accepted = (
            result["subject"] == "garment"
            and not result["excluded_subject"]
            and confidence >= 0.85
            and bool(result["product_evidence"].strip())
        )
        if result["subject"] == "jewelry":
            message = (
                "Jewelry detected. Please upload clothing/garment photos only to the Cloth API; "
                "use /api/generate-jewelry for jewelry."
            )
        elif result["subject"] == "accessory":
            message = "Non-clothing accessory detected. Please upload clothing/garment photos only to the Cloth API."
        else:
            message = "No supported clothing/garment detected. Please upload a clear clothing photo."
    elif expected == "jewelry":
        accepted = (
            result["subject"] == "jewelry"
            and not result["excluded_subject"]
            and confidence >= 0.85
            and bool(result["product_evidence"].strip())
        )
        if result["subject"] == "garment":
            message = (
                "Clothing/garment detected. Please upload jewelry photos only to the Jewelry API; "
                "use /api/generate-cloth for clothing."
            )
        elif result["subject"] == "accessory":
            message = (
                "Non-jewelry accessory detected. Please upload jewelry photos only "
                "(necklace, ring, earrings, or bangles) to the Jewelry API."
            )
        else:
            message = (
                "No supported jewelry detected. Please upload a clear jewelry photo "
                "(necklace, ring, earrings, or bangles)."
            )
    else:
        accepted = (
            result["subject"] in {"garment", "jewelry", "accessory"}
            and not result["excluded_subject"]
            and confidence >= 0.85
            and bool(result["product_evidence"].strip())
        )
        message = "No supported clothing, jewelry or fashion accessory detected. Please upload a clear product photo."
    if not accepted:
        raise HTTPException(422, message)
    if use_cache:
        with _VALIDATION_CACHE_LOCK:
            _VALIDATION_CACHE[cache_key] = dict(result)
            _VALIDATION_CACHE.move_to_end(cache_key)
            if len(_VALIDATION_CACHE) > _VALIDATION_CACHE_MAX:
                _VALIDATION_CACHE.popitem(last=False)
    return result
