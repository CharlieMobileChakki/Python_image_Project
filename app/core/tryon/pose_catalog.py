"""Admin-only pose image analysis used when a pose is first added to the catalog."""
from __future__ import annotations

import base64
import os

import httpx
from fastapi import APIRouter, File, Form, Header, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from io import BytesIO
from starlette.concurrency import run_in_threadpool

from app.core.http import _read_image_upload
from app.integrations.prompt_store import bind_prompt, post_openai

pose_catalog_router = APIRouter()


@pose_catalog_router.post("/admin/poses/analyze")
async def analyze_pose(
    image: UploadFile = File(...),
    category: str = Form(...),
    x_pose_management_key: str | None = Header(default=None),
):
    expected_key = os.getenv("POSE_MANAGEMENT_API_KEY", "").strip()
    if not expected_key or x_pose_management_key != expected_key:
        raise HTTPException(status_code=401, detail="Pose management service authorization failed.")
    if category.strip().lower() not in {"saree", "lehenga", "kurta", "formal", "western", "normal"}:
        raise HTTPException(status_code=400, detail="Unsupported pose category.")
    try:
        raw = await _read_image_upload(image)
        with Image.open(BytesIO(raw)) as decoded:
            decoded.verify()
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=400, detail="Upload a valid JPG, PNG, or WEBP pose image.") from exc
    finally:
        await image.close()

    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise HTTPException(status_code=503, detail="OpenAI is not configured for first-time pose analysis.")
    model = os.getenv("OPENAI_VISION_MODEL", "gpt-4o-mini")
    bind_prompt(category=f"pose_{category.strip().lower()}", item_id="pose_catalog", source_image_key="pose_catalog_001")
    mime = image.content_type if image.content_type in {"image/jpeg", "image/png", "image/webp"} else "image/jpeg"
    data_uri = f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"
    request_body = {
        "model": model,
        "temperature": 0.2,
        "max_tokens": 350,
        "messages": [
            {"role": "system", "content": "You are a fashion pose director. Return only one concise, actionable image-generation prompt describing body pose, hands, head direction, garment visibility, and framing. Do not describe identity, clothing brands, or invent props. Preserve the reference pose faithfully."},
            {"role": "user", "content": [
                {"type": "text", "text": f"Create a reusable pose direction for the {category} clothing category. Describe only the pose and framing visible in this reference."},
                {"type": "image_url", "image_url": {"url": data_uri, "detail": "high"}},
            ]},
        ],
    }
    def request_pose_prompt():
        with httpx.Client(timeout=60) as client:
            response = post_openai(
                client, "pose_catalog_analysis",
                os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/") + "/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"}, json=request_body,
            )
            response.raise_for_status()
            return response.json()["choices"][0]["message"]["content"].strip()
    try:
        prompt = await run_in_threadpool(request_pose_prompt)
    except (httpx.HTTPError, KeyError, IndexError, TypeError, AttributeError) as exc:
        raise HTTPException(status_code=502, detail="Could not generate a pose prompt. Please retry.") from exc
    if not prompt:
        raise HTTPException(status_code=502, detail="Pose analysis returned an empty prompt.")
    return {"success": True, "prompt": prompt, "model": model}
