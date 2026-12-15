from __future__ import annotations

import base64
import io
import json
import os

import httpx
from PIL import Image
from app.integrations.prompt_store import post_openai

APPAREL_ONLY_CATEGORIES = {
    "upper_clothes", "shirt", "tshirt", "t-shirt", "top", "kurta", "kurti", "blouse", "choli",
    "pants", "jeans", "trousers", "chinos", "shorts", "skirt", "palazzo", "salwar", "churidar", "sharara",
    "dress", "gown", "saree", "sari", "lehenga", "jacket", "blazer", "coat", "hoodie", "tie", "dupatta",
}


def _encode_image_for_vision(image_rgb: Image.Image, max_edge: int = 1024, *, quality: int = 85) -> str:
    """Resize and base64-encode PIL RGB image as JPEG for fast high-detail Vision API calls."""
    img = image_rgb.convert("RGB")
    w, h = img.size
    if max(w, h) > max_edge:
        scale = max_edge / float(max(w, h))
        img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality, subsampling=0 if quality >= 95 else -1)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def _compare_product_images(
    instruction: str, request: str, *images: Image.Image, model: str | None = None,
    stage: str = "product_comparison",
) -> dict[str, Any]:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Product vision is unavailable. Configure OPENAI_API_KEY.")
    model = model or os.getenv("OPENAI_VISION_MODEL", "gpt-4o-mini").strip()
    base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    content = [{"type": "text", "text": request}]
    for image in images:
        if image.mode == "RGBA":
            background = Image.new("RGB", image.size, "white")
            background.paste(image, mask=image.getchannel("A"))
            image = background
        encoded = _encode_image_for_vision(image, max_edge=2048, quality=95)
        content.append({"type": "image_url", "image_url": {
            "url": f"data:image/jpeg;base64,{encoded}",
            "detail": "high",
        }})

    with httpx.Client(timeout=60) as client:
        response = post_openai(
            client, stage,
            f"{base_url}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json={
                "model": model,
                "temperature": 0,
                "max_tokens": 2000,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": instruction + "\nReturn a JSON object."},
                    {"role": "user", "content": content},
                ],
            },
        )
        response.raise_for_status()
    result = json.loads(response.json()["choices"][0]["message"]["content"])
    if not isinstance(result, dict):
        raise ValueError("Product Vision did not return an object.")
    return result


def _jewelry_prompt_model() -> str:
    return os.getenv("OPENAI_JEWELRY_PROMPT_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini"
