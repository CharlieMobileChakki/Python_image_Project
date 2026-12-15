"""Generate realistic Seedream avatars and check their likeness before saving."""
from __future__ import annotations

import base64
from io import BytesIO
import logging
import time
from typing import Any
import uuid

from app.integrations.flux1.client import FLUX1_MODEL_LABEL, generate_image_via_flux1
from app.integrations.prompt_store import bind_prompt, record_prompt
from app.core.avatar.cropper import crop_bust_up_portrait
from app.core.avatar.stylist import (
    analyze_avatar_identity,
    build_seedream_avatar_prompt,
    normalize_avatar_style,
    resolve_avatar_decoration,
    review_seedream_avatar,
)
from app.core.avatar.photo_avatar import compose_photo_avatar
from app.core.image_processing import load_image_bytes
from app.config import OUTPUT_DIR
from app.schemas.avatar_schemas import AvatarIdentityFeatures

logger = logging.getLogger(__name__)


def process_avatar_pipeline(
    image_bytes: bytes,
    style: str = "realistic",
    halo_color: str = "auto",
    doodle_accent: str = "none",
    quality: str = "standard",
    include_base64: bool = False,
    custom_prompt: str | None = None,
    job_id: str | None = None,
) -> dict[str, Any]:
    """Edit a portrait with Seedream. Accept legacy style and prompt fields for compatibility."""
    style = normalize_avatar_style(style)
    t_start = time.perf_counter()
    job_id = job_id or f"avatar_{uuid.uuid4().hex[:12]}"
    bind_prompt(job_id=job_id, category=style, item_id="avatar")

    logger.info(
        "Starting avatar pipeline | job_id=%s style=%s halo=%s doodle=%s bytes=%d",
        job_id,
        style,
        halo_color,
        doodle_accent,
        len(image_bytes),
    )

    # 1. Decode user photo into RGB PIL image
    raw_img = load_image_bytes(image_bytes, normalize_color=True)

    # 2. Extract visual identity details via ChatGPT Vision
    avatar_info = analyze_avatar_identity(raw_img)

    # 3. Crop centered bust-up portrait reference using YuNet / Vision coordinates
    face_box_2d = avatar_info.get("face_box_2d")
    cropped_ref = crop_bust_up_portrait(
        raw_img, face_box_2d=face_box_2d, target_size=1536, enhance=False,
    )

    size = 2048 if quality.strip().lower() in ("high", "ultra") else 1536
    halo, resolved_doodle = resolve_avatar_decoration(avatar_info, halo_color, doodle_accent)
    prompt = build_seedream_avatar_prompt(halo, resolved_doodle)
    candidate, provider = generate_image_via_flux1(
        reference_image=cropped_ref,
        prompt=prompt,
        width=size,
        height=size,
    )
    decision = review_seedream_avatar(cropped_ref, candidate)
    record_prompt("avatar", style, job_id, "avatar", prompt, provider=provider)
    diagnostics = {
        "seedream_attempted": True,
        "seedream_job_id": provider.get("job_id"),
        "seedream_review": decision,
    }
    if decision == "accepted":
        generated_img = candidate
        engine = provider.get("model") or FLUX1_MODEL_LABEL
        diagnostics["portrait_style_verified"] = True
    else:
        logger.info("Using original-photo avatar | job_id=%s reason=%s", job_id, decision)
        generated_img = compose_photo_avatar(cropped_ref, size, halo["hex"], resolved_doodle)
        engine = "Original Photo (Seedream fallback)"
        diagnostics["source_photo_preserved"] = True

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_filename = f"{job_id}_avatar.png"
    out_path = OUTPUT_DIR / out_filename
    generated_img.save(out_path, format="PNG")

    preview_url = None
    try:
        preview = generated_img.copy()
        preview.thumbnail((800, 800))
        preview_filename = f"{job_id}_avatar_preview.webp"
        with BytesIO() as buffer:
            preview.save(buffer, format="WEBP", quality=86, method=3)
            (OUTPUT_DIR / preview_filename).write_bytes(buffer.getbuffer())
        preview_url = f"/outputs/{preview_filename}"
    except (OSError, ValueError) as exc:
        logger.warning("Avatar preview unavailable | job_id=%s error=%s", job_id, type(exc).__name__)

    base64_uri = None
    if include_base64:
        base64_uri = "data:image/png;base64," + base64.b64encode(out_path.read_bytes()).decode("ascii")

    elapsed_sec = round(time.perf_counter() - t_start, 2)
    elapsed_ms = round(elapsed_sec * 1000.0, 1)

    logger.info(
        "Completed avatar generation | job_id=%s file=%s time=%.2fs",
        job_id,
        out_filename,
        elapsed_sec,
    )

    identity_obj = AvatarIdentityFeatures(
        gender=avatar_info.get("gender", "unspecified"),
        expression=avatar_info.get("expression", "warm smile"),
        teeth_visible=bool(avatar_info.get("teeth_visible", False)),
        hair_details=avatar_info.get("hair_details", ""),
        eyewear=avatar_info.get("eyewear"),
        facial_hair=avatar_info.get("facial_hair"),
        skin_tone_and_complexion=avatar_info.get("skin_tone_and_complexion", ""),
        upper_garment=avatar_info.get("upper_garment", ""),
        distinctive_features=avatar_info.get("distinctive_features"),
    )

    return {
        "status": "success",
        "success": True,
        "job_id": job_id,
        "avatar_url": f"/outputs/{out_filename}",
        "output_png_url": f"/outputs/{out_filename}",
        "avatar_preview_url": preview_url,
        "avatar_base64": base64_uri,
        "style": style,
        "halo_color": halo["name"],
        "doodle_accent": resolved_doodle,
        "identity_features": identity_obj.model_dump(),
        "resolution": f"{generated_img.width}x{generated_img.height}",
        "processing_time_sec": elapsed_sec,
        "execution_time_ms": elapsed_ms,
        "engine": engine,
        "prompt_used": prompt,
        "diagnostics": diagnostics,
    }
