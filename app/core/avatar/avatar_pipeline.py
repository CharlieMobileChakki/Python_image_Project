"""Generate photographic and illustrated studio avatars, then save the result as PNG."""
from __future__ import annotations

import logging
import time
from typing import Any
import uuid

from PIL import Image

from app.core.avatar.avatar_cropper import crop_bust_up_portrait
from app.core.avatar.avatar_stylist import (
    analyze_avatar_identity,
    build_avatar_stylized_prompt,
    normalize_avatar_style,
    resolve_avatar_decoration,
)
from app.core.avatar.photo_avatar import compose_photo_avatar
from app.core.ai_generation.flux1_client import FLUX1_MODEL_LABEL, generate_image_via_flux1
from app.core.image_processing import image_to_base64_data_uri, load_image_bytes
from app.core.pipeline.pipeline_config import OUTPUT_DIR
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
    """Execute the complete stylized avatar generation pipeline for a user photo."""
    style = normalize_avatar_style(style)
    t_start = time.perf_counter()
    job_id = job_id or f"avatar_{uuid.uuid4().hex[:12]}"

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
        raw_img, face_box_2d=face_box_2d, target_size=1536, enhance=style != "realistic",
    )

    size = 2048 if quality.strip().lower() in ("high", "ultra") else 1536
    if style == "realistic":
        halo, resolved_doodle = resolve_avatar_decoration(avatar_info, halo_color, doodle_accent)
        resolved_halo = halo["name"]
        generated_img = compose_photo_avatar(cropped_ref, size, halo["hex"], resolved_doodle)
        diagnostics = {"engine": "Original Photo Composite", "source_photo_preserved": True}
        prompt = None
    else:
        prompt, resolved_halo, resolved_doodle = build_avatar_stylized_prompt(
            avatar_info=avatar_info,
            style=style,
            halo_color=halo_color,
            doodle_accent=doodle_accent,
            custom_prompt=custom_prompt,
        )
        try:
            generated_img, diagnostics = generate_image_via_flux1(
                reference_image=cropped_ref,
                prompt=prompt,
                width=size,
                height=size,
            )
        except Exception as exc:
            logger.error("Avatar synthesis failed | job_id=%s error=%s", job_id, exc)
            raise RuntimeError(f"Avatar synthesis failed: {exc}") from exc

    # Save the composed or generated PNG.
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_filename = f"{job_id}_avatar.png"
    out_path = OUTPUT_DIR / out_filename
    generated_img.save(out_path, format="PNG", optimize=True)

    elapsed_sec = round(time.perf_counter() - t_start, 2)
    elapsed_ms = round(elapsed_sec * 1000.0, 1)

    logger.info(
        "Completed avatar generation | job_id=%s file=%s time=%.2fs",
        job_id,
        out_filename,
        elapsed_sec,
    )

    base64_uri = image_to_base64_data_uri(generated_img) if include_base64 else None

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
        "avatar_base64": base64_uri,
        "style": style,
        "halo_color": resolved_halo,
        "doodle_accent": resolved_doodle,
        "identity_features": identity_obj.model_dump(),
        "resolution": f"{generated_img.width}x{generated_img.height}",
        "processing_time_sec": elapsed_sec,
        "execution_time_ms": elapsed_ms,
        "prompt_used": prompt,
        "engine": diagnostics.get("engine") or diagnostics.get("model", FLUX1_MODEL_LABEL),
        "gpu_name": diagnostics.get("gpu_name"),
        "diagnostics": diagnostics,
    }
