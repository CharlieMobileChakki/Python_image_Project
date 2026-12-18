"""API router for Multi-Garment & Accessory Virtual Try-On endpoint."""
from __future__ import annotations

import asyncio
from hashlib import sha256
import json
import logging
import os
import re
from time import monotonic
from typing import Any

from fastapi import APIRouter, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.responses import Response
from app.integrations.prompt_store import bind_prompt, run_with_prompts

from app.core.http import _resolve_base_url, get_semaphore, validate_and_read_image
from app.core.tryon.pipeline import TryOnOutputRejected, process_virtual_tryon_pipeline
from app.schemas import VirtualTryOnResponse

logger = logging.getLogger(__name__)
virtual_tryon_router = APIRouter()


async def _read_upload_group(
    uploads: list[UploadFile] | None,
    role_hint: str,
    max_items: int,
) -> list[dict[str, Any]]:
    """Validate and decode a group of uploaded files cleanly, always closing file handles."""
    if not uploads:
        return []
    entries: list[dict[str, Any]] = []
    for index, upload in enumerate(uploads[:max_items]):
        source_image_key = f"{role_hint}_{index + 1:03d}"
        bind_prompt(category=role_hint, item_id=f"upload_{role_hint}_{index}", source_image_key=source_image_key)
        try:
            raw = await validate_and_read_image(upload)
        finally:
            await upload.close()
        entries.append({
            "bytes": raw,
            "role_hint": role_hint,
            "source_image_key": source_image_key,
            "filename": upload.filename or f"{role_hint}.jpg",
        })
    return entries


@virtual_tryon_router.post(
    "/virtual-tryon",
    response_model=VirtualTryOnResponse,
    summary="Virtual Try-On & AI Outfit Stylist",
    description=(
        "Analyze uploaded user avatar, multiple wardrobe garments (shirts, pants, dresses, etc.), "
        "and accessories (watch, shoes, eyewear, jewelry, bags) via ChatGPT Vision, curate stylish "
        "combinations, and generate photorealistic virtual try-on looks preserving the user's exact face."
    ),
)
async def virtual_tryon(
    request: Request,
    response: Response,
    avatar: UploadFile = File(..., description="User portrait/avatar image whose exact face must be preserved."),
    garments: list[UploadFile] | None = File(None, description="Wardrobe garment images (shirts, pants, dresses, kurtas, etc.)."),
    tops: list[UploadFile] | None = File(None, description="Optional upper-body garments (shirts, t-shirts, jackets, tops)."),
    bottoms: list[UploadFile] | None = File(None, description="Optional lower-body garments (pants, jeans, trousers, skirts)."),
    outerwears: list[UploadFile] | None = File(None, description="Optional outerwear garments (blazers, jackets, coats)."),
    neckwears: list[UploadFile] | None = File(None, description="Optional neckwear garments (neckties, bowties, ties)."),
    drapes: list[UploadFile] | None = File(None, description="Optional draping garments (dupatta, odhni, chunni, stole, shawl, scarf)."),
    headwear: list[UploadFile] | None = File(None, description="Optional headwear garments (turbans, pagris, safas, headwraps)."),
    accessories: list[UploadFile] | None = File(None, description="Optional accessories (watch, shoes, sunglasses, bag, jewelry)."),
    pose: UploadFile | None = File(None, description="Optional pose reference image whose body posture and framing should be matched."),
    max_combinations: int = Form(1, ge=1, le=4, description="Legacy look count. Each try-on generates at most one image."),
    occasion: str = Form("smart_casual", description="Target styling occasion."),
    photography_style: str = Form("auto", description="Photography aesthetic: auto, premium_studio, editorial_lookbook, natural_casual, traditional_royal, streetwear_lifestyle."),
    pose_preference: str = Form("auto", description="Pose style: auto (natural contrapposto), relaxed_casual, confident_executive, traditional_graceful, classic_catalog."),
    pose_prompt: str | None = Form(None, max_length=2000, description="Saved pose direction from the admin pose catalog; skips repeat pose analysis."),
    x_pose_management_key: str | None = Header(None),
    quality: str = Form("auto", description="Quality preset: auto (1536x2048 by default; configurable via TRYON env settings), high (1536x2048), ultra (1696x2528), standard (832x1152)."),
    custom_prompt: str | None = Form(None, description="Optional extra styling prompt note."),
    include_base64: bool = Form(True),
    seed: int | None = Form(None),
    idempotency_key: str | None = Header(None, min_length=16, max_length=128),
):
    """Curate outfit pairings from multiple garments + accessories and render avatar try-on images."""
    if idempotency_key and idempotency_key.startswith("ai-stylist-"):
        linked_look_id = idempotency_key.removeprefix("ai-stylist-")
        if re.fullmatch(r"[a-fA-F0-9]{24}", linked_look_id):
            # Internal usage rows can join to AiLook without changing the app contract.
            bind_prompt(tryon_look_key=linked_look_id.lower())
    try:
        bind_prompt(category="avatar", item_id="avatar", source_image_key="avatar_001")
        avatar_bytes = await validate_and_read_image(avatar, expected="portrait")
    finally:
        await avatar.close()

    garment_entries = (
        await _read_upload_group(outerwears, role_hint="outerwear", max_items=4)
        + await _read_upload_group(tops, role_hint="top", max_items=6)
        + await _read_upload_group(neckwears, role_hint="neckwear", max_items=4)
        + await _read_upload_group(drapes, role_hint="drape", max_items=4)
        + await _read_upload_group(headwear, role_hint="headwear", max_items=4)
        + await _read_upload_group(bottoms, role_hint="bottom", max_items=6)
        + await _read_upload_group(garments, role_hint="auto", max_items=8)
    )[:12]
    if not garment_entries:
        raise HTTPException(
            status_code=400,
            detail="Please upload at least one garment photo in 'garments', 'tops', or 'bottoms'.",
        )

    accessory_entries = await _read_upload_group(accessories, role_hint="accessory", max_items=6)
    pose_bytes: bytes | None = None
    if pose is not None:
        try:
            bind_prompt(category="pose", item_id="pose", source_image_key="pose_001")
            if pose_prompt and pose_prompt.strip():
                expected_key = os.getenv("POSE_MANAGEMENT_API_KEY", "").strip()
                if not expected_key or x_pose_management_key != expected_key:
                    raise HTTPException(status_code=401, detail="Saved pose integration authorization failed.")
                from app.core.http import _read_image_upload
                pose_bytes = await _read_image_upload(pose)
            else:
                pose_bytes = await validate_and_read_image(pose)
        finally:
            await pose.close()
    bind_prompt(source_image_count=1 + len(garment_entries) + len(accessory_entries) + (1 if pose_bytes is not None else 0))
    bind_prompt(category=occasion, item_id="wardrobe", source_image_key=None)
    public_base = _resolve_base_url(request)

    async def render(generation_key: str | None = None):
        async with get_semaphore():
            return await run_with_prompts(
                request,
                process_virtual_tryon_pipeline,
                avatar_bytes=avatar_bytes,
                garment_entries=garment_entries,
                accessory_entries=accessory_entries,
                max_combinations=1,
                occasion=occasion,
                custom_prompt=custom_prompt,
                base_url=public_base,
                include_base64=include_base64,
                seed=seed,
                photography_style=photography_style,
                pose_preference=pose_preference,
                pose_prompt=pose_prompt,
                quality_preset=quality,
                pose_reference_bytes=pose_bytes,
                **({"generation_key": generation_key} if generation_key else {}),
            )

    try:
        if idempotency_key is None:
            result = await render()
        else:
            # Bind the key to the uploads and settings before sharing a running or completed job.
            fingerprint = sha256(json.dumps([
                sha256(avatar_bytes).hexdigest(),
                sha256(pose_bytes).hexdigest() if pose_bytes is not None else None,
                [[sha256(item["bytes"]).hexdigest(), item["role_hint"], item["filename"]]
                 for item in garment_entries + accessory_entries],
                occasion, custom_prompt, public_base, include_base64, seed,
                photography_style, pose_preference, quality,
                pose_prompt,
            ]).encode()).digest()
            generation_key = sha256(f"virtual-tryon:{idempotency_key}".encode()).hexdigest()
            jobs = getattr(request.app.state, "tryon_requests", None)
            if jobs is None:
                jobs = request.app.state.tryon_requests = {}
            now = monotonic()
            for key, (_, task, started) in list(jobs.items()):
                if task.done() and now - started > 900:
                    del jobs[key]
            if generation_key in jobs:
                previous_fingerprint, task, _ = jobs[generation_key]
                if fingerprint != previous_fingerprint:
                    raise HTTPException(status_code=409, detail="Idempotency-Key already used with different try-on inputs.")
                # Reuse successful work to avoid duplicate FLUX charges, but let
                # the queue retry a failed render with the same idempotency key.
                previous_failed = task.cancelled() or (
                    task.done() and task.exception() is not None
                )
                if previous_failed:
                    del jobs[generation_key]
            if generation_key not in jobs:
                if len(jobs) >= 32:
                    oldest_complete = next((key for key, (_, past, _) in jobs.items() if past.done()), None)
                    if oldest_complete is not None:
                        del jobs[oldest_complete]
                task = asyncio.create_task(render(generation_key))
                # Keep the generation running if the browser disconnects, and retain its outcome for a replay.
                jobs[generation_key] = (fingerprint, task, now)
                task.add_done_callback(lambda completed: None if completed.cancelled() else completed.exception())
            result = await asyncio.shield(task)
    except HTTPException:
        raise
    except TryOnOutputRejected as exc:
        logger.warning("Virtual try-on output rejected by quality review: %s", exc)
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        logger.error("Virtual try-on execution error: %s", exc)
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Unexpected error during virtual try-on synthesis")
        raise HTTPException(status_code=500, detail=f"Virtual try-on failed: {exc}") from exc

    first_url = None
    if result.get("combinations"):
        first_url = result["combinations"][0].get("url") or result["combinations"][0].get("output_png_url")
    result.setdefault("success", True)
    result.setdefault("image_url", first_url)
    result.setdefault("output_png_url", first_url)

    response.headers["X-Job-Id"] = result["job_id"]
    response.headers["X-Total-Combinations"] = str(result["total_combinations"])
    response.headers["X-Execution-Time-Ms"] = str(result["execution_time_ms"])
    return result
