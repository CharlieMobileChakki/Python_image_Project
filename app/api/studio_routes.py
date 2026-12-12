"""FastAPI router defining all endpoints for Arangtik Garment AI."""
from __future__ import annotations

import asyncio
from io import BytesIO
import json
import logging
import os
from pathlib import Path
import re
import time
from typing import Any
import uuid
import zipfile

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
from PIL import Image
from starlette.concurrency import run_in_threadpool

from app.core.ai_generation.prompt_generator import analyze_jewelry_and_build_prompts, analyze_jewelry_views, is_jewelry_domain
from app.core.ai_generation.flux1_client import FLUX1_PARALLEL_JOBS, is_flux1_configured
from app.core.image_processing import content_validation, load_image_bytes
from app.core.image_processing.jewelry_display import JewelryCutoutError
from app.core.pipeline import OUTPUT_DIR, process_garment_pipeline
from app.core.pipeline.pipeline_config import CLOTH_RESOLUTION
from app.core.pipeline.studio_pipeline import JewelrySeedreamError, execute_jewelry_studio_pipeline
from app.schemas import ProcessGarmentResponse

logger = logging.getLogger(__name__)
router = APIRouter()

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


def _format_garment_items(
    result: dict[str, Any],
    base_url: str,
    include_base64: bool,
    default_title: str = "Studio Garment",
) -> list[dict[str, Any]]:
    formatted: list[dict[str, Any]] = []
    for g in result.get("garments", []):
        raw_url = g.get("url") or g.get("output_png_url") or ""
        full_url = f"{base_url}{raw_url}" if raw_url.startswith("/") else raw_url
        title = g.get("title") or g.get("recognized_label") or default_title
        formatted.append({
            "category": g.get("category", "product"),
            "title": title,
            "url": full_url,
            "resolution": g.get("resolution") or CLOTH_RESOLUTION,
            "output_png_url": full_url,
            "recognized_label": title,
            "garment_id": g.get("garment_id"),
            "output_png_base64": g.get("output_png_base64") if include_base64 else None,
            "base64": g.get("output_png_base64") if include_base64 else None,
            "stand_type": g.get("stand_type"),
            "presentation_mode": g.get("presentation_mode", "ghost_mannequin"),
            "detected_item_count": g.get("detected_item_count", 1),
            "source_upload_index": g.get("source_upload_index"),
            "validation_metrics": g.get("validation_metrics"),
            "engine": g.get("engine"),
            "gpu_name": g.get("gpu_name"),
            "gpu_job_id": g.get("gpu_job_id"),
            "runpod_job_id": g.get("runpod_job_id"),
            "views_analyzed": g.get("views_analyzed", 1),
            "source_angle": g.get("source_angle"),
            "angle_gallery": [
                {**angle, "url": base_url + angle["url"] if angle["url"].startswith("/") else angle["url"]}
                for angle in g["angle_gallery"]
            ] if g.get("angle_gallery") else None,
            "suggested_angles": g.get("suggested_angles"),
            "parent_outfit_id": g.get("parent_outfit_id"),
            "ensemble_role": g.get("ensemble_role"),
            "is_part_of_ensemble": g.get("is_part_of_ensemble", False),
            "processing_route": g.get("processing_route"),
            "geometry_metrics": g.get("geometry_metrics"),
            "fabric_details": g.get("fabric_details"),
            "taxonomy": g.get("taxonomy"),
            "validation_errors": g.get("validation_errors"),
            "trace": g.get("trace"),
        })
    return formatted


ALLOWED_JEWELRY_TYPES = {
    "auto", "all", "jewelry", "jewellery", "necklace", "haar", "choker", "pendant",
    "mangalsutra", "chain", "ring", "earrings", "earring", "jhumka", "jhumkas",
    "bangles", "bangle", "kada", "cuff", "bracelet", "anklet", "payal", "brooch",
    "nose_ring", "nose_stud", "nath", "septum_ring", "maang_tikka", "matha_patti",
    "armlet", "bajuband", "toe_ring", "bichiya", "waist_chain", "kamarband", "kamarbandh",
}
MAX_JEWELRY_ANGLES = 5


async def _stream_jewelry_products(job_id, jobs, run_product):
    """Send each completed result as soon as it becomes available, with periodic progress."""
    tasks = {
        asyncio.create_task(run_product(index, upload_index, plan)): (index, upload_index, plan)
        for index, (upload_index, plan) in enumerate(jobs, 1)
    }
    pending = set(tasks)
    try:
        yield json.dumps({"event": "started", "job_id": job_id, "total": len(tasks)}) + "\n"
        while pending:
            completed, pending = await asyncio.wait(pending, timeout=8, return_when=asyncio.FIRST_COMPLETED)
            if not completed:
                yield '{"event":"progress"}\n'
                continue
            for task in completed:
                index, upload_index, plan = tasks[task]
                try:
                    result = task.result()
                except Exception:
                    logger.exception("Jewelry product job failed | job=%s product=%s", job_id, index)
                    result = RuntimeError("This jewelry product could not be processed.")
                if isinstance(result, Exception):
                    yield json.dumps({
                        "event": "failed",
                        "product": plan.get("recognized_label") or plan.get("category") or "Jewelry",
                        "message": str(result),
                    }) + "\n"
                    continue
                for item in result["garments"]:
                    item["source_upload_index"] = upload_index
                    item["garment_id"] = f"jewelry_{index:03d}"
                yield json.dumps({
                    "event": "product", "index": index,
                    "garments": _format_garment_items(result, "", False),
                }) + "\n"
        yield '{"event":"finished"}\n'
    finally:
        for task in pending:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


@router.post(
    "/generate-cloth",
    response_model=ProcessGarmentResponse,
    response_model_exclude_none=True,
    summary="Direct 2048x2048 Studio Cloth & Garment Generator API",
)
async def generate_garment_endpoint(
    request: Request,
    file: UploadFile = File(None, description="Input clothing/garment image (model-worn or flat-lay apparel only)"),
    target_garment: str = Form("all", description="Target clothing filter: 'all', 'upper_clothes', 'tie', 'pants', 'dress', 'skirt', 'saree', 'lehenga'"),
    include_base64: bool = Form(True, description="Include Base64 data URI in JSON"),
    response_format: str = Form("json", description="'json' (default for API / UI) or 'image_direct' for binary PNG stream"),
    custom_prompt: str | None = Form(None, description="Optional custom prompt override"),
    item_count_override: int | None = Form(None, description="Optional manual quantity override"),
) -> Any:
    """Direct AI Studio Clothing/Garment Generation API (`2048x2048` white-background PNG)."""
    if is_jewelry_domain(target_garment):
        if file is not None:
            await file.close()
        raise HTTPException(
            status_code=422,
            detail="Jewelry categories are not supported on the Cloth API. Please use POST /api/generate-jewelry.",
        )

    if not file:
        raise HTTPException(status_code=400, detail="No clothing image provided. Please upload an apparel image.")

    try:
        payload_bytes = await _read_image_upload(file)
        recognition = await run_in_threadpool(content_validation.validate_image_subject, payload_bytes, "garment")
    except Exception:
        await file.close()
        raise

    payload_size = len(payload_bytes)
    client_host = request.client.host if request.client else "unknown"
    t_req = time.perf_counter()
    logger.info(
        "Incoming %s request | client=%s bytes=%d target=%s format=%s",
        request.url.path,
        client_host,
        payload_size,
        target_garment,
        response_format,
    )

    try:
        async with get_semaphore():
            result = await run_in_threadpool(
                process_garment_pipeline,
                image_bytes=payload_bytes,
                target_garment=target_garment,
                include_base64=include_base64,
                custom_prompt=custom_prompt,
                item_count_override=item_count_override,
                force_jewelry=False,
                requires_extraction=recognition.get("requires_extraction") is True,
            )
    except ValueError as exc:
        logger.warning("Validation error on %s (%s): %s", request.url.path, client_host, exc)
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        logger.error("GPU/Service error on %s (%s): %s", request.url.path, client_host, exc)
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Unhandled error on %s (%s): %s", request.url.path, client_host, exc)
        raise HTTPException(status_code=500, detail=f"Pipeline processing error: {exc}") from exc
    finally:
        await file.close()

    logger.info(
        "Completed %s in %.2fs | job_id=%s items=%d",
        request.url.path,
        time.perf_counter() - t_req,
        result.get("job_id"),
        len(result.get("garments", [])),
    )

    accept_hdr = request.headers.get("accept", "").lower()
    wants_image = (
        response_format.lower() in ("image_direct", "direct", "image", "stream", "png")
        or ("image/" in accept_hdr and "application/json" not in accept_hdr)
    )

    if wants_image and result.get("garments") and len(result["garments"]) == 1:
        top_garment = result["garments"][0]
        png_path = OUTPUT_DIR / Path(top_garment["output_png_url"]).name
        if png_path.exists():
            return FileResponse(
                path=png_path,
                media_type="image/png",
                filename=png_path.name,
                headers={
                    "X-Flow-Mode": result.get("mode", "studio_generation"),
                    "X-Garment-Category": top_garment["category"],
                    "X-Garment-Label": top_garment["recognized_label"],
                    "X-Execution-Time-Ms": str(result["execution_time_ms"]),
                    "X-Canvas-Size": top_garment.get("resolution") or CLOTH_RESOLUTION,
                },
            )

    clean_garments = _format_garment_items(result, _resolve_base_url(request), include_base64)
    total_time_sec = round(result.get("execution_time_ms", 0) / 1000.0, 1)

    return {
        "status": "success",
        "total_garments": len(clean_garments),
        "garments": clean_garments,
        "processing_time_sec": total_time_sec,
        "execution_time_ms": result.get("execution_time_ms", int(total_time_sec * 1000)),
        "mode": result.get("mode", "studio_generation"),
        "processing_route": result.get("processing_route"),
        "outfit_group": result.get("outfit_group"),
        "diagnostics": result.get("diagnostics", {}),
        "job_id": result.get("job_id"),
        "success": True,
    }


@router.post(
    "/generate-jewelry",
    response_model=ProcessGarmentResponse,
    response_model_exclude_none=True,
    summary="Jewelry Studio API with optional same-product angle gallery",
)
async def jewelry_studio_endpoint(
    request: Request,
    file: UploadFile = File(None, description="Single jewelry photo or first photo in the batch"),
    files: list[UploadFile] = File(None, description="Repeat this field for product photos or angles"),
    upload_mode: str = Form("source_angles", description="source_angles, separate_products, catalog_stand, or same_product_views"),
    generation_mode: str = Form("seedream", description="Seedream studio generation by default, or cutout for local processing"),
    jewelry_type: str = Form("auto", description="Optional jewelry category hint, such as necklace, ring, or earrings"),
    custom_prompt: str | None = Form(None, description="Legacy field. Jewelry uses a fixed white background."),
    include_base64: bool = Form(True, description="Include Base64 in JSON. Accept: application/json also includes it."),
    response_format: str = Form("json", description="json, image_direct for one PNG, or stream_json for Seedream progress"),
    item_count_override: int | None = Form(None, ge=1, description="Optional expected piece count per photo"),
) -> Any:
    """Generate one studio image per standalone item, pair, or set, or a hero from grouped views."""
    started = time.perf_counter()
    uploads = ([file] if file is not None else []) + list(files or [])
    if not uploads:
        raise HTTPException(status_code=400, detail="No jewelry image provided. Please upload at least one jewelry image.")

    accept_hdr = request.headers.get("accept", "").lower()
    wants_image = (
        response_format.lower() in ("image_direct", "direct", "image", "stream", "png")
        or ("image/" in accept_hdr and "application/json" not in accept_hdr)
    )
    upload_mode = upload_mode.strip().lower()
    response_format = response_format.strip().lower()
    # Explicit JSON clients can recover the PNG even if the proxy cannot serve the output URL.
    include_image_data = include_base64 or (
        response_format == "json" and "application/json" in accept_hdr
    )
    generation_mode = generation_mode.strip().lower()
    use_seedream = generation_mode == "seedream"
    grouped = upload_mode == "same_product_views"
    job_id = uuid.uuid4().hex[:10]
    cutout_failures = []
    failed_seedream_jobs = []
    inventory_time_ms = None

    try:
        if response_format == "stream_json" and (not use_seedream or grouped or wants_image):
            raise HTTPException(status_code=422, detail="stream_json requires Seedream in separate-product mode.")
        if generation_mode not in {"cutout", "seedream"}:
            raise HTTPException(status_code=422, detail="Use 'cutout' or 'seedream' for generation_mode.")
        if wants_image and not use_seedream:
            raise HTTPException(status_code=422, detail="Use Seedream to return a generated PNG.")
        if upload_mode not in {"separate_products", "same_product_views", "source_angles", "catalog_stand"}:
            raise HTTPException(status_code=422, detail="Invalid jewelry upload_mode.")
        if grouped and not 2 <= len(uploads) <= MAX_JEWELRY_ANGLES:
            raise HTTPException(status_code=400, detail=f"Upload 2 to {MAX_JEWELRY_ANGLES} angles of the same jewelry product.")
        jewelry_norm = (jewelry_type or "auto").strip().lower()
        if jewelry_norm not in ALLOWED_JEWELRY_TYPES:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"Invalid jewelry_type '{jewelry_type}'. Allowed values: "
                    f"{', '.join(sorted(ALLOWED_JEWELRY_TYPES))}. "
                    "Please use POST /api/generate-cloth for clothing."
                ),
            )
        if len(uploads) > 1 and not grouped and wants_image:
            raise HTTPException(status_code=400, detail="Use JSON response format for multiple jewelry photos.")
        if use_seedream and not is_flux1_configured():
            raise HTTPException(status_code=503, detail="Seedream requires FLUX1_API_KEY on the server.")

        if grouped:
            inventory_started = time.perf_counter()
            async with get_semaphore():
                images = [
                    await run_in_threadpool(
                        load_image_bytes, await _read_image_upload(upload),
                        normalize_color=True, preserve_transparency=True,
                    )
                    for upload in uploads
                ]
                plan = await run_in_threadpool(analyze_jewelry_views, images, jewelry_norm, custom_prompt)
                inventory_time_ms = round((time.perf_counter() - inventory_started) * 1000, 2)
                result = await run_in_threadpool(
                    execute_jewelry_studio_pipeline,
                    image_rgb=images[0],
                    angle_images=images,
                    job_id=job_id,
                    include_base64=include_image_data,
                    t_start=started,
                    jewelry_plan=plan,
                    use_seedream=use_seedream,
                    generate_visible_only=wants_image,
                )
                results = [result]
        else:
            # Validate all uploads before extracting any product.
            plans = []
            seedream_sources = []
            inventory_started = time.perf_counter()
            async with get_semaphore():
                for upload_index, upload in enumerate(uploads):
                    image_bytes = await _read_image_upload(upload)
                    image = await run_in_threadpool(
                        load_image_bytes, image_bytes, normalize_color=True, preserve_transparency=use_seedream,
                    )
                    recognition_image = image
                    if image.mode == "RGBA":
                        recognition_image = Image.new("RGB", image.size, "white")
                        recognition_image.paste(image, mask=image.getchannel("A"))
                    plan = await run_in_threadpool(
                        analyze_jewelry_and_build_prompts,
                        recognition_image,
                        jewelry_type=jewelry_norm,
                        custom_prompt=custom_prompt,
                        validate_upload=True,
                        preserve_source_angle=True,
                        group_products=True,
                    )
                    product_plans = plan.get("product_plans", [plan])
                    if item_count_override is not None:
                        counts = [product.get("item_count") for product in product_plans]
                        if None in counts:
                            raise ValueError(
                                f"Photo {upload_index + 1}: some jewelry pieces are obscured. "
                                "Use Auto or upload a photo with all pieces visible."
                            )
                        piece_count = sum(counts)
                        if piece_count != item_count_override:
                            raise ValueError(
                                f"Photo {upload_index + 1}: detected {piece_count} jewelry pieces, "
                                f"expected {item_count_override}. Use Auto or upload a clearer photo."
                            )
                    plans.append(product_plans)
                    if use_seedream:
                        seedream_sources.append(image)
                    else:
                        await upload.seek(0)
            inventory_time_ms = round((time.perf_counter() - inventory_started) * 1000, 2)

            output_count = sum(len(product_plans) for product_plans in plans)
            if wants_image and output_count > 1:
                raise HTTPException(status_code=400, detail="Use JSON response format for multiple jewelry outputs.")
            results = []
            jobs = [
                (upload_index, plan)
                for upload_index, product_plans in enumerate(plans) for plan in product_plans
            ]
            legacy_upload_index = -1
            legacy_image_bytes = b""

            async def run_product(output_index: int, upload_index: int, plan: dict[str, Any]) -> Any:
                nonlocal legacy_upload_index, legacy_image_bytes
                product_job_id = f"{job_id}_{output_index:03d}" if output_count > 1 else job_id
                try:
                    async with get_semaphore():
                        if use_seedream:
                            return await run_in_threadpool(
                                execute_jewelry_studio_pipeline,
                                image_rgb=seedream_sources[upload_index],
                                job_id=product_job_id,
                                include_base64=include_image_data,
                                jewelry_plan=plan,
                                use_seedream=True,
                                generate_visible_only=(
                                    wants_image or upload_mode == "catalog_stand"
                                    or (upload_mode == "source_angles" and output_count == 1
                                        and not plan.get("isolate_product"))
                                ),
                            )
                        if legacy_upload_index != upload_index:
                            legacy_image_bytes = await uploads[upload_index].read()
                            legacy_upload_index = upload_index
                        return await run_in_threadpool(
                            process_garment_pipeline,
                            image_bytes=legacy_image_bytes,
                            target_garment=jewelry_norm,
                            include_base64=include_image_data,
                            force_jewelry=True,
                            jewelry_plan=plan,
                            job_id=product_job_id,
                        )
                except (JewelryCutoutError, JewelrySeedreamError) as exc:
                    return exc

            if response_format == "stream_json":
                return StreamingResponse(
                    _stream_jewelry_products(job_id, jobs, run_product),
                    media_type="application/x-ndjson",
                    headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
                )
            if use_seedream:
                outcomes = await asyncio.gather(*(
                    run_product(index, upload_index, plan)
                    for index, (upload_index, plan) in enumerate(jobs, 1)
                ), return_exceptions=True)
            else:
                outcomes = [
                    await run_product(index, upload_index, plan)
                    for index, (upload_index, plan) in enumerate(jobs, 1)
                ]
            for output_index, ((upload_index, plan), result) in enumerate(zip(jobs, outcomes, strict=True), 1):
                if isinstance(result, Exception):
                    cutout_failures.append({
                        "source_upload_index": upload_index,
                        "product": plan.get("recognized_label") or plan.get("category") or "Jewelry",
                        "message": str(result),
                    })
                    if isinstance(result, JewelrySeedreamError):
                        failed_seedream_jobs.append(result)
                    continue
                if isinstance(result, BaseException):
                    raise result
                for item in result["garments"]:
                    item["source_upload_index"] = upload_index
                    item["garment_id"] = f"jewelry_{output_index:03d}"
                results.append(result)
            if not results:
                if failed_seedream_jobs:
                    raise failed_seedream_jobs[0]
                if outcomes and isinstance(outcomes[0], Exception):
                    raise outcomes[0]
                raise JewelryCutoutError("No jewelry products could be generated.")
    except HTTPException:
        raise
    except JewelrySeedreamError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Jewelry pipeline error: {exc}") from exc
    finally:
        for upload in uploads:
            await upload.close()

    if len(results) > 1 or cutout_failures:
        credits = [item.get("diagnostics", {}).get("flux1_credits") for item in results]
        credits.extend(failure.credits for failure in failed_seedream_jobs)
        result = {
            "job_id": job_id,
            "garments": [item for result in results for item in result["garments"]],
            "execution_time_ms": round((time.perf_counter() - started) * 1000, 2),
            "diagnostics": {
                "generation_mode": generation_mode,
                "flux1_credits": (
                    sum(credits) if use_seedream and all(type(value) is int for value in credits)
                    else None if use_seedream else 0
                ),
                "cutout_failures": cutout_failures,
                "products": [item.get("diagnostics", {}) for item in results],
            },
        }
    else:
        result = results[0]
    result.setdefault("diagnostics", {})["inventory_time_ms"] = inventory_time_ms

    if wants_image:
        items = result.get("garments", [])
        if len(items) != 1:
            raise HTTPException(status_code=500, detail="The generated image could not be returned.")
        top_item = items[0]
        png_path = OUTPUT_DIR / Path(top_item["output_png_url"]).name
        if not png_path.is_file():
            raise HTTPException(status_code=500, detail="The generated image file is unavailable.")
        return FileResponse(
            path=png_path,
            media_type="image/png",
            filename=png_path.name,
            headers={
                "X-Flow-Mode": result.get("mode", "jewelry_studio"),
                "X-Garment-Category": top_item["category"],
                "X-Garment-Label": top_item["recognized_label"],
                "X-Execution-Time-Ms": str(result.get("execution_time_ms", 0)),
                "X-Canvas-Size": "2048x2048",
            },
        )

    clean_items = _format_garment_items(
        result, _resolve_base_url(request), include_image_data, default_title="Luxury Jewelry Studio"
    )
    total_time_sec = round(result.get("execution_time_ms", 0) / 1000.0, 1)

    return {
        "status": "partial" if cutout_failures else "success",
        "total_garments": len(clean_items),
        "garments": clean_items,
        "processing_time_sec": total_time_sec,
        "execution_time_ms": result.get("execution_time_ms", int(total_time_sec * 1000)),
        "mode": result.get("mode", "jewelry_studio"),
        "diagnostics": result.get("diagnostics", {}),
        "job_id": result.get("job_id"),
        "success": True,
    }


@router.get("/jewelry-jobs/{job_id}/outputs")
async def get_saved_jewelry_outputs(job_id: str) -> dict[str, Any]:
    """Recover published images for one previously issued jewelry job ID."""
    if not re.fullmatch(r"[0-9a-f]{10}", job_id):
        raise HTTPException(status_code=404, detail="Jewelry job not found.")
    garments = []
    for path in sorted(OUTPUT_DIR.glob(f"{job_id}_*.png")):
        match = re.fullmatch(rf"{job_id}_(?:\d{{3}}_)?jewelry_([a-z0-9_]+)\.png", path.name)
        if match and path.is_file():
            garments.append({"category": match[1], "output_png_url": f"/api/outputs/{path.name}"})
    return {"job_id": job_id, "garments": garments}


@router.get("/outputs/{filename}")
async def get_output_image(filename: str) -> FileResponse:
    """Download or view a studio PNG or original jewelry angle."""
    file_path = OUTPUT_DIR / filename
    if not file_path.exists() or not file_path.is_file():
        raise HTTPException(status_code=404, detail="Requested image does not exist.")
    return FileResponse(
        path=file_path,
        media_type="image/png",
        filename=filename,
        content_disposition_type="inline" if filename.startswith("jewelry_angle_") else "attachment",
    )


@router.get("/download-batch-zip/{job_id}")
async def download_batch_zip(job_id: str) -> Response:
    """Download all generated studio PNGs for a given job in a single ZIP archive."""
    png_files = sorted(list(OUTPUT_DIR.glob(f"{job_id}_*.png")))
    if not png_files:
        raise HTTPException(status_code=404, detail="No generated images found for this job ID.")

    zip_buf = BytesIO()
    with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in png_files:
            zf.write(p, arcname=p.name)

    return Response(
        content=zip_buf.getvalue(),
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="arangtik_{job_id}_studio.zip"'},
    )


@router.post("/forward-downstream")
async def forward_downstream_endpoint(
    job_id: str = Form(..., description="Job ID of generated images"),
    target_api_url: str = Form(..., description="Destination API URL"),
) -> Any:
    """Forward all generated studio PNGs in one multipart request to a downstream API."""
    import httpx
    png_files = sorted(list(OUTPUT_DIR.glob(f"{job_id}_*.png")))
    if not png_files:
        raise HTTPException(status_code=404, detail="No generated images found for this job.")

    files_payload = [("files[]", (p.name, p.read_bytes(), "image/png")) for p in png_files]

    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(
                target_api_url,
                files=files_payload,
                data={"job_id": job_id, "total_garments": str(len(png_files))},
            )
            return {
                "success": resp.is_success,
                "status_code": resp.status_code,
                "forwarded_files_count": len(png_files),
                "downstream_response": resp.json() if "application/json" in resp.headers.get("content-type", "") else resp.text,
            }
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Downstream forward failed: {exc}") from exc


@router.post("/set-gpu-url", deprecated=True)
async def set_gpu_url_endpoint(
    url: str = Form(..., description="Legacy remote GPU endpoint URL"),
    api_key: str | None = Form(None, description="Legacy remote GPU key"),
) -> Any:
    """Keep the legacy route discoverable while the app uses hosted generation."""
    raise HTTPException(status_code=410, detail="Image generation uses Flux1.ai. Configure FLUX1_API_KEY on the app server.")
