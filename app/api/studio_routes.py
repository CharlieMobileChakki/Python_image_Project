"""FastAPI router defining all endpoints for Arangtik Garment AI."""
from __future__ import annotations

import asyncio
from io import BytesIO
import logging
import os
from pathlib import Path
import time
from typing import Any
import uuid
import zipfile

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, Response
from starlette.concurrency import run_in_threadpool

from app.core.ai_generation.prompt_generator import analyze_jewelry_and_build_prompts, analyze_jewelry_views, is_jewelry_domain
from app.core.image_processing import load_image_bytes
from app.core.pipeline import OUTPUT_DIR, process_garment_pipeline
from app.core.pipeline.pipeline_config import CLOTH_RESOLUTION
from app.core.pipeline.studio_pipeline import execute_jewelry_studio_pipeline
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
    from app.core.ai_generation import get_worker_capacity
    return max(4, get_worker_capacity() * 2)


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
    from app.core.image_processing.content_validation import validate_image_subject

    image_bytes = await _read_image_upload(file)

    await run_in_threadpool(validate_image_subject, image_bytes, expected)
    return image_bytes


def _resolve_base_url(request: Request) -> str:
    base_url = str(request.base_url).rstrip("/")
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
            "stand_type": g.get("stand_type"),
            "presentation_mode": g.get("presentation_mode", "ghost_mannequin"),
            "detected_item_count": g.get("detected_item_count", 1),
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
    "bangles", "bangle", "kada", "bracelet", "anklet", "payal", "brooch",
}
MAX_JEWELRY_ANGLES = 5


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
    include_base64: bool = Form(False, description="Include Base64 data URI in JSON"),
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
        payload_bytes = await validate_and_read_image(file, expected="garment")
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
    upload_mode: str = Form("separate_products", description="separate_products, source_angles, or same_product_views"),
    jewelry_type: str = Form("auto", description="Category: 'auto', 'necklace', 'ring', 'earrings', 'bangles'"),
    custom_prompt: str | None = Form(None, description="Optional custom prompt override"),
    include_base64: bool = Form(False, description="Include Base64 data URI in JSON"),
    response_format: str = Form("json", description="'json' (default) or 'image_direct' for binary PNG stream"),
    item_count_override: int | None = Form(None, description="Optional piece count applied to each photo"),
) -> Any:
    """Generate studio images for separate products or one grouped product."""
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
    grouped = upload_mode == "same_product_views"
    batch_id = uuid.uuid4().hex[:10] if len(uploads) > 1 and not grouped else None

    try:
        if upload_mode not in {"separate_products", "same_product_views", "source_angles"}:
            raise HTTPException(status_code=422, detail="upload_mode must be separate_products, source_angles or same_product_views.")
        if grouped and not 2 <= len(uploads) <= MAX_JEWELRY_ANGLES:
            raise HTTPException(status_code=400, detail=f"Upload 2 to {MAX_JEWELRY_ANGLES} angles of the same jewelry product.")
        jewelry_norm = (jewelry_type or "auto").strip().lower()
        if jewelry_norm not in ALLOWED_JEWELRY_TYPES:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"Invalid jewelry_type '{jewelry_type}'. Allowed values: "
                    "'auto', 'necklace', 'ring', 'earrings', 'bangles'. "
                    "Please use POST /api/generate-cloth for clothing."
                ),
            )
        if batch_id and wants_image:
            raise HTTPException(status_code=400, detail="Use JSON response format for multiple jewelry photos.")

        if grouped:
            async with get_semaphore():
                images = [
                    await run_in_threadpool(load_image_bytes, await _read_image_upload(upload), normalize_color=True)
                    for upload in uploads
                ]
                plan = await run_in_threadpool(analyze_jewelry_views, images, jewelry_norm, custom_prompt)
                result = await run_in_threadpool(
                    execute_jewelry_studio_pipeline,
                    image_rgb=images[0],
                    angle_images=images,
                    job_id=uuid.uuid4().hex[:10],
                    include_base64=include_base64,
                    t_start=started,
                    jewelry_plan=plan,
                )
                results = [result]
        else:
            # Prepare all prompts and validate uploads before starting GPU generation.
            plans = []
            async with get_semaphore():
                for upload in uploads:
                    image_bytes = await _read_image_upload(upload)
                    image = await run_in_threadpool(load_image_bytes, image_bytes, normalize_color=True)
                    plans.append(await run_in_threadpool(
                        analyze_jewelry_and_build_prompts,
                        image,
                        jewelry_type=jewelry_norm,
                        custom_prompt=custom_prompt,
                        validate_upload=True,
                        **({"preserve_source_angle": True} if upload_mode == "source_angles" else {}),
                    ))
                    await upload.seek(0)

            results = []
            for index, (upload, plan) in enumerate(zip(uploads, plans), start=1):
                async with get_semaphore():
                    result = await run_in_threadpool(
                        process_garment_pipeline,
                        image_bytes=await upload.read(),
                        target_garment=jewelry_norm,
                        include_base64=include_base64,
                        custom_prompt=custom_prompt,
                        item_count_override=item_count_override,
                        force_jewelry=True,
                        jewelry_plan=plan,
                        job_id=f"{batch_id}_{index:03d}" if batch_id else None,
                    )
                    results.append(result)
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Jewelry pipeline error: {exc}") from exc
    finally:
        for upload in uploads:
            await upload.close()

    if batch_id:
        items = []
        for index, result in enumerate(results, start=1):
            for item in result["garments"]:
                items.append({**item, "garment_id": f"jewelry_{index:03d}"})
        result = {
            "job_id": batch_id,
            "garments": items,
            "execution_time_ms": round((time.perf_counter() - started) * 1000, 2),
        }
    else:
        result = results[0]

    if wants_image and result.get("garments"):
        top_item = result["garments"][0]
        png_path = OUTPUT_DIR / Path(top_item["output_png_url"]).name
        if png_path.exists():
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
        result, _resolve_base_url(request), include_base64, default_title="Luxury Jewelry Studio"
    )
    total_time_sec = round(result.get("execution_time_ms", 0) / 1000.0, 1)

    return {
        "status": "success",
        "total_garments": len(clean_items),
        "garments": clean_items,
        "processing_time_sec": total_time_sec,
        "execution_time_ms": result.get("execution_time_ms", int(total_time_sec * 1000)),
        "mode": result.get("mode", "jewelry_studio"),
        "diagnostics": result.get("diagnostics", {}),
        "job_id": result.get("job_id"),
        "success": True,
    }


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


@router.post("/set-gpu-url")
async def set_gpu_url_endpoint(
    url: str = Form(..., description="Remote GPU endpoint URL (RunPod https://api.runpod.ai/v2/<ID> or HTTP URL(s))"),
    api_key: str | None = Form(None, description="Optional updated API key (RunPod or X-API-Key)"),
) -> Any:
    """Dynamically update remote GPU endpoint URL(s) in-memory and in .env without restart."""
    from app.core.ai_generation import check_gpu_worker_health

    raw_urls = [u.strip().rstrip("/") for u in url.split(",") if u.strip()]
    if not raw_urls or any(not (u.startswith("http://") or u.startswith("https://")) for u in raw_urls):
        raise HTTPException(status_code=400, detail="Invalid URL. Each endpoint must start with http:// or https://")

    cleaned_url = ",".join(raw_urls)
    os.environ["QWEN_REMOTE_URL"] = cleaned_url
    if api_key is not None and api_key.strip():
        cleaned_key = api_key.strip()
        if "api.runpod.ai" in cleaned_url.lower():
            os.environ["RUNPOD_API_KEY"] = cleaned_key
        else:
            os.environ["QWEN_API_KEY"] = cleaned_key

    env_file = Path(".env")
    updates: dict[str, str] = {"QWEN_REMOTE_URL": f'"{cleaned_url}"'}
    if api_key is not None and api_key.strip():
        key_var = "RUNPOD_API_KEY" if "api.runpod.ai" in cleaned_url.lower() else "QWEN_API_KEY"
        updates[key_var] = f'"{api_key.strip()}"'

    if env_file.exists():
        try:
            lines = env_file.read_text(encoding="utf-8").splitlines()
            seen: set[str] = set()
            new_lines = []
            for line in lines:
                matched_key = next((k for k in updates if line.startswith(f"{k}=")), None)
                if matched_key:
                    new_lines.append(f"{matched_key}={updates[matched_key]}")
                    seen.add(matched_key)
                else:
                    new_lines.append(line)
            for k, v in updates.items():
                if k not in seen:
                    new_lines.append(f"{k}={v}")
            env_file.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
        except Exception:
            pass

    health = await run_in_threadpool(check_gpu_worker_health)
    return {
        "status": "ok",
        "configured_url": cleaned_url,
        "online": health.get("online", False),
        "gpu_health": health,
    }
