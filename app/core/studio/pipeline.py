"""Master Pipeline Orchestrator: Direct 2048x2048 Studio Generation (Apparel & Jewelry)."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
import hashlib
import logging
import os
import time
from typing import Any
import uuid

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

from app.core.studio.prompts import (
    analyze_garment_and_build_prompts,
    analyze_jewelry_and_build_prompts,
    is_jewelry_domain,
)
from app.integrations.flux1.client import FLUX1_MODEL_LABEL, FLUX1_PARALLEL_JOBS, generate_image_via_flux1
from app.core.studio.prompts import (
    APPAREL_ONLY_CATEGORIES,
    SOURCE_POSE_JEWELRY_STANDS,
    jewelry_design_evidence,
    jewelry_stand_for_product,
    review_cloth_fidelity,
    review_jewelry_fidelity,
)
from app.core.image_processing import (
    calibrate_product_colors,
    image_to_base64_data_uri,
    load_image_bytes,
    validate_product_output,
)
from app.config import CLOTH_CANVAS_SIZE, CLOTH_RESOLUTION, OUTPUT_DIR
from app.core.image_processing.image_utils import reference_box_pixels
from app.core.image_processing.jewelry_display import (
    JewelryCutoutError,
    find_high_contrast_jewelry,
    find_nested_jewelry_cutout,
    has_jewelry_cutout,
    jewelry_reference_crop,
    recover_chromatic_jewelry_cutout,
    recover_textured_jewelry_cutout,
    render_jewelry_cutout,
)
from app.core.image_processing.smart_router import (
    ProcessingRoute,
    classify_image_processing_route,
    detect_human_presence,
    process_isolated_catalogue_route,
)
from app.schemas.fashion_taxonomy import resolve_fashion_taxonomy
from app.schemas.outfit_grouping import ParentOutfit, create_parent_outfit_from_items


from .prompts.cloth_generation import (
    DUPATTA_REFERENCE, FABRIC_PREVIEW, _TROUSER_SEPARATES, _UPPER_SEPARATES,
    _build_outfit_generation_plan, build_seedream_cloth_inputs, build_seedream_cloth_prompt,
)
from .prompts.jewelry_generation import build_jewelry_inputs, build_visible_jewelry_prompt
from app.integrations.prompt_store import bind_prompt, record_prompt

logger = logging.getLogger(__name__)

_SEPARATE_CROP_CATEGORIES = _UPPER_SEPARATES | _TROUSER_SEPARATES | {"skirt", "tie", "scarf", "stole", "shawl", "dupatta"}


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_pil_rgb(img: Image.Image) -> str:
    return hashlib.sha256(img.convert("RGB").tobytes()).hexdigest()

_JEWELRY_STAND_MAP = {
    "earrings": "beige_velvet_brass_t_bar_stand",
    "jhumkas": "beige_velvet_brass_t_bar_stand",
    "ring": "beige_velvet_brass_ring_block",
    "bangles": "beige_velvet_brass_bangle_bar",
    "kada": "beige_velvet_brass_bangle_bar",
}


def enhance_jewelry_micro_relief(image: Image.Image) -> Image.Image:
    """Enhance micro-relief carvings, leaf veins, and bead borders for jewelry conditioning via CLAHE."""
    try:
        rgb = np.array(image.convert("RGB"))
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
        enhanced_lab = cv2.merge((clahe.apply(l_ch), a_ch, b_ch))
        return Image.fromarray(cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2RGB))
    except Exception as exc:
        logger.warning("CLAHE micro-relief enhancement failed (%s); using original image.", exc)
        return image


def _fit_square_white_canvas(crop_img: Image.Image, category: str, target_square: int = 1400) -> Image.Image:
    """Scale image onto a centered square white canvas and apply CLAHE if jewelry."""
    cw, ch = crop_img.size
    scale = (target_square * 0.88) / float(max(cw, ch))
    nw = max(1, int(cw * scale))
    nh = max(1, int(ch * scale))
    resized = crop_img.resize((nw, nh), Image.Resampling.LANCZOS)

    square_canvas = Image.new("RGB", (target_square, target_square), (255, 255, 255))
    square_canvas.paste(resized, ((target_square - nw) // 2, (target_square - nh) // 2))
    return enhance_jewelry_micro_relief(square_canvas) if is_jewelry_domain(category) else square_canvas


def get_optimal_item_reference_crop(
    image: Image.Image,
    category: str,
    box_2d: list[int | float] | tuple[int | float, ...] | None = None,
    total_items: int = 1,
) -> Image.Image:
    """Produce a square-conditioned reference image centered for Qwen visual conditioning."""
    try:
        w, h = image.size
        target_square = 1400 if is_jewelry_domain(category) else 1536

        if category in ("earrings", "jhumkas") and total_items > 1:
            use_heuristic = True
            crop_l, crop_t, crop_r, crop_b = 0, 0, w, h
            if box_2d and isinstance(box_2d, (list, tuple)) and len(box_2d) == 4:
                ymin, xmin, ymax, xmax = [float(v) for v in box_2d]
                is_norm_1 = all(0.0 <= v <= 1.0 for v in (ymin, xmin, ymax, xmax))
                sx = w if is_norm_1 else (w / 1000.0)
                sy = h if is_norm_1 else (h / 1000.0)
                left, top, right, bottom = int(xmin * sx), int(ymin * sy), int(xmax * sx), int(ymax * sy)

                if (bottom - top) > 40 and top < h * 0.6 and bottom < h * 0.75:
                    box_w = right - left
                    box_h = bottom - top
                    if box_w < box_h * 0.65:
                        left = max(0, min(left, w - right))
                        right = min(w, max(right, w - left))
                        box_w = right - left

                    pad_x, pad_y = int(box_w * 0.12), int(box_h * 0.12)
                    crop_l, crop_t = max(0, left - pad_x), max(0, top - pad_y)
                    crop_r, crop_b = min(w, right + pad_x), min(h, bottom + pad_y)
                    use_heuristic = False

            if use_heuristic:
                crop_l, crop_t = max(0, int(w * 0.28)), max(0, int(h * 0.04))
                crop_r, crop_b = min(w, int(w * 0.72)), min(h, int(h * 0.56))

            return _fit_square_white_canvas(image.crop((crop_l, crop_t, crop_r, crop_b)), category, target_square)

        cat_str = str(category or "").strip().lower()
        is_lower_body = cat_str in ("pants", "skirt", "churidar", "salwar", "palazzo", "sharara", "pyjama", "pajama", "bottoms") or "pant" in cat_str
        is_dupatta_scarf = cat_str in ("dupatta", "scarf", "stole", "shawl", "wrap") or "dupatta" in cat_str
        is_ethnic_kurta_dress = (
            cat_str in ("kurta", "kurti", "dress", "tunic", "salwar_suit", "suit", "anarkali", "sherwani", "robe", "gown", "kaftan", "upper_clothes")
            or any(k in cat_str for k in ("kurta", "kurti", "tunic", "anarkali", "dress", "salwar"))
        )

        # Sanity check for lower-body garments: if box is restricted to upper torso (ymax <= 650) on a full-body image,
        # the box erroneously targeted the torso/kurta. Fall back to lower-body heuristic crop.
        if is_lower_body and box_2d and isinstance(box_2d, (list, tuple)) and len(box_2d) == 4:
            ymin_val, _, ymax_val, _ = [float(v) for v in box_2d]
            norm_ymax = ymax_val if any(v > 1.0 for v in (ymin_val, ymax_val)) else (ymax_val * 1000.0)
            if norm_ymax <= 650 and h > w * 1.1:
                logger.warning(
                    "Detected upper-body box for lower-body garment '%s' (ymax=%.1f). Using lower-body crop heuristic.",
                    cat_str,
                    norm_ymax,
                )
                crop_t = int(h * 0.52)
                crop_b = min(h, int(h * 0.99))
                crop_l = max(0, int(w * 0.15))
                crop_r = min(w, int(w * 0.85))
                return _fit_square_white_canvas(image.crop((crop_l, crop_t, crop_r, crop_b)), cat_str, target_square)

        # Sanity check for dupatta/scarf: if box is missing or identical to center torso box, crop draped side
        if is_dupatta_scarf and box_2d and isinstance(box_2d, (list, tuple)) and len(box_2d) == 4:
            ymin_val, xmin_val, ymax_val, xmax_val = [float(v) for v in box_2d]
            norm_xmin = xmin_val if any(v > 1.0 for v in (ymin_val, xmin_val, ymax_val, xmax_val)) else (xmin_val * 1000.0)
            norm_xmax = xmax_val if any(v > 1.0 for v in (ymin_val, xmin_val, ymax_val, xmax_val)) else (xmax_val * 1000.0)
            norm_ymax = ymax_val if any(v > 1.0 for v in (ymin_val, xmin_val, ymax_val, xmax_val)) else (ymax_val * 1000.0)
            if norm_xmin >= 200 and norm_xmax <= 800 and norm_ymax <= 650 and h > w * 1.1:
                logger.warning(
                    "Detected center chest box for dupatta '%s'. Using draped side crop heuristic.",
                    cat_str,
                )
                crop_t = int(h * 0.15)
                crop_b = min(h, int(h * 0.92))
                crop_l = max(0, int(w * 0.05))
                crop_r = min(w, int(w * 0.65))
                return _fit_square_white_canvas(image.crop((crop_l, crop_t, crop_r, crop_b)), cat_str, target_square)

        if box_2d and isinstance(box_2d, (list, tuple)) and len(box_2d) == 4:
            ymin, xmin, ymax, xmax = [float(v) for v in box_2d]
            is_norm_1 = all(0.0 <= v <= 1.0 for v in (ymin, xmin, ymax, xmax))
            sx = w if is_norm_1 else (w / 1000.0)
            sy = h if is_norm_1 else (h / 1000.0)
            left, top, right, bottom = int(xmin * sx), int(ymin * sy), int(xmax * sx), int(ymax * sy)
            box_w, box_h = right - left, bottom - top

            norm_ymax = ymax if is_norm_1 else (ymax / 1000.0)
            is_full_length_dress = any(k in cat_str for k in ("dress", "gown", "maxi", "anarkali", "saree", "sari", "lehenga"))
            if is_full_length_dress and h > w * 1.1:
                logger.info("Extending crop bottom for full-length garment '%s' to protect skirt/drape/train.", cat_str)
                bottom = max(bottom, int(h * 0.98))
                if box_w < int(w * 0.50):
                    left = min(left, int(w * 0.14))
                    right = max(right, int(w * 0.86))
                    box_w = right - left
                box_h = bottom - top
            elif is_lower_body and norm_ymax >= 0.72 and h > w * 1.1:
                # Protect ankle cuffs and hem embroidery/zari borders on floor-grazing palazzo/sharara/trousers
                bottom = max(bottom, int(h * 0.97))
                box_h = bottom - top
            elif is_ethnic_kurta_dress and norm_ymax <= 0.70 and h > w * 1.1:
                logger.info(
                    "Extending crop bottom for ethnic garment '%s' (norm_ymax=%.2f) to protect hem border.",
                    cat_str,
                    norm_ymax,
                )
                bottom = max(bottom, int(h * 0.84))
                box_h = bottom - top

            if box_w >= 30 and box_h >= 30 and (box_w < w * 0.95 or box_h < h * 0.95):
                is_multi_upper = total_items > 1 and not is_lower_body and not is_ethnic_kurta_dress
                pad_x = max(int(box_w * 0.18), 50) if (is_lower_body or is_ethnic_kurta_dress) else int(box_w * 0.08)
                pad_y_top = int(box_h * 0.03) if is_multi_upper else max(int(box_h * 0.10), 30)
                pad_y_bottom = (
                    int(box_h * 0.03) if is_multi_upper
                    else (max(int(box_h * 0.16), 50) if is_ethnic_kurta_dress else int(box_h * 0.10))
                )
                cropped = image.crop((
                    max(0, left - pad_x),
                    max(0, top - pad_y_top),
                    min(w, right + pad_x),
                    min(h, bottom + pad_y_bottom),
                ))
                return _fit_square_white_canvas(cropped, category, target_square)

        if abs(w - h) > 20 or max(w, h) < 1000:
            return _fit_square_white_canvas(image, category, target_square)

        return image
    except Exception as exc:
        logger.warning("Failed to condition item reference (%s); using full image.", exc)
        return image


def _save_jewelry_output(
    item_ref: Image.Image,
    generated_raw: Image.Image,
    out_filename: str,
) -> Image.Image:
    """Calibrate, sharpen, upscale to 2048x2048 RGB, and write PNG for jewelry outputs."""
    calibrated = calibrate_product_colors(item_ref, generated_raw)
    sharpened = calibrated.convert("RGB").filter(ImageFilter.UnsharpMask(radius=1.5, percent=135, threshold=1))
    hd_output = sharpened.resize((2048, 2048), Image.Resampling.LANCZOS)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    hd_output.save(OUTPUT_DIR / out_filename, format="PNG", compress_level=1)
    return hd_output


def _prepare_outfit_reference(image: Image.Image, boxes: list[Any], wearer_boxes: Any) -> Image.Image:
    """Build a single reference from the visible garments and blank localized wearer features."""
    garment_bounds = [bounds for box in boxes if (bounds := reference_box_pixels(image, box)) is not None]
    crop_bounds = (0, 0, *image.size)
    if garment_bounds and len(garment_bounds) == len(boxes):
        reference = Image.new("RGB", image.size, "white")
        for bounds in garment_bounds:
            reference.paste(image.crop(bounds), bounds[:2])
        crop_bounds = (
            min(bounds[0] for bounds in garment_bounds),
            min(bounds[1] for bounds in garment_bounds),
            max(bounds[2] for bounds in garment_bounds),
            max(bounds[3] for bounds in garment_bounds),
        )
    else:
        reference = image.copy()

    if isinstance(wearer_boxes, list):
        exclusion = Image.new("L", image.size)
        draw = ImageDraw.Draw(exclusion)
        for box in wearer_boxes:
            if bounds := reference_box_pixels(image, box):
                left, top, right, bottom = bounds
                draw.rectangle((left, top, right - 1, bottom - 1), fill=255)
        # Ignore malformed localization that would wipe out most of the clothing reference.
        crop_area = (crop_bounds[2] - crop_bounds[0]) * (crop_bounds[3] - crop_bounds[1])
        if exclusion.crop(crop_bounds).histogram()[255] <= crop_area * 0.35:
            reference.paste("white", (0, 0, *image.size), exclusion)
    return reference.crop(crop_bounds)


def _has_side_by_side_outfits(image: Image.Image) -> bool:
    """Look for two broad, full-height bodies separated by white at chest and hem.

    Allow sleeves to touch at the waist. A leg gap alone is insufficient.
    """
    rgb = np.asarray(image.convert("RGB").resize((160, 160), Image.Resampling.BOX))
    fabric = rgb.min(axis=2) < 235
    rows = np.flatnonzero(fabric.sum(axis=1) >= 16)
    if len(rows) < 80:
        return False
    body = fabric[rows[0]:rows[-1] + 1]
    height = len(body)
    chest = body[height // 8:height * 2 // 5]
    lower = body[height * 2 // 3:height * 9 // 10]
    for region in (chest, lower):
        # Both quarter points must be occupied by substantial garment panels.
        if min(region[:, 24:56].mean(), region[:, 104:136].mean()) < 0.7:
            return False
    gap = (chest.mean(axis=0) < 0.15) & (lower.mean(axis=0) < 0.15)
    # Require a continuous white strip at least four pixels wide near the center.
    return bool(np.convolve(gap[68:92], np.ones(4), mode="valid").max() == 4)


def generate_checked_cloth(plan, prompt, generate, *, job_id=None, item_id="garment_001", **options):
    """Retry one split catalog render before either cloth endpoint can publish it."""
    base_idempotency_key = options.pop("idempotency_key", None)
    check_layout = plan.get("outfit_component_count") or plan.get("includes_dupatta") or (
        plan.get("category") in {"dress", "kurta", "kurti", "gown", "anarkali", "salwar_suit"}
    )
    for attempt in range(2):
        attempt_options = dict(options)
        if base_idempotency_key:
            attempt_options["idempotency_key"] = f"{base_idempotency_key}:layout:{attempt}"
        image, meta = generate(prompt=prompt, **attempt_options)
        record_prompt("cloth", plan.get("category"), job_id, item_id, prompt,
                      provider=meta, plan_prompt=plan.get("prompt"))
        if not check_layout or not _has_side_by_side_outfits(image):
            return image, meta, prompt
        if attempt == 0:
            logger.warning("Split outfit detected for %s %s. Retrying once.", job_id, item_id)
            prompt = ("Place a single neckline and bodice at the exact center of the frame. "
                      "Render the outfit once only with white space on both sides. " + prompt)
    raise RuntimeError("Cloth Studio produced duplicate outfits twice. No catalog image was saved.")


def _process_single_planned_garment(
    idx: int,
    plan: dict[str, Any],
    total_planned: int,
    image_rgb: Image.Image,
    job_id: str,
    include_base64: bool,
    item_count_override: int | None,
    route_label: str = "route_c_human_worn",
) -> tuple[dict[str, Any], float, float]:
    """Generate a single planned apparel or jewelry item directly on remote GPU."""
    cat_key = plan["category"]
    cat_label = plan["recognized_label"]
    g_id = f"garment_{idx + 1:03d}"
    bind_prompt(job_id=job_id, item_id=g_id, category=cat_key)
    is_jewelry = is_jewelry_domain(cat_key)
    expected_cnt = item_count_override or plan.get("item_count") or 1
    is_complete_outfit = bool(plan.get("outfit_component_count"))
    source_preview = bool(plan.get("cropped_by_frame")) and not is_complete_outfit and not is_jewelry

    if is_complete_outfit:
        item_ref_image = _prepare_outfit_reference(
            image_rgb, plan["outfit_component_boxes"], plan.get("wearer_exclusion_boxes"),
        )
    elif is_jewelry:
        item_ref_image = get_optimal_item_reference_crop(
            image=image_rgb,
            category=cat_key,
            box_2d=plan.get("box_2d"),
            total_items=total_planned,
        )
    else:
        item_ref_image = prepare_cloth_reference(image_rgb, plan, total_planned)

    if str(plan.get("prompt_source", "")).startswith("openai:") and plan.get("box_2d"):
        source_region = reference_box_pixels(image_rgb, plan.get("box_2d"))
        if source_region:
            item_ref_image = image_rgb.crop(source_region)

    if source_preview:
        reference_image, studio_prompt = item_ref_image, FABRIC_PREVIEW
    elif is_jewelry:
        reference_image, studio_prompt = item_ref_image, plan["prompt"]
    else:
        reference_image, studio_prompt = build_seedream_cloth_inputs(image_rgb, plan, item_ref_image)

    logger.info(
        "[TRACE SEEDREAM INPUT] Item %d: category=%s, label=%s, box_2d=%s, crop_size=%s, prompt_len=%d, collar=%s, closure=%s, fit=%s, wash=%s, details=%s, asym=%s",
        idx + 1,
        cat_key,
        cat_label,
        plan.get("box_2d"),
        item_ref_image.size,
        len(studio_prompt),
        plan.get("collar_style"),
        plan.get("closure_state"),
        plan.get("trouser_fit"),
        plan.get("wash_and_finish"),
        plan.get("distinctive_details"),
        plan.get("asymmetric_features"),
    )

    negative_prompt_val = plan.get("negative_constraints")

    t_gpu_start = time.perf_counter()
    if is_complete_outfit and reference_box_pixels(image_rgb, plan.get("dupatta_box_2d")):
        drape_reference = _prepare_outfit_reference(
            image_rgb, [plan["dupatta_box_2d"]], plan.get("wearer_exclusion_boxes"),
        )
        reference_image = [item_ref_image, drape_reference]
        studio_prompt += DUPATTA_REFERENCE
    generation_size = (1024, 1024) if is_jewelry else CLOTH_CANVAS_SIZE
    generation_options = dict(
        reference_image=reference_image,
        negative_prompt=negative_prompt_val if is_jewelry else None,
        width=generation_size[0],
        height=generation_size[1],
        require_native_size=not is_jewelry,
        idempotency_key=f"{job_id}:{g_id}:cloth",
    )
    if source_preview:
        generated_raw = render_cloth_source_preview(image_rgb, plan)
        gpu_meta = {"model": "Original Photo (Fabric Detail)", "job_id": "local_source_preview", "gpu_name": None}
    elif is_jewelry:
        generated_raw, gpu_meta = generate_image_via_flux1(prompt=studio_prompt, **generation_options)
        record_prompt(
            "jewellery", cat_key, job_id, g_id,
            studio_prompt, provider=gpu_meta, plan_prompt=plan.get("prompt"),
        )
    else:
        generated_raw, gpu_meta, studio_prompt = generate_checked_cloth(
            plan, studio_prompt, generate_image_via_flux1, job_id=job_id, item_id=g_id, **generation_options,
        )
    fidelity_issues = None
    cloth_fidelity_enabled = os.getenv("CLOTH_FIDELITY_REVIEW_ENABLED", "false").strip().lower() in {"1", "true", "yes"}
    if cloth_fidelity_enabled and not source_preview and not is_jewelry and not is_complete_outfit and str(plan.get("prompt_source", "")).startswith("openai:"):
        try:
            fidelity_issues = review_cloth_fidelity(image_rgb, generated_raw, plan)
        except Exception:
            logger.warning("Cloth fidelity comparison failed for %s %s.", job_id, g_id, exc_info=True)
    if is_complete_outfit and detect_human_presence(generated_raw):
        logger.info("Rejecting outfit %s because the generated image still shows a wearer.", job_id)
        raise RuntimeError("Cloth Studio could not remove the wearer from the outfit. No catalog image was saved.")
    gpu_ms = round((time.perf_counter() - t_gpu_start) * 1000, 2)

    t_post_start = time.perf_counter()
    if is_jewelry:
        out_filename = f"{job_id}_{g_id}_jewelry_{cat_key}.png"
        final_output = _save_jewelry_output(item_ref_image, generated_raw, out_filename)
        stand = _JEWELRY_STAND_MAP.get(cat_key, "beige_velvet_brass_neck_bust")
        val_res = validate_product_output(item_ref_image, final_output, expected_count=expected_cnt, plan=plan)
    else:
        final_output = prepare_cloth_canvas(generated_raw)
        out_filename = f"{job_id}_{g_id}.png"
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        final_output.save(OUTPUT_DIR / out_filename, format="PNG", compress_level=1)
        stand = None
        if source_preview:
            val_res = {
                "verified": False,
                "quality_tier": "needs_review",
                "validation_scope": "source_fabric_detail",
                "errors": ["Original fabric detail from a cropped garment. A full garment photo is needed for a catalog view."],
            }
        elif is_complete_outfit:
            # A worn source scene and a layered studio render have different framing and occlusion.
            # The single-garment masks cannot reliably measure color or hem embroidery per component.
            val_res = {
                "verified": False,
                "quality_tier": "needs_review",
                "validation_scope": "assembled_outfit",
                "source_component_count": plan["outfit_component_count"],
                "errors": ["Compare the assembled image with the source for every piece, fabric color and embroidered border."],
            }
        elif str(plan.get("prompt_source", "")).startswith("openai:"):
            val_res = validate_product_output(
                image_rgb, final_output, expected_count=expected_cnt, plan=plan
            )
            val_res.update(verified=False, quality_tier="needs_review")
            val_res["errors"] = [
                *(val_res.get("errors") or []),
                "Human review required. Per-item source region contains wearer pixels.",
            ]
        else:
            val_res = validate_product_output(item_ref_image, final_output, expected_count=1, plan=plan)
            if fidelity_issues:
                val_res.update(
                    verified=False, quality_tier="rejected",
                    errors=[*(val_res.get("errors") or []), *fidelity_issues],
                )
            elif fidelity_issues is None and str(plan.get("prompt_source", "")).startswith("openai:"):
                if val_res.get("quality_tier") != "rejected":
                    val_res.update(verified=False, quality_tier="needs_review")
                val_res["errors"] = [*(val_res.get("errors") or []), "Source-image fidelity comparison unavailable."]
    postprocess_ms = round((time.perf_counter() - t_post_start) * 1000, 2)

    val_conf = val_res.get("mask_quality", None if is_complete_outfit else 0.98)
    b64_data = image_to_base64_data_uri(final_output) if include_base64 else None
    tax_node = resolve_fashion_taxonomy(cat_key, label=cat_label, description=studio_prompt)
    engine_name = gpu_meta.get("model", FLUX1_MODEL_LABEL)

    item_payload = {
        "garment_id": g_id,
        "category": cat_key,
        "recognized_label": cat_label,
        "title": cat_label,
        "stand_type": stand,
        "presentation_mode": "source_fabric_detail" if source_preview else ("mode_c_display_stand" if is_jewelry else "ghost_mannequin"),
        "detected_item_count": plan["outfit_component_count"] if is_complete_outfit else val_res.get("detected_count", expected_cnt),
        "validation_metrics": val_res,
        "image": out_filename,
        "url": f"/api/outputs/{out_filename}",
        "output_png_url": f"/api/outputs/{out_filename}",
        "confidence": val_conf,
        "coverage_percentage": round(100.0 / max(1, total_planned), 1),
        "priority": "first_priority",
        "is_fused": False,
        "repaired": not source_preview,
        "repair_method": None if source_preview else f"chatgpt_vision + {gpu_meta.get('model', 'qwen_gpu')}",
        "engine": engine_name,
        "gpu_name": gpu_meta.get("gpu_name", "NVIDIA GPU"),
        "runpod_queue_time_ms": gpu_meta.get("runpod_queue_time_ms"),
        "runpod_execution_time_ms": gpu_meta.get("runpod_execution_time_ms"),
        "gpu_job_id": gpu_meta.get("job_id") or gpu_meta.get("runpod_job_id") or "gpu_direct",
        "runpod_job_id": gpu_meta.get("runpod_job_id") or gpu_meta.get("job_id"),
        "resolution": f"{final_output.width}x{final_output.height}",
        "width": final_output.width,
        "height": final_output.height,
        "image_dimensions": list(final_output.size),
        "output_png_base64": b64_data,
        "garment_preservation_status": (
            "needs_review" if is_complete_outfit or source_preview else ("preserved" if val_res.get("verified", True) else "modified")
        ),
        "validation_errors": val_res.get("errors", []),
        "processing_route": route_label,
        "gender_category": plan.get("gender_category"),
        "is_part_of_ensemble": bool(plan.get("is_part_of_ensemble", False)),
        "ensemble_role": plan.get("ensemble_role"),
        "geometry_metrics": val_res.get("geometry_metrics"),
        "taxonomy": tax_node.model_dump(),
        "fabric_details": tax_node.fabric.model_dump(),
        "trace": {
            "box_2d": plan.get("box_2d"),
            "crop_dimensions": list(item_ref_image.size),
            "generation_dimensions": list(generated_raw.size),
            "crop_applied": bool(plan.get("box_2d")),
            "collar_style": plan.get("collar_style"),
            "closure_state": plan.get("closure_state"),
            "trouser_fit": plan.get("trouser_fit"),
            "wash_and_finish": plan.get("wash_and_finish"),
            "distinctive_details": plan.get("distinctive_details"),
            "asymmetric_features": plan.get("asymmetric_features"),
            "gender_category": plan.get("gender_category"),
            "neckline": plan.get("neckline"),
            "sleeve_construction": plan.get("sleeve_construction"),
            "silhouette": plan.get("silhouette"),
            "embroidery_details": plan.get("embroidery_details"),
            "pattern_and_embroidery": plan.get("pattern_and_embroidery"),
            "is_part_of_ensemble": bool(plan.get("is_part_of_ensemble", False)),
            "ensemble_role": plan.get("ensemble_role"),
            "prompt_source": plan.get("prompt_source"),
            "vision_reasoning": plan.get("vision_reasoning"),
            "vision_plan": {k: v for k, v in plan.items() if k not in ("prompt", "negative_constraints")},
            "model_version": engine_name,
            "worker_version": gpu_meta.get("worker_version"),
            "pipeline_class": gpu_meta.get("pipeline_class"),
            "conditioning_supported": gpu_meta.get("conditioning_supported"),
            "conditioning_applied": gpu_meta.get("conditioning_applied"),
            "conditioning_mode": gpu_meta.get("conditioning_mode"),
            "vision_input_sha256": _sha256_pil_rgb(image_rgb),
            "reference_crop_sha256": _sha256_pil_rgb(item_ref_image),
            "wearer_removal_retry": False,
            "output_image_sha256": _sha256_bytes((OUTPUT_DIR / out_filename).read_bytes()) if (OUTPUT_DIR / out_filename).exists() else None,
            "negative_constraints": negative_prompt_val,
            "prompt": studio_prompt,
        },
    }
    return item_payload, gpu_ms, postprocess_ms


def render_cloth_source_preview(image: Image.Image, plan: dict[str, Any]) -> Image.Image:
    """Place the original visible fabric on the catalog canvas without altering its pixels."""
    garment = reference_box_pixels(image, plan.get("box_2d"), min_size=16)
    detail_boxes = plan.get("visible_detail_boxes")
    bounds = garment
    if garment and isinstance(detail_boxes, list):
        left, top, right, bottom = garment
        for box in detail_boxes:
            detail = reference_box_pixels(image, box, min_size=16)
            if detail and left <= detail[0] < detail[2] <= right and top <= detail[1] < detail[3] <= bottom:
                bounds = detail
                break
    crop = image.crop(bounds) if bounds else image
    width, height = CLOTH_CANVAS_SIZE
    if crop.width > width or crop.height > height:
        left = max(0, (crop.width - width) // 2)
        top = max(0, (crop.height - height) // 2)
        crop = crop.crop((left, top, min(left + width, crop.width), min(top + height, crop.height)))
    canvas = Image.new("RGB", CLOTH_CANVAS_SIZE, "white")
    canvas.paste(crop, ((width - crop.width) // 2, (height - crop.height) // 2))
    return canvas


def prepare_cloth_reference(image: Image.Image, plan: dict[str, Any], total_items: int) -> Image.Image:
    """Use the localized product box for separates before applying broader crop heuristics."""
    category = plan.get("category", "dress")
    box = plan.get("box_2d")
    if plan.get("cropped_by_frame"):
        if bounds := reference_box_pixels(image, box, min_size=16):
            return image.crop(bounds)
    if category in _SEPARATE_CROP_CATEGORIES:
        if bounds := reference_box_pixels(image, box, min_size=8 if category == "tie" else 30):
            return _fit_square_white_canvas(image.crop(bounds), category, target_square=1536)
    return get_optimal_item_reference_crop(image, category, box_2d=box, total_items=total_items)


def prepare_cloth_canvas(image: Image.Image) -> Image.Image:
    if image.size != CLOTH_CANVAS_SIZE:
        raise RuntimeError(f"The image provider did not return the requested {CLOTH_RESOLUTION} cloth image.")
    return image.convert("RGB")


def execute_studio_generation(
    image_rgb: Image.Image,
    job_id: str,
    target_garment: str = "all",
    include_base64: bool = False,
    t_start: float | None = None,
    custom_prompt: str | None = None,
    item_count_override: int | None = None,
    route_label: str | None = None,
) -> dict[str, Any]:
    """Generate and export apparel as native 2048x2048 RGB PNG."""
    if t_start is None:
        t_start = time.perf_counter()

    orig_w, orig_h = image_rgb.size

    t_prompt_start = time.perf_counter()
    planned_garments = analyze_garment_and_build_prompts(
        image_rgb=image_rgb,
        target_garment=target_garment,
        custom_prompt=custom_prompt,
    )
    prompt_time_ms = round((time.perf_counter() - t_prompt_start) * 1000, 2)

    parent_outfit = None
    generation_plans = planned_garments
    # Headwear is a separate catalog product. Keep every detected component as
    # its own output instead of folding a turban into a combined outfit render.
    has_headwear = any(str(plan.get("category", "")).strip().lower() == "headwear" for plan in planned_garments)
    if len(planned_garments) > 1 and (target_garment or "all").strip().lower() == "all" and not has_headwear:
        parent_outfit = create_parent_outfit_from_items(job_id=job_id, garment_items=planned_garments)
        if parent_outfit:
            categories = {plan["category"] for plan in planned_garments}
            if "tie" in categories or parent_outfit.outfit_category == "three_piece_suit" or (
                parent_outfit.outfit_category == "co_ord_set"
                and categories & _UPPER_SEPARATES
                and categories & (_TROUSER_SEPARATES | {"skirt"})
            ):
                parent_outfit = None
            else:
                generation_plans = [_build_outfit_generation_plan(parent_outfit, planned_garments, custom_prompt)]
        route_label = ProcessingRoute.ROUTE_D_MULTI_PIECE_OUTFIT.value

    total_planned = len(generation_plans)
    active_route = route_label or (
        ProcessingRoute.ROUTE_D_MULTI_PIECE_OUTFIT.value if total_planned > 1 else ProcessingRoute.ROUTE_C_HUMAN_WORN.value
    )
    worker_capacity = FLUX1_PARALLEL_JOBS

    if total_planned > 1 and worker_capacity > 1:
        max_parallel = min(total_planned, worker_capacity, 4)
        with ThreadPoolExecutor(max_workers=max_parallel) as pool:
            futures = [
                pool.submit(
                    copy_context().run,
                    _process_single_planned_garment,
                    idx,
                    plan,
                    total_planned,
                    image_rgb,
                    job_id,
                    include_base64,
                    item_count_override,
                    active_route,
                )
                for idx, plan in enumerate(generation_plans)
            ]
            item_results = [f.result() for f in futures]
    else:
        item_results = [
            _process_single_planned_garment(
                idx,
                plan,
                total_planned,
                image_rgb,
                job_id,
                include_base64,
                item_count_override,
                active_route,
            )
            for idx, plan in enumerate(generation_plans)
        ]

    processed_items = [r[0] for r in item_results]
    gpu_time_ms = round(sum(r[1] for r in item_results), 2)
    postprocess_time_ms = round(sum(r[2] for r in item_results), 2)
    total_time_ms = round((time.perf_counter() - t_start) * 1000, 2)

    if parent_outfit:
        outfit_image = processed_items[0]
        parent_outfit.complete_outfit_preview = outfit_image["output_png_url"]
        outfit_image["parent_outfit_id"] = parent_outfit.parent_outfit_id
        for component in parent_outfit.components:
            component.independent_selection_allowed = False
    elif len(processed_items) > 1:
        for item in processed_items:
            item["is_part_of_ensemble"] = False
            item["parent_outfit_id"] = None

    verified_cnt = sum(1 for it in processed_items if bool((it.get("validation_metrics") or {}).get("verified")))
    failed_cnt = sum(1 for it in processed_items if str((it.get("validation_metrics") or {}).get("quality_tier", "")).lower() == "rejected")
    review_cnt = max(0, len(processed_items) - verified_cnt - failed_cnt)
    component_summary = {
        "detected_garments": len(planned_garments),
        "reconstructed_garments": len(processed_items),
        "verified_garments": verified_cnt,
        "failed_garments": failed_cnt,
        "needs_review_garments": review_cnt,
        "outfit_groups": 1 if parent_outfit else 0,
        "missing_or_uncertain_components": [
            it.get("recognized_label") or it.get("category")
            for it in processed_items
            if not bool((it.get("validation_metrics") or {}).get("verified"))
        ],
    }

    return {
        "success": True,
        "status": "success",
        "message": "Studio image generated successfully",
        "job_id": job_id,
        "mode": "studio_generation",
        "processing_route": active_route,
        "outfit_group": parent_outfit.model_dump() if parent_outfit else None,
        "component_summary": component_summary,
        "scene_type": "studio",
        "execution_time_ms": total_time_ms,
        "total_garments": len(processed_items),
        "total_detected": len(planned_garments),
        "total_extracted": len(processed_items),
        "garments_found": len(processed_items),
        "garments": processed_items,
        "diagnostics": {
            "original_width": orig_w,
            "original_height": orig_h,
            "vision_input_sha256": _sha256_pil_rgb(image_rgb),
            "prompt_time_ms": prompt_time_ms,
            "gpu_generation_time_ms": gpu_time_ms,
            "postprocess_time_ms": postprocess_time_ms,
            "outfit_grouped": parent_outfit is not None,
            "component_summary": component_summary,
        },
    }


class JewelrySeedreamError(RuntimeError):
    """A Seedream submission or its output could not be used."""

    def __init__(self, message: str, *, job_id: str | None = None, credits: int | None = None):
        super().__init__(message)
        self.job_id = job_id
        self.credits = credits


def _prepare_jewelry_cutout(
    source: Image.Image, bounds: tuple[int, int, int, int] | None, plan: dict[str, Any],
) -> tuple[Image.Image, bool, bool]:
    supplied_cutout = has_jewelry_cutout(source)
    isolate_product = bool(plan.get("isolate_product"))
    if isolate_product and bounds is None:
        raise JewelryCutoutError("Could not locate this jewelry product. Upload a separate close-up.")
    reference = source.crop(bounds) if supplied_cutout and isolate_product else source
    refined = None if supplied_cutout else find_high_contrast_jewelry(source, bounds, plan)
    cutout = (
        render_jewelry_cutout(refined) if refined is not None
        else render_jewelry_cutout(reference, None if supplied_cutout else bounds)
    )
    reviewed = not supplied_cutout or isolate_product
    partially_visible = False
    if reviewed:
        comparison_source = source
        if refined is not None and plan["category"] == "earrings":
            comparison_source = jewelry_reference_crop(source, refined)
        try:
            partially_visible = review_jewelry_fidelity(comparison_source, cutout, plan)
        except JewelryCutoutError:
            if refined is None or bounds is None:
                raise
            cutout = render_jewelry_cutout(source, bounds)
            partially_visible = review_jewelry_fidelity(source, cutout, plan)
    return cutout, reviewed, partially_visible


def _review_visible_jewelry_foreground(
    source: Image.Image, foreground: Image.Image, plan: dict[str, Any],
) -> None:
    alpha = foreground.getchannel("A")
    aligned = Image.new("RGB", source.size, "white")
    aligned.paste(source, mask=alpha)
    removed = Image.new("RGB", source.size, "white")
    removed.paste(source, mask=ImageOps.invert(alpha))
    review_jewelry_fidelity(source, aligned, plan, removed_pixels=removed)


def _review_recovered_jewelry_foreground(
    source: Image.Image, bounds: tuple[int, int, int, int] | None, plan: dict[str, Any],
) -> Image.Image | None:
    isolate_product = bool(plan.get("isolate_product"))
    if has_jewelry_cutout(source) or (bounds is None and isolate_product):
        return None
    for recover in (recover_chromatic_jewelry_cutout, recover_textured_jewelry_cutout):
        recovered = recover(source, bounds, isolate_product=isolate_product)
        if recovered is None:
            continue
        alpha = recovered.getchannel("A")
        if isolate_product and bounds is not None:
            in_target = np.count_nonzero(alpha.crop(bounds))
            if in_target * 2 < np.count_nonzero(alpha):
                continue
        try:
            _review_visible_jewelry_foreground(source, recovered, plan)
        except JewelryCutoutError:
            continue
        return recovered
    return None


def _generate_visible_jewelry(source: Image.Image, plan: dict[str, Any], *, prompt: str | None = None) -> tuple[Image.Image, dict]:
    prompt = prompt or build_visible_jewelry_prompt(plan)
    try:
        return generate_image_via_flux1(reference_image=source, prompt=prompt, require_native_size=True)
    except RuntimeError as exc:
        raise JewelrySeedreamError(f"Seedream generation failed. {exc}") from exc


def _reject_jewelry_wearer(image: Image.Image) -> None:
    """Reject a leaked wearer even if the jewelry inventory review passed."""
    from app.core.image_processing.smart_router import detect_human_presence_detailed

    _, _, evidence = detect_human_presence_detailed(image)
    if evidence.get("face_detected") and not evidence.get("graphic_face_detected"):
        raise JewelryCutoutError("A visible face remains in the jewelry image. Supply a closer product photo.")


def execute_jewelry_studio_pipeline(
    image_rgb: Image.Image,
    job_id: str,
    jewelry_type: str = "auto",
    custom_prompt: str | None = None,
    include_base64: bool = False,
    t_start: float | None = None,
    item_count_override: int | None = None,
    jewelry_plan: dict[str, Any] | None = None,
    angle_images: list[Image.Image] | None = None,
    use_seedream: bool = False,
    generate_visible_only: bool = False,
) -> dict[str, Any]:
    """Isolate a visible product and optionally generate a Seedream edit from the cutout."""
    if t_start is None:
        t_start = time.perf_counter()

    t_prompt_start = time.perf_counter()
    jewelry_plan = jewelry_plan or analyze_jewelry_and_build_prompts(
        image=image_rgb,
        jewelry_type=jewelry_type,
        custom_prompt=custom_prompt,
        preserve_source_angle=True,
    )
    prompt_time_ms = round((time.perf_counter() - t_prompt_start) * 1000, 2)

    cat = jewelry_plan["category"]
    bind_prompt(job_id=job_id, item_id="jewelry_001", category=cat)
    label = jewelry_plan.get("recognized_label") or "Fine Jewelry"
    seedream_requested = use_seedream
    generate_visible_only = use_seedream and (generate_visible_only or jewelry_plan.get("partially_visible") is True)
    use_seedream = use_seedream and not generate_visible_only
    expected_count = jewelry_plan.get("item_count")
    if item_count_override and cat != "jewelry_set":
        expected_count = item_count_override

    t_composite_start = time.perf_counter()
    hero_index = jewelry_plan.get("hero_reference_index", 0)
    source = angle_images[hero_index] if angle_images else image_rgb
    box = jewelry_plan["angle_boxes"][hero_index] if angle_images else jewelry_plan.get("box_2d")
    bounds = reference_box_pixels(source, box, min_size=1)
    companions = jewelry_plan.get("companion_products", [])
    stand_type, stand_description = jewelry_stand_for_product(jewelry_plan) if use_seedream else (None, None)
    isolated = None
    partially_visible = False
    if use_seedream and bounds and jewelry_plan.get("has_nested_necklace_product"):
        isolated = find_nested_jewelry_cutout(source, bounds, cat)
    if generate_visible_only:
        reference_mode = "original_photo"
    elif isolated is not None:
        generated, reviewed = render_jewelry_cutout(isolated), False
        reference_mode = "cutout"
    elif use_seedream and companions and bounds:
        # The verified inventory identifies the target. Keeping the full reference avoids
        # clipping adjacent products during masking and a second Vision call before submission.
        generated, reviewed = source, False
        reference_mode = "original_photo"
    else:
        try:
            generated, reviewed, partially_visible = _prepare_jewelry_cutout(source, bounds, jewelry_plan)
            reference_mode = "cutout"
        except JewelryCutoutError as initial_error:
            if seedream_requested:
                logger.info("Using original jewelry reference after local isolation failed | job=%s category=%s", job_id, cat)
                generate_visible_only = stand_type != "necklace_bust" and not (
                    stand_type in {"ring_display_block", "earring_t_bar"} and bounds
                )
                generated, reviewed = source, False
                reference_mode = "original_photo"
            else:
                logger.info("Reviewing alternative jewelry cutouts | job=%s category=%s reason=%s", job_id, cat, initial_error)
                recovered = _review_recovered_jewelry_foreground(source, bounds, jewelry_plan)
                if recovered is None:
                    raise
                logger.info("Recovered jewelry cutout passed review | job=%s category=%s", job_id, cat)
                generated = render_jewelry_cutout(recovered)
                reviewed = True
                reference_mode = "cutout"
    if seedream_requested and partially_visible is True:
        generate_visible_only = True
    if generate_visible_only:
        stand_type = None
        reference_mode = "original_photo"
    composite_time_ms = round((time.perf_counter() - t_composite_start) * 1000, 2)

    engine = "Original Photo (Jewelry Cutout)"
    provider_job_id = None
    credits = 0
    provider_timings = {}
    provider_request_bytes = None
    provider = None
    if generate_visible_only:
        prompt = build_visible_jewelry_prompt(jewelry_plan)
        generated, provider = _generate_visible_jewelry(source, jewelry_plan, prompt=prompt)
    elif use_seedream:
        preserve_pose = stand_type in SOURCE_POSE_JEWELRY_STANDS
        is_necklace = stand_type == "necklace_bust"
        independent_ornament = cat in {"pendant", "chain"} and (
            jewelry_plan.get("independent_attachment") is True or isolated is not None
        )
        reference_images = generated
        if independent_ornament:
            stand_description = "a low, flat matte ivory jewelry tray photographed directly from above"
            stand_type = "jewelry_display_pedestal"
            is_necklace = False
        reference_images, prompt, negative_prompt = build_jewelry_inputs(
            reference_images=reference_images, jewelry_plan=jewelry_plan, source=source,
            label=label, expected_count=expected_count, preserve_pose=preserve_pose,
            independent_ornament=independent_ornament, stand_type=stand_type,
            is_necklace=is_necklace, stand_description=stand_description, companions=companions,
            reference_mode=reference_mode, bounds=bounds, box=box,
        )
        try:
            generated, provider = generate_image_via_flux1(
                reference_image=reference_images,
                prompt=prompt,
                negative_prompt=negative_prompt,
                require_native_size=True,
                compact_reference=reference_mode == "original_photo",
            )
        except RuntimeError as exc:
            logger.warning("Jewelry Seedream provider failure | job=%s category=%s reason=%s", job_id, cat, exc)
            raise JewelrySeedreamError(f"Seedream generation failed. {exc}") from exc
    if provider is not None:
        record_prompt(
            "jewellery", cat, job_id, "jewelry_001",
            prompt,
            provider=provider, plan_prompt=jewelry_plan.get("prompt"),
        )
        provider_job_id = provider.get("job_id")
        credits = provider.get("credits")
        provider_timings = provider.get("timings_ms", {})
        provider_request_bytes = provider.get("request_bytes")
        engine = provider.get("model") or FLUX1_MODEL_LABEL
    else:
        record_prompt("jewellery", cat, job_id, "jewelry_001", jewelry_plan.get("prompt"),
                      source="cutout_plan")
    _reject_jewelry_wearer(generated)
    out_filename = f"{job_id}_jewelry_{cat}.png"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / out_filename
    staging_path = output_path.with_suffix(".png.tmp")
    try:
        generated.save(staging_path, format="PNG", compress_level=1)
        staging_path.replace(output_path)
    finally:
        staging_path.unlink(missing_ok=True)

    angle_gallery = []
    if angle_images:
        for index, (source, description) in enumerate(zip(angle_images, jewelry_plan["angle_gallery"], strict=True)):
            angle_filename = f"jewelry_angle_{job_id}_{index + 1:02d}.png"
            source.save(OUTPUT_DIR / angle_filename, format="PNG", compress_level=1)
            angle_gallery.append({
                **description,
                "upload_index": index,
                "url": f"/api/outputs/{angle_filename}",
                "is_hero_reference": index == hero_index,
                "width": source.width,
                "height": source.height,
            })
    views_analyzed = len(angle_gallery) or 1

    b64_data = image_to_base64_data_uri(generated) if include_base64 else None
    total_time_ms = round((time.perf_counter() - t_start) * 1000, 2)
    total_time_sec = round(total_time_ms / 1000.0, 2)

    item_payload = {
        "garment_id": "jewelry_001",
        "category": cat,
        "recognized_label": label,
        "title": label,
        "image": out_filename,
        "url": f"/api/outputs/{out_filename}",
        "output_png_url": f"/api/outputs/{out_filename}",
        "resolution": "2048x2048",
        "presentation_mode": "studio_stand" if stand_type else "white_background",
        "stand_type": stand_type,
        "source_angle": jewelry_plan.get("source_angle") or None,
        "detected_item_count": jewelry_plan.get("item_count"),
        "engine": engine,
        "gpu_job_id": provider_job_id,
        "views_analyzed": views_analyzed,
        "angle_gallery": angle_gallery or None,
        "suggested_angles": jewelry_plan.get("suggested_angles"),
        "output_png_base64": b64_data,
        "validation_metrics": {
            "jewelry_fidelity_review": "skipped" if provider is not None else ("match" if reviewed else "source_pixels"),
        },
        "validation_errors": [],
    }

    return {
        "status": "success",
        "success": True,
        "message": "Jewelry presentation generated successfully",
        "job_id": job_id,
        "mode": "jewelry_studio",
        "scene_type": "jewelry",
        "total_garments": 1,
        "garments": [item_payload],
        "processing_time_sec": total_time_sec,
        "execution_time_ms": total_time_ms,
        "total_detected": 1,
        "total_extracted": 1,
        "garments_found": 1,
        "diagnostics": {
            "category": cat,
            "source_item_count": jewelry_plan.get("item_count"),
            "expected_count": expected_count,
            "views_analyzed": views_analyzed,
            "prompt_time_ms": prompt_time_ms,
            "composite_time_ms": composite_time_ms,
            "seedream_timings_ms": provider_timings,
            "seedream_request_bytes": provider_request_bytes,
            "generation_mode": "seedream" if provider is not None else "cutout",
            "reference_mode": reference_mode,
            "flux1_credits": credits,
        },
    }


def process_garment_pipeline(
    image_bytes: bytes | list[bytes],
    target_garment: str = "all",
    include_base64: bool = False,
    custom_prompt: str | None = None,
    item_count_override: int | None = None,
    force_jewelry: bool = False,
    job_id: str | None = None,
    jewelry_plan: dict[str, Any] | None = None,
    requires_extraction: bool = False,
    use_seedream: bool = False,
) -> dict[str, Any]:
    """Execute the Direct 2048x2048 Studio Generation Pipeline (strictly separated Cloth vs Jewelry)."""
    t_start = time.perf_counter()
    job_id = job_id or uuid.uuid4().hex[:10]
    bind_prompt(job_id=job_id, category=target_garment)

    if isinstance(image_bytes, list):
        images_rgb = [
            load_image_bytes(b, normalize_color=force_jewelry, preserve_transparency=force_jewelry)
            for b in image_bytes if b
        ]
    else:
        images_rgb = [
            load_image_bytes(image_bytes, normalize_color=force_jewelry, preserve_transparency=force_jewelry)
        ]

    if not images_rgb:
        raise ValueError("No valid image data provided to pipeline.")

    target_norm = (target_garment or "all").strip().lower()

    if force_jewelry:
        if target_norm in APPAREL_ONLY_CATEGORIES:
            raise ValueError(
                f"Clothing category '{target_garment}' is not supported on the Jewelry API. "
                "Please use POST /api/generate-cloth for clothing."
            )
        if len(images_rgb) != 1:
            raise ValueError("Jewelry generation requires one photo per output.")
        return execute_jewelry_studio_pipeline(
            image_rgb=images_rgb[0],
            job_id=job_id,
            jewelry_type=target_garment if is_jewelry_domain(target_garment) else "auto",
            custom_prompt=custom_prompt,
            include_base64=include_base64,
            t_start=t_start,
            item_count_override=item_count_override,
            jewelry_plan=jewelry_plan,
            use_seedream=use_seedream,
        )

    if is_jewelry_domain(target_garment):
        raise ValueError(
            f"Jewelry category '{target_garment}' is not supported on the Cloth API. "
            "Please use POST /api/generate-jewelry for jewelry."
        )

    if len(images_rgb) > 1:
        raise ValueError(
            "Cloth pipeline accepts 1 image per request."
        )

    primary_image = images_rgb[0]
    route_info = classify_image_processing_route(primary_image, target_garment=target_garment)
    route = route_info.route
    if requires_extraction and route == ProcessingRoute.ROUTE_A_ISOLATED_CATALOGUE:
        route = ProcessingRoute.ROUTE_B_COMPLEX_BACKGROUND

    # Route A: Already isolated catalogue garment on clean white background (e.g. flat lay, ghost mannequin).
    # Preserves original pixels 100%! Bypasses generative AI redesign to prevent knee/flare distortion on jeans.
    if route == ProcessingRoute.ROUTE_A_ISOLATED_CATALOGUE:
        logger.info("[SMART ROUTER] Selected Route A (Already Isolated Catalogue Garment). Preserving original pixels directly.")
        final_output = process_isolated_catalogue_route(primary_image, target_size=CLOTH_CANVAS_SIZE)
        out_filename = f"{job_id}_garment_001.png"
        final_output.save(OUTPUT_DIR / out_filename, format="PNG", compress_level=1)

        tax_node = resolve_fashion_taxonomy(target_garment, label=custom_prompt, description=custom_prompt)
        resolved_cat = target_garment if target_garment != "all" else tax_node.subcategory
        # Never force generic Route A garments or straight formal trousers into a flared/bell-bottom check
        label_low = str(custom_prompt or tax_node.display_name or "").lower()
        explicit_fit = (
            tax_node.style
            if (tax_node.style and str(tax_node.style).lower() != "flared")
            or any(k in label_low for k in ("bell", "flare", "bootcut"))
            else None
        )
        val_res = validate_product_output(
            primary_image,
            final_output,
            expected_count=1,
            plan={"category": resolved_cat, "trouser_fit": explicit_fit, "recognized_label": tax_node.display_name},
        )
        b64_data = image_to_base64_data_uri(final_output) if include_base64 else None

        item_payload = {
            "garment_id": "garment_001",
            "category": target_garment if target_garment != "all" else tax_node.subcategory,
            "recognized_label": tax_node.display_name,
            "title": tax_node.display_name,
            "stand_type": None,
            "presentation_mode": "catalogue_isolated_direct",
            "detected_item_count": 1,
            "validation_metrics": val_res,
            "image": out_filename,
            "url": f"/api/outputs/{out_filename}",
            "output_png_url": f"/api/outputs/{out_filename}",
            "confidence": val_res.get("garment_fidelity_score", 0.99),
            "coverage_percentage": 100.0,
            "priority": "first_priority",
            "is_fused": False,
            "repaired": True,
            "repair_method": "direct_catalogue_pixel_preservation (Route A)",
            "engine": "Direct Pixel Preservation (Zero Generative Hallucination)",
            "gpu_name": "Direct Pixel Engine",
            "resolution": CLOTH_RESOLUTION,
            "width": final_output.width,
            "height": final_output.height,
            "image_dimensions": list(final_output.size),
            "output_png_base64": b64_data,
            "garment_preservation_status": "preserved",
            "validation_errors": val_res.get("errors", []),
            "processing_route": ProcessingRoute.ROUTE_A_ISOLATED_CATALOGUE.value,
            "taxonomy": tax_node.model_dump(),
            "geometry_metrics": val_res.get("geometry_metrics"),
            "fabric_details": tax_node.fabric.model_dump(),
            "trace": {
                "crop_dimensions": list(final_output.size),
                "processing_route": "Route A (Direct Catalogue Pixel Preservation)",
                "preservation_guarantee": "Original pixels preserved 100% without generative diffusion",
                "vision_input_sha256": _sha256_pil_rgb(primary_image),
                "reference_crop_sha256": _sha256_pil_rgb(primary_image),
                "output_image_sha256": _sha256_bytes((OUTPUT_DIR / out_filename).read_bytes()),
            },
        }

        route_a_verified = 1 if val_res.get("verified") else 0
        route_a_failed = 1 if str(val_res.get("quality_tier", "")).lower() == "rejected" else 0
        route_a_summary = {
            "detected_garments": 1,
            "reconstructed_garments": 1,
            "verified_garments": route_a_verified,
            "failed_garments": route_a_failed,
            "needs_review_garments": 1 - route_a_verified - route_a_failed,
            "outfit_groups": 0,
            "missing_or_uncertain_components": [] if route_a_verified else [tax_node.display_name],
        }

        return {
            "success": True,
            "status": "success",
            "message": "Isolated catalogue garment normalized with 100% pixel fidelity",
            "job_id": job_id,
            "mode": "route_a_isolated_catalogue",
            "processing_route": ProcessingRoute.ROUTE_A_ISOLATED_CATALOGUE.value,
            "outfit_group": None,
            "component_summary": route_a_summary,
            "scene_type": "studio",
            "execution_time_ms": round((time.perf_counter() - t_start) * 1000, 2),
            "total_garments": 1,
            "total_detected": 1,
            "total_extracted": 1,
            "garments_found": 1,
            "garments": [item_payload],
            "diagnostics": {
                "route": "Route A (Already Isolated Catalogue Garment)",
                "original_width": primary_image.width,
                "original_height": primary_image.height,
                "generative_ai_bypassed": True,
                "pixel_preservation_fidelity": "100%",
            },
        }

    return execute_studio_generation(
        image_rgb=primary_image,
        job_id=job_id,
        target_garment=target_garment,
        include_base64=include_base64,
        t_start=t_start,
        custom_prompt=custom_prompt,
        item_count_override=item_count_override,
        route_label=route.value,
    )
