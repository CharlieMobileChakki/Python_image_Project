"""Master Pipeline Orchestrator: Direct 2048x2048 Studio Generation (Apparel & Jewelry)."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import logging
import os
import time
from typing import Any
import uuid

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from app.core.ai_generation import (
    analyze_garment_and_build_prompts,
    analyze_jewelry_and_build_prompts,
    is_jewelry_domain,
)
from app.core.ai_generation.flux1_client import FLUX1_MODEL_LABEL, FLUX1_PARALLEL_JOBS, generate_image_via_flux1, generate_jewelry_via_flux1
from app.core.ai_generation.prompt_generator import (
    APPAREL_ONLY_CATEGORIES,
    build_styled_jewelry_prompt,
    locate_source_earrings,
    review_jewelry_source_design,
)
from app.core.image_processing import (
    calibrate_product_colors,
    image_to_base64_data_uri,
    load_image_bytes,
    validate_product_output,
)
from app.core.pipeline.pipeline_config import CLOTH_CANVAS_SIZE, CLOTH_RESOLUTION, OUTPUT_DIR
from app.core.pipeline.earring_compositor import (
    compose_source_earrings,
    earring_source_bounds,
    extract_source_earrings,
    find_high_contrast_earring_pair,
)
from app.core.pipeline.jewelry_styling import (
    choose_jewelry_stand,
    describe_jewelry_stand,
    earring_stand_guide,
    remove_earring_mount_marks,
)
from app.core.image_processing.image_utils import reference_box_pixels
from app.core.image_processing.smart_router import (
    ProcessingRoute,
    classify_image_processing_route,
    detect_human_presence,
    process_isolated_catalogue_route,
)
from app.schemas.fashion_taxonomy import resolve_fashion_taxonomy
from app.schemas.outfit_grouping import ParentOutfit, create_parent_outfit_from_items


logger = logging.getLogger(__name__)

_UPPER_SEPARATES = {
    "upper_clothes", "shirt", "tshirt", "t-shirt", "top", "blouse", "waistcoat", "vest", "blazer", "jacket", "coat", "hoodie",
}
_TROUSER_SEPARATES = {"pants", "trousers", "jeans", "chinos", "shorts"}
_SEPARATE_CROP_CATEGORIES = _UPPER_SEPARATES | _TROUSER_SEPARATES | {"skirt", "tie"}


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


def _build_outfit_generation_plan(
    outfit: ParentOutfit,
    garments: list[dict[str, Any]],
    custom_prompt: str | None,
) -> dict[str, Any]:
    """Create one Qwen composition from the details of the visible outfit pieces."""
    sections = [
        "Reconstruct the clothing as a single invisible ghost mannequin product photo. Remove the reference "
        "wearer completely, including head, hair, face, neck, skin, arms, hands, legs and feet. "
        "Show empty garment openings with the garment interior visible where appropriate. "
        "Rebuild the sleeves in a relaxed position and let any trouser legs hang naturally. "
        "Use one centered, upright, front-facing composition, with space around the outfit from the shoulders "
        "to the lowest hem, on a seamless white studio background.",
        "Use the references for garment construction, fabric, colors, embroidery, trim and how the pieces layer. "
        "Arrange the clothing in a neutral catalog pose in one assembled catalog view. Keep every distinct "
        "garment layer visible. Preserve each piece's own decorative borders at their original positions. "
        "Where the reference shows embroidered trouser or skirt hems, reproduce those borders on the lower "
        "garment itself and keep them visible below the top garment.",
    ]
    drape = next(
        (garment for piece, garment in zip(outfit.components, garments) if piece.role.value == "dupatta"),
        None,
    )
    described_drape = next(
        (garment["dupatta_description"] for garment in garments if garment.get("dupatta_description")),
        None,
    )
    if drape or described_drape:
        sections.insert(1,
            "Required visible outfit piece: retain the uploaded dupatta as one separate continuous fabric drape "
            "on the same mannequin. Hang its full panel down the visible side of the outfit, distinct from "
            "the sleeve and trouser legs. Reserve room next to the outfit for its full reference length, original border, "
            "visible end and any tassels beside the outfit. Keep enough of the kurta front, sleeve details and "
            "embroidered hem exposed, with the bottom garment visible below. Reproduce the dupatta's original "
            "color, transparency and border from the reference."
        )
        if not drape and described_drape:
            sections.append(f"Visible dupatta in the source: {described_drape}.")
    for piece, garment in zip(outfit.components, garments):
        description = garment.get("garment_description") or piece.title
        sections.append(f"{piece.role.value.replace('_', ' ')}: {piece.title}. {description}")
        for field in (
            "colour_palette", "pattern_and_embroidery", "distinctive_details",
            "trouser_fit", "hem_style", "cuff_design",
        ):
            if details := garment.get(field):
                sections.append(f"{field.replace('_', ' ')}: {details}")
    if custom_prompt and custom_prompt.strip():
        sections.append(f"Apply compatible presentation instructions: {custom_prompt.strip()}")
    if drape or described_drape:
        sections.append("Before finishing the image, ensure the entire separate dupatta panel, border and end are visible.")
    sections.append("Final image: one fully visible garment-only outfit, with empty openings and no visible wearer or mannequin parts.")
    return {
        "category": outfit.outfit_category,
        "recognized_label": outfit.display_name,
        "prompt": "\n".join(sections),
        "garment_description": " ".join(
            f"{piece.title}: {item.get('garment_description') or piece.title}."
            for piece, item in zip(outfit.components, garments)
        ),
        "dupatta_description": (drape or {}).get("garment_description") or described_drape,
        "studio_styling": custom_prompt,
        "prompt_source": garments[0].get("prompt_source"),
        "gender_category": outfit.gender_category,
        "is_part_of_ensemble": True,
        "outfit_component_count": outfit.component_count,
        "outfit_component_boxes": [garment.get("box_2d") for garment in garments],
        "dupatta_box_2d": drape.get("box_2d") if drape else None,
        "wearer_exclusion_boxes": garments[0].get("wearer_exclusion_boxes"),
        "has_embroidery": any(garment.get("has_embroidery") for garment in garments),
        "negative_constraints": (
            "person, visible mannequin, face, head, hair, exposed skin, hands, feet, shoes, raised arm, "
            "bent elbows, walking pose, original background, portrait, collage, separate product views, extra garments"
        ),
    }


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
    is_jewelry = is_jewelry_domain(cat_key)
    expected_cnt = item_count_override or plan.get("item_count", 1)
    is_complete_outfit = bool(plan.get("outfit_component_count"))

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

    if is_jewelry:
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
        studio_prompt += (
            "\n<image1> is the whole outfit. <image2> is a close reference of the same separate dupatta. "
            "Include its full drape visibly beside the other confirmed garments in this single image."
        )
    generation_size = (1024, 1024) if is_jewelry else CLOTH_CANVAS_SIZE
    generation_options = dict(
        reference_image=reference_image,
        negative_prompt=negative_prompt_val if is_jewelry else None,
        width=generation_size[0],
        height=generation_size[1],
        require_native_size=not is_jewelry,
    )
    generated_raw, gpu_meta = generate_image_via_flux1(prompt=studio_prompt, **generation_options)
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
        if is_complete_outfit:
            # A worn source scene and a layered studio render have different framing and occlusion.
            # The single-garment masks cannot reliably measure color or hem embroidery per component.
            val_res = {
                "verified": False,
                "quality_tier": "needs_review",
                "validation_scope": "assembled_outfit",
                "source_component_count": plan["outfit_component_count"],
                "errors": ["Compare the assembled image with the source for every piece, fabric color and embroidered border."],
            }
        else:
            val_res = validate_product_output(item_ref_image, final_output, expected_count=1, plan=plan)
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
        "presentation_mode": "mode_c_display_stand" if is_jewelry else "ghost_mannequin",
        "detected_item_count": plan["outfit_component_count"] if is_complete_outfit else val_res.get("detected_count", expected_cnt),
        "validation_metrics": val_res,
        "image": out_filename,
        "url": f"/api/outputs/{out_filename}",
        "output_png_url": f"/api/outputs/{out_filename}",
        "confidence": val_conf,
        "coverage_percentage": round(100.0 / max(1, total_planned), 1),
        "priority": "first_priority",
        "is_fused": False,
        "repaired": True,
        "repair_method": f"chatgpt_vision + {gpu_meta.get('model', 'qwen_gpu')}",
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
            "needs_review" if is_complete_outfit else ("preserved" if val_res.get("verified", True) else "modified")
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


def prepare_cloth_reference(image: Image.Image, plan: dict[str, Any], total_items: int) -> Image.Image:
    """Use the localized product box for separates before applying broader crop heuristics."""
    category = plan.get("category", "dress")
    box = plan.get("box_2d")
    if category in _SEPARATE_CROP_CATEGORIES:
        if bounds := reference_box_pixels(image, box, min_size=8 if category == "tie" else 30):
            return _fit_square_white_canvas(image.crop(bounds), category, target_square=1536)
    return get_optimal_item_reference_crop(image, category, box_2d=box, total_items=total_items)


def build_seedream_cloth_prompt(plan: dict[str, Any]) -> str:
    """Describe the catalog product directly from the garment analysis."""
    subject = plan.get("garment_description") or plan.get("recognized_label") or plan.get("category") or "garment"
    category = plan.get("category")
    accessory_instruction = (
        "Keep the selected tie and remove all other accessories, clothing and jewelry."
        if category == "tie"
        else "Remove body-worn jewelry and accessories belonging to other garments. Keep the selected garment's "
        "sewn embroidery, beadwork, trims and fasteners, and any clearly visible pocket chain, pin or brooch "
        "mounted to it. Preserve the original placement, scale, attachment points and visible drape."
    )
    lines = [
        "Create one front-facing apparel catalog photograph using the reference clothing as the product.",
        f"Product: {subject}.",
        "Show the complete garment by itself in a ghost mannequin presentation, with empty garment openings "
        "and generous margins on a seamless pure white studio background. Match original colors, silhouette, "
        "construction, fabric texture, embroidery, borders, buttons, closures and visible graphics. "
        "Use soft studio lighting and keep the entire hem in frame.",
        accessory_instruction,
    ]
    isolation = None
    if category in _TROUSER_SEPARATES:
        isolation = (
            "Isolate exactly one pair of the reference trousers or shorts, from the waistband to both hems. "
            "The waistband is the highest edge of the product. Remove every shirt, jacket, vest, sleeve and tie "
            "around or behind it. Leave clear white space around the waistband and both sides of the legs."
        )
    elif category in _UPPER_SEPARATES:
        isolation = (
            "Isolate exactly one upper garment named in the product description, from its collar or neckline to its own hem. "
            "Remove separate trousers, skirts, neckties, and other upper layers. Each visible sleeve and cuff must "
            "belong to the selected garment. If it is sleeveless, show empty armholes."
        )
    elif category == "tie":
        isolation = "Isolate exactly one standalone necktie or bow tie. Omit the shirt, collar, vest and jacket behind it."
    elif category == "skirt":
        isolation = "Isolate exactly one skirt from its waistband to its hem. Omit the top and any other garments."
    if isolation:
        lines.insert(1, isolation)
    for trim in (plan.get("mounted_trim") or [])[:3]:
        lines.append(f"Required visible garment-mounted detail: {trim['description'][:400]}. Retain it on this garment.")
    for field in ("neckline", "collar_style", "sleeve_length", "closure_state", "trouser_fit", "wash_and_finish",
                  "pattern_and_embroidery", "distinctive_details", "asymmetric_features", "dupatta_description"):
        if detail := plan.get(field):
            lines.append(f"{field.replace('_', ' ')}: {str(detail)[:400]}.")
    if plan.get("outfit_component_count"):
        lines.append("Keep each original piece visible in one assembled outfit, with all borders in their original places.")
    if styling := plan.get("studio_styling"):
        lines.append(f"Additional presentation instructions for the selected product only: {styling}")
    if isolation:
        lines.append("Show one centered product only, with no extra views, duplicates or fabric from neighboring garments.")
    return "\n".join(lines)


def build_seedream_cloth_inputs(
    source: Image.Image, plan: dict[str, Any], garment_reference: Image.Image,
) -> tuple[Image.Image | list[Image.Image], str]:
    """Send the whole garment and close-ups of localized trim on that garment."""
    prompt = build_seedream_cloth_prompt(plan)
    garment_bounds = reference_box_pixels(source, plan.get("box_2d"))
    references = [garment_reference]
    if garment_bounds:
        gx1, gy1, gx2, gy2 = garment_bounds
        for trim in (plan.get("mounted_trim") or [])[:3]:
            bounds = reference_box_pixels(source, trim.get("box_2d"), min_size=6)
            if not bounds:
                continue
            x1, y1, x2, y2 = bounds
            if not (gx1 <= x1 < x2 <= gx2 and gy1 <= y1 < y2 <= gy2):
                continue
            pad = max(4, round(max(x2 - x1, y2 - y1) * 0.25))
            references.append(source.crop((
                max(gx1, x1 - pad), max(gy1, y1 - pad), min(gx2, x2 + pad), min(gy2, y2 + pad),
            )))
    if len(references) == 1:
        return garment_reference, prompt
    prompt += (
        "\n<image1> shows the whole garment. The following images are close-ups of original trim on that same garment. "
        "Use them to keep the mounting points and fine details in their original locations."
    )
    return references, prompt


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
    if len(planned_garments) > 1 and (target_garment or "all").strip().lower() == "all":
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


def _crop_jewelry_reference(image: Image.Image, box: Any, *, min_size: int = 16) -> Image.Image:
    bounds = reference_box_pixels(image, box, min_size=min_size)
    if not bounds:
        return image
    left, top, right, bottom = bounds
    pad_x = round((right - left) * 0.12)
    pad_y = round((bottom - top) * 0.12)
    return image.crop((
        max(0, left - pad_x), max(0, top - pad_y),
        min(image.width, right + pad_x), min(image.height, bottom + pad_y),
    ))


def _render_verified_source_earrings(
    image: Image.Image, plan: dict[str, Any], expected_count: int | None,
) -> tuple[Image.Image, int, dict[str, Any]]:
    display = None
    attempts = ("high_contrast", "inventory") if plan.get("isolate_product") else ("inventory", "high_contrast")
    for attempt in (*attempts, "localization"):
        if attempt == "inventory":
            bounds = earring_source_bounds(image, plan.get("earring_boxes"), expected_count)
        elif attempt == "high_contrast":
            bounds = find_high_contrast_earring_pair(image) if expected_count == 2 else None
        else:
            bounds = earring_source_bounds(image, locate_source_earrings(image, plan), expected_count)
        if bounds is None:
            continue
        try:
            pieces = extract_source_earrings(image, bounds)
            detail = image.crop((
                min(box[0] for box in bounds), min(box[1] for box in bounds),
                max(box[2] for box in bounds), max(box[3] for box in bounds),
            ))
            if display is None:
                count = len(pieces)
                style = choose_jewelry_stand(detail, plan, OUTPUT_DIR / "jewelry-stand-history.sqlite3", count)
                guide, positions = earring_stand_guide(count)
                scene, _ = generate_jewelry_via_flux1(
                    reference_image=guide,
                    prompt=(
                        "Photograph an empty premium earring display with absolutely no jewelry. "
                        + describe_jewelry_stand(style) + " "
                        f"The white guide contains {count} fluorescent magenta dots only to show the exact "
                        "mounting-point positions in the final square frame. Draw the designed stand around those "
                        "points. At every point draw one solid vivid hot magenta circular removable registration dot "
                        "on the front face of the support, small and about 2% of the image width. Keep every dot at "
                        "its original position. No other magenta, symbols, holes, metal hooks, jewelry or jewellery. "
                        "Leave enough clear height below each dot to hang earrings. Show the whole stand from the front."
                    ),
                )
                if scene.size != (2048, 2048):
                    raise RuntimeError("The earring stand provider did not return a 2048x2048 image.")
                clean_scene, mounts = remove_earring_mount_marks(scene, positions)
                display = clean_scene, mounts, style
            clean_scene, mounts, style = display
            if len(mounts) != len(pieces):
                raise ValueError("Could not verify the number of visible earrings. Upload a clear close-up.")
            rendered = compose_source_earrings(pieces, clean_scene, mounts)
            review_jewelry_source_design(detail, rendered, {**plan, "item_count": len(bounds)}, source_context=image)
            return rendered, len(bounds), style
        except ValueError:
            if attempt == "localization":
                raise
    raise ValueError("Could not isolate each earring separately. Upload a clear close-up showing the whole pair.")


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
) -> dict[str, Any]:
    """Create one high-resolution studio image of a jewelry product."""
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
    label = jewelry_plan.get("recognized_label") or "Fine Jewelry"
    stand = jewelry_plan.get("stand_type") or "matte_ivory_display"
    prompt = jewelry_plan["prompt"]
    expected_count = jewelry_plan.get("item_count")
    if item_count_override and cat != "jewelry_set":
        expected_count = item_count_override

    t_gpu_start = time.perf_counter()
    canvas_size = (2048, 2048)
    references: Image.Image | list[Image.Image] = image_rgb
    hero_index = jewelry_plan.get("hero_reference_index", 0)
    preserve_source_angle = bool(jewelry_plan.get("preserve_source_angle"))
    isolate_product = jewelry_plan.get("isolate_product")
    negative_prompt = None
    if angle_images:
        conditioned = [
            _crop_jewelry_reference(image, box)
            for image, box in zip(angle_images, jewelry_plan["angle_boxes"], strict=True)
        ]
        references = [conditioned[hero_index], *conditioned[:hero_index], *conditioned[hero_index + 1:]]
    if preserve_source_angle or isolate_product:
        references = _crop_jewelry_reference(image_rgb, jewelry_plan.get("box_2d"), min_size=1 if isolate_product else 16)
    styled_product = bool(jewelry_plan.get("review_source_design") or angle_images)
    style = None
    if preserve_source_angle:
        negative_prompt = (
            "hand, palm, fingers, thumb, fingernails, skin, person, duplicate jewelry, collage, "
            "opposite side view, mirrored product, invented stone rows, redesigned band, new cutouts, "
            "floating jewelry, oversized stand, stand covering details"
        )
        if not styled_product and stand in {"low_ivory_ring_box", "ring_support"}:
            negative_prompt += ", tall pedestal, stand clip, stand blocking ring opening"
        elif stand == "upright_neck_bust":
            negative_prompt += ", tilted plaque, flat tabletop, shortened necklace, oversized pendant"
    elif stand == "upright_neck_bust":
        negative_prompt = (
            "diagonal flat lay, overhead view, tilted display plaque, off-center necklace, exposed clasp at front, "
            "floating jewelry, jewelry lying beside the display, added pieces"
        )
    if stand == "earring_holder" and not styled_product:
        stand_exclusions = (
            "flat-lay earrings, earrings resting on a tabletop, display card, backing plaque, loose foam block, "
            "invisible or cropped post, cropped base, leaning bar, earrings touching the base"
        )
        negative_prompt = f"{negative_prompt}, {stand_exclusions}" if negative_prompt else stand_exclusions
    use_source_earrings = stand == "earring_holder" and jewelry_plan.get("review_source_design")
    if use_source_earrings:
        generated, visible_count, style = _render_verified_source_earrings(image_rgb, jewelry_plan, expected_count)
        gpu_meta = {"model": "Original Photo Earring Cutout"}
        jewelry_plan = {**jewelry_plan, "item_count": visible_count}
    else:
        if styled_product:
            hero_reference = references if isinstance(references, Image.Image) else references[0]
            style = choose_jewelry_stand(hero_reference, jewelry_plan, OUTPUT_DIR / "jewelry-stand-history.sqlite3")
            prompt = build_styled_jewelry_prompt(jewelry_plan, describe_jewelry_stand(style))
        generated, gpu_meta = generate_jewelry_via_flux1(
            reference_image=references,
            prompt=prompt,
            negative_prompt=negative_prompt,
        )
    gpu_time_ms = round((time.perf_counter() - t_gpu_start) * 1000, 2)
    if generated.size != canvas_size:
        raise RuntimeError("Flux1.ai did not return a native 2048x2048 jewelry image.")
    if jewelry_plan.get("review_source_design") and not use_source_earrings:
        reference = references if isinstance(references, Image.Image) else references[0]
        review_jewelry_source_design(reference, generated, jewelry_plan)

    out_filename = f"{job_id}_jewelry_{cat}.png"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    generated.save(OUTPUT_DIR / out_filename, format="PNG", compress_level=1)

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
        "stand_type": stand,
        "display_style": style,
        "presentation_mode": "source_angle" if preserve_source_angle else "mode_c_display_stand",
        "source_angle": jewelry_plan.get("source_angle") or None,
        "detected_item_count": jewelry_plan.get("item_count"),
        "engine": gpu_meta["model"],
        "gpu_name": gpu_meta.get("gpu_name"),
        "gpu_job_id": gpu_meta.get("job_id"),
        "runpod_job_id": gpu_meta.get("runpod_job_id"),
        "views_analyzed": views_analyzed,
        "angle_gallery": angle_gallery or None,
        "suggested_angles": jewelry_plan.get("suggested_angles"),
        "output_png_base64": b64_data,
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
            "stand_type": stand,
            "source_item_count": jewelry_plan.get("item_count"),
            "expected_count": expected_count,
            "views_analyzed": views_analyzed,
            "prompt_time_ms": prompt_time_ms,
            "gpu_generation_time_ms": gpu_time_ms,
            "flux1_credits": gpu_meta.get("credits"),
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
) -> dict[str, Any]:
    """Execute the Direct 2048x2048 Studio Generation Pipeline (strictly separated Cloth vs Jewelry)."""
    t_start = time.perf_counter()
    job_id = job_id or uuid.uuid4().hex[:10]

    if isinstance(image_bytes, list):
        images_rgb = [load_image_bytes(b, normalize_color=force_jewelry) for b in image_bytes if b]
    else:
        images_rgb = [load_image_bytes(image_bytes, normalize_color=force_jewelry)]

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
