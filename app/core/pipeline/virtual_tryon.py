"""End-to-end Virtual Try-On & AI Outfit Stylist pipeline orchestration.

Combines ChatGPT Vision garment/accessory pattern analysis & combination curation
with Seedream multi-image synthesis via Flux1.ai.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import asdict, replace
import logging
import os
from pathlib import Path
from textwrap import shorten
import time
from typing import Any, Callable
import uuid

import numpy as np
from PIL import Image, ImageFilter

logger = logging.getLogger(__name__)

from app.core.ai_generation.flux1_client import (
    FLUX1_MODEL_LABEL, FLUX1_PARALLEL_JOBS, FluxGenerationError, fit_full_body_frame, format_flux_prompt,
    generate_image_via_flux1, is_flux1_configured,
)
from app.core.ai_generation.flux1_models import DEFAULT_TRYON_MODEL, FLUX_IMAGE_MODELS
from app.core.ai_generation.flux1_reference_urls import stage_flux_reference_urls
from app.core.ai_generation.tryon_metrics import count_tryon_event, submit_tryon_work
from app.core.ai_generation.tryon_pose_references import (
    POSE_REFERENCES, legs_crossed, local_head_geometry, local_pose_analysis, neutral_pose_map, pose_distance,
    waist_hand_pose, waist_pose_detail,
)
from app.core.ai_generation.tryon_stylist import (
    analyze_wardrobe_and_plan_tryon,
    detect_tryon_face,
    plan_outfit_pose,
    review_tryon_face,
)
from app.core.image_processing import image_to_base64_data_uri, load_image_bytes
from app.core.pipeline.pipeline_config import OUTPUT_DIR
from app.core.pipeline.tryon_identity import portrait_context_crop
from app.core.pipeline.tryon_quality import (
    apply_footwear_direction, build_tryon_prompt, frame_uploaded_pose, plan_outfit, prepare_product_reference,
    review_tryon_outfit,
)

TRYON_OUTPUT_WIDTH = int(os.getenv("TRYON_OUTPUT_WIDTH", "1536"))
TRYON_OUTPUT_HEIGHT = int(os.getenv("TRYON_OUTPUT_HEIGHT", "2048"))
QUALITY_PRESETS: dict[str, dict[str, Any]] = {
    "standard": {"width": 832, "height": 1152},
    "high": {"width": 1536, "height": 2048},
    "ultra": {"width": 1696, "height": 2528},
}


def clean_studio_backdrop(img: Image.Image) -> Image.Image:
    """Eliminate vertical wall seams, vertical line artifacts, and dirty gradient streaks from seamless studio cyclorama."""
    try:
        arr = np.array(img, dtype=np.float32)
        h, w, _ = arr.shape
        if h < 200 or w < 200:
            return img

        # Sample studio background tone from top corners (strictly away from head/subject)
        corner_w = max(20, int(w * 0.15))
        corner_h = max(20, int(h * 0.10))
        top_left = arr[:corner_h, :corner_w]
        top_right = arr[:corner_h, -corner_w:]
        bg_target = (top_left.mean(axis=(0, 1)) + top_right.mean(axis=(0, 1))) / 2.0

        # Distance in RGB space from true background
        color_dist = np.sqrt(np.sum((arr - bg_target) ** 2, axis=-1))
        luma = arr.mean(axis=-1)

        # Grounding shadow and subject protection:
        # Only target bright background pixels (luma > 208, color_dist < 34)
        bg_affinity = np.clip((34.0 - color_dist) / 16.0, 0.0, 1.0) * np.clip((luma - 208.0) / 25.0, 0.0, 1.0)

        # Ground contact shadow protection: lower 18% floor area where feet contact the ground
        y_coords = np.arange(h).astype(np.float32) / max(1.0, float(h))
        floor_mask = np.clip((y_coords - 0.88) / 0.10, 0.0, 1.0)[..., None]
        bg_affinity = bg_affinity * (1.0 - floor_mask * np.clip((230.0 - luma) / 30.0, 0.0, 1.0))

        # Restrict backdrop cleanup to bright regions connected to the canvas border.
        import cv2

        _, labels = cv2.connectedComponents((bg_affinity > 0.05).astype(np.uint8))
        border = np.unique(np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1])))
        bg_affinity *= np.isin(labels, border[border != 0])

        if bg_affinity.max() > 0.05:
            # Softly blend background towards clean target to eliminate vertical seams
            homogenized = bg_target.reshape(1, 1, 3)
            weight = (bg_affinity[..., None] * 0.82)
            cleaned = arr * (1.0 - weight) + homogenized * weight
            return Image.fromarray(np.clip(cleaned, 0, 255).astype(np.uint8))
        return img
    except Exception as exc:
        logger.debug("Studio backdrop cleaning skipped: %s", exc)
        return img


def refine_facial_micro_clarity(img: Image.Image) -> Image.Image:
    """Refine facial micro-clarity: removes compression pixelation/tearing while boosting iris, lash, and hair crispness."""
    try:
        w, h = img.size
        if w < 256 or h < 256:
            return img

        # Target head region: centered horizontally, top 1% to 24% of vertical height
        hx1 = max(0, int(w * 0.32))
        hy1 = max(0, int(h * 0.01))
        hx2 = min(w, int(w * 0.68))
        hy2 = min(h, int(h * 0.24))

        hw = hx2 - hx1
        hh = hy2 - hy1
        if hw < 32 or hh < 32:
            return img

        head_crop = img.crop((hx1, hy1, hx2, hy2))
        head_np = np.array(head_crop)

        # Edge-preserving bilateral filter to eliminate pixelation and noise tearing on flat skin
        try:
            import cv2
            smooth = cv2.bilateralFilter(head_np, 5, 26, 26)
            detail = head_np.astype(np.float32) - smooth.astype(np.float32)
            refined = np.clip(smooth.astype(np.float32) + detail * 1.30, 0, 255)
        except Exception:
            smooth_pil = head_crop.filter(ImageFilter.GaussianBlur(radius=1.2))
            smooth = np.array(smooth_pil, dtype=np.float32)
            detail = head_np.astype(np.float32) - smooth
            refined = np.clip(smooth + detail * 1.30, 0, 255)

        # 2D Cosine window feathering for 100% seamless, invisible integration
        yy, xx = np.mgrid[0:hh, 0:hw].astype(np.float32)
        margin_x = max(1.0, float(hw) * 0.12)
        margin_y = max(1.0, float(hh) * 0.12)
        fade_x = np.clip(np.minimum(xx, hw - 1 - xx) / margin_x, 0.0, 1.0)
        fade_y = np.clip(np.minimum(yy, hh - 1 - yy) / margin_y, 0.0, 1.0)
        alpha = (0.5 - 0.5 * np.cos(np.pi * np.minimum(fade_x, fade_y)))[..., None]

        blended = (head_np.astype(np.float32) * (1.0 - alpha) + refined * alpha).astype(np.uint8)

        full_arr = np.array(img)
        full_arr[hy1:hy2, hx1:hx2] = blended
        return Image.fromarray(full_arr)
    except Exception as exc:
        logger.debug("Facial micro-clarity refinement skipped: %s", exc)
        return img


def _detect_face_box_cv(avatar_rgb: Image.Image) -> tuple[int, int, int, int] | None:
    """Detect primary face ``(x1, y1, x2, y2)`` via OpenCV YuNet neural detector with robust portrait fallback."""
    w, h = avatar_rgb.size
    try:
        import cv2
        import numpy as np

        from app.core.image_processing.smart_router import _get_face_detector
        detector = _get_face_detector()
        if detector is not None:
            arr_320 = cv2.resize(cv2.cvtColor(np.array(avatar_rgb), cv2.COLOR_RGB2BGR), (320, 320))
            _, faces = detector.detect(arr_320)
            if faces is not None and len(faces) > 0:
                best = max(faces, key=lambda f: float(f[2]) * float(f[3]))
                sx = w / 320.0
                sy = h / 320.0
                x = float(best[0]) * sx
                y = float(best[1]) * sy
                fw = float(best[2]) * sx
                fh = float(best[3]) * sy
                pad_x = fw * 0.30
                pad_y = fh * 0.40
                return (
                    max(0, int(x - pad_x)),
                    max(0, int(y - pad_y)),
                    min(w, int(x + fw + pad_x)),
                    min(h, int(y + fh + 0.25 * fh)),
                )
    except Exception as exc:
        logger.debug("YuNet face detection skipped: %s", exc)

    # Robust intelligent portrait/selfie center-upper fallback (never leave face uncropped)
    return (
        max(0, int(w * 0.14)),
        max(0, int(h * 0.02)),
        min(w, int(w * 0.86)),
        min(h, int(h * 0.72)),
    )


def prepare_face_identity_ref(
    avatar_rgb: Image.Image,
    face_box_2d: list[int] | None = None,
    canvas_size: int = 896,
) -> Image.Image:
    """Create a borderless, soft-feathered head & upper-neck portrait fading smoothly into studio ivory."""
    w, h = avatar_rgb.size
    if w < 128 or h < 128:
        return avatar_rgb

    crop_coords: tuple[int, int, int, int] | None = None
    if face_box_2d and len(face_box_2d) == 4:
        ymin, xmin, ymax, xmax = face_box_2d
        bw = max(1.0, (xmax - xmin) * w / 1000.0)
        bh = max(1.0, (ymax - ymin) * h / 1000.0)
        x1 = max(0, int(xmin * w / 1000.0 - 0.28 * bw))
        y1 = max(0, int(ymin * h / 1000.0 - 0.24 * bh))
        x2 = min(w, int(xmax * w / 1000.0 + 0.28 * bw))
        y2 = min(h, int(ymax * h / 1000.0 + 0.26 * bh))
        if x2 - x1 >= 48 and y2 - y1 >= 48:
            crop_coords = (x1, y1, x2, y2)

    if crop_coords is None:
        cv_box = _detect_face_box_cv(avatar_rgb)
        if cv_box is not None:
            cx1, cy1, cx2, cy2 = cv_box
            bw = max(1.0, float(cx2 - cx1))
            bh = max(1.0, float(cy2 - cy1))
            crop_coords = (
                max(0, int(cx1 - 0.16 * bw)),
                max(0, int(cy1 - 0.14 * bh)),
                min(w, int(cx2 + 0.16 * bw)),
                min(h, int(cy2 + 0.18 * bh)),
            )

    if crop_coords is None:
        return avatar_rgb

    head_crop = avatar_rgb.crop(crop_coords)

    # Scale cleanly to fit canvas with high pixel density
    max_head_dim = int(canvas_size * 0.92)
    head_crop.thumbnail((max_head_dim, max_head_dim), Image.Resampling.LANCZOS)
    rw, rh = head_crop.size
    canvas_size = min(canvas_size, round(max(rw, rh) / 0.92))
    yy, xx = np.mgrid[0:rh, 0:rw].astype(np.float32)

    # Preserve 100% of face, hair volume, glasses, ears, temples, and chin crystal-clear.
    # Soft vertical fade strictly across the bottom 8% where the avatar's old clothing collar begins.
    y_norm = yy / max(1.0, float(rh))
    bottom_fade = np.clip((0.99 - y_norm) / 0.08, 0.0, 1.0)

    # Subtle perimeter soften (outermost 4% of crop edges so raw rectangular photo borders don't show)
    x_edge = np.minimum(xx, rw - 1 - xx) / max(1.0, rw * 0.04)
    y_edge_top = np.clip(yy / max(1.0, rh * 0.04), 0.0, 1.0)
    border_fade = np.clip(np.minimum(x_edge, y_edge_top), 0.0, 1.0)

    raw_alpha = bottom_fade * border_fade
    alpha = 0.5 - 0.5 * np.cos(np.pi * raw_alpha)

    bg_color = np.array([244.0, 241.0, 236.0], dtype=np.float32)
    fg = np.asarray(head_crop, dtype=np.float32)
    blended = np.clip(fg * alpha[..., None] + bg_color * (1.0 - alpha[..., None]), 0, 255).astype(np.uint8)
    feathered = Image.fromarray(blended, mode="RGB")

    canvas = Image.new("RGB", (canvas_size, canvas_size), (244, 241, 236))
    px = (canvas_size - rw) // 2
    py = (canvas_size - rh) // 2
    canvas.paste(feathered, (px, py))
    return canvas


def _decode_group_entries(
    raw_entries: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Decode uploaded image bytes in each garment/accessory group entry to PIL RGB images."""
    decoded: list[dict[str, Any]] = []
    for idx, entry in enumerate(raw_entries):
        img_rgb = load_image_bytes(entry["bytes"], normalize_color=True)
        decoded.append({
            "index": idx,
            "image": img_rgb,
            "role_hint": entry.get("role_hint", "auto"),
            "filename": entry.get("filename") or f"item_{idx + 1}.jpg",
        })
    return decoded


def _retry_limit() -> int:
    try:
        return min(2, max(0, int(os.getenv("TRYON_QUALITY_RETRIES", "0"))))
    except ValueError:
        return 0


def _match_pose_reference_dimensions(
    ref_size: tuple[int, int],
    base_w: int,
    base_h: int,
) -> tuple[int, int]:
    """Scale output dimensions to match the pose reference aspect ratio within the base pixel budget."""
    ref_w, ref_h = ref_size
    if ref_w <= 0 or ref_h <= 0:
        return base_w, base_h
    max_side = max(base_w, base_h)
    scale = min(((base_w * base_h) / (ref_w * ref_h)) ** 0.5, max_side / max(ref_w, ref_h))
    w = min(max_side, max(256, int(round((ref_w * scale) / 8.0)) * 8))
    h = min(max_side, max(256, int(round((ref_h * scale) / 8.0)) * 8))
    return w, h


def process_virtual_tryon_pipeline(
    avatar_bytes: bytes,
    garment_entries: list[dict[str, Any]],
    accessory_entries: list[dict[str, Any]] | None = None,
    max_combinations: int = 1,
    occasion: str = "smart_casual",
    custom_prompt: str | None = None,
    base_url: str = "",
    include_base64: bool = False,
    seed: int | None = None,
    photography_style: str = "auto",
    pose_preference: str = "auto",
    quality_preset: str = "auto",
    *,
    pose_variant: int | None = None,
    progress: Callable[[str, dict], None] | None = None,
    output_dir: Path | None = None,
    benchmark_models: tuple[str, ...] = (),
    pose_reference_bytes: bytes | None = None,
    pose_history: tuple[str, ...] = (),
    previous_pose_landmarks: dict | None = None,
    benchmark_pose_modes: tuple[str, ...] = ("text",),
) -> dict[str, Any]:
    """Run full virtual try-on pipeline: analyze wardrobe -> plan combinations -> synthesize try-on looks."""
    if not garment_entries:
        raise ValueError("At least one garment image is required for virtual try-on.")
    production_model = os.getenv("TRYON_FLUX1_MODEL", "").strip() or DEFAULT_TRYON_MODEL
    model_ids = benchmark_models or (production_model,)
    if any(model_id not in FLUX_IMAGE_MODELS for model_id in model_ids):
        raise ValueError("Unsupported Flux1 Try-On model.")
    if benchmark_models:
        max_combinations = 1
    if benchmark_pose_modes not in (("text",), ("diagram",), ("text", "diagram")) or (
        not benchmark_models and benchmark_pose_modes != ("text",)
    ):
        raise ValueError("Visual pose experiments require benchmark mode.")
    reference_limit = min(FLUX_IMAGE_MODELS[model_id].max_references for model_id in model_ids)

    t_start = time.perf_counter()
    job_id = uuid.uuid4().hex[:12]
    save_dir = OUTPUT_DIR if output_dir is None else output_dir
    retries = _retry_limit()
    first_variant = pose_variant or 0
    prompt_limit = min(FLUX_IMAGE_MODELS[model].prompt_limit for model in model_ids)
    if benchmark_models:
        prompt_limit = min(prompt_limit, 3000)

    def report(stage: str, **details: Any):
        if progress:
            progress(stage, details)

    if not is_flux1_configured():
        raise RuntimeError("Image generation requires FLUX1_API_KEY on the app server.")

    # Start with the quality preset's canvas budget.
    q_key = (quality_preset or "auto").strip().lower()
    if q_key in QUALITY_PRESETS:
        spec = QUALITY_PRESETS[q_key]
        out_w = spec["width"]
        out_h = spec["height"]
    else:
        out_w = TRYON_OUTPUT_WIDTH
        out_h = TRYON_OUTPUT_HEIGHT

    avatar_rgb = load_image_bytes(avatar_bytes, normalize_color=True)
    pose_reference = load_image_bytes(pose_reference_bytes, normalize_color=False) if pose_reference_bytes else None
    if pose_reference is not None:
        out_w, out_h = _match_pose_reference_dimensions(pose_reference.size, out_w, out_h)
    source_analysis = local_pose_analysis(avatar_rgb)
    source_geometry = source_analysis["landmarks"]
    uploaded_analysis = local_pose_analysis(pose_reference) if pose_reference is not None else None
    uploaded_geometry = uploaded_analysis["landmarks"] if uploaded_analysis else {}
    uploaded_head = local_head_geometry(pose_reference) if pose_reference is not None else {}
    uploaded_hands = waist_hand_pose(uploaded_geometry)
    uploaded_hand_detail = waist_pose_detail(pose_reference, uploaded_geometry) if uploaded_hands else None
    garments = _decode_group_entries(garment_entries)
    accessories = _decode_group_entries(accessory_entries or [])

    t_vision = time.perf_counter()
    report("Analyzing uploads", uploaded_garment_count=len(garments))
    plan = analyze_wardrobe_and_plan_tryon(
        avatar_img=avatar_rgb,
        garments=garments,
        accessories=accessories,
        max_combinations=max_combinations,
        occasion=occasion,
    )
    vision_ms = round((time.perf_counter() - t_vision) * 1000, 1)

    garment_by_idx = {g["garment_index"]: g for g in plan["garments"]}
    acc_by_idx = {a["accessory_index"]: a for a in plan["accessories"]}
    combos = plan["combinations"]
    face_box = plan.get("avatar_face_box_2d")
    if face_box:
        ymin, xmin, ymax, xmax = face_box
        width, height = avatar_rgb.size
        face_box_pixels = (round(xmin * width / 1000), round(ymin * height / 1000),
                           round(xmax * width / 1000), round(ymax * height / 1000))
        detected_face = face_box_pixels
    else:
        detected_face = detect_tryon_face(avatar_rgb)
        face_box_pixels = detected_face
        if detected_face:
            x1, y1, x2, y2 = detected_face
            px, py = round((x2 - x1) * .22), round((y2 - y1) * .38)
            face_box_pixels = (max(0, x1 - px), max(0, y1 - py), min(avatar_rgb.width, x2 + px), y2)
    face_detail = avatar_rgb.crop(face_box_pixels) if face_box_pixels and min(
        face_box_pixels[2] - face_box_pixels[0], face_box_pixels[3] - face_box_pixels[1]
    ) >= 48 else None
    portrait_context = (
        portrait_context_crop(avatar_rgb, detected_face, includes_hair=bool(face_box)) if detected_face else None
    )
    portrait_profile = {
        "framing": plan.get("source_framing", "unknown"),
        "face_features": plan.get("forensic_face_details", ""),
        "eyewear_on_face": plan.get("eyewear_on_face"),
        **plan.get("portrait_geometry", {}),
    }
    portrait_profile["local_head_geometry"] = local_head_geometry(avatar_rgb)
    report(
        "Wardrobe analyzed", garments=plan["garments"], original_clothing=plan.get("visible_clothing", {}),
        source_framing=plan.get("source_framing", "unknown"), head_orientation=plan.get("head_orientation", ""),
        portrait=portrait_profile, source_pose=source_analysis, uploaded_pose=uploaded_analysis,
        detected_piece_count=sum(max(1, len(item.get("included_components") or ())) for item in plan["garments"]),
    )

    def _synthesize_combo(combo_idx: int, combo: dict[str, Any]) -> tuple[dict[str, Any] | None, str]:
        g_indices = combo["selected_garment_indices"]
        a_indices = combo["selected_accessory_indices"]
        selected_g_meta = [garment_by_idx[i] for i in g_indices]
        selected_a_meta = [acc_by_idx[i] for i in a_indices]
        look_occasion = combo.get("occasion") or occasion
        outfit = plan_outfit(plan, selected_g_meta, selected_a_meta, look_occasion)
        garment_images = [garments[i]["image"] for i in g_indices]
        accessory_images = [accessories[i]["image"] for i in a_indices]
        products = garment_images + accessory_images
        variant = first_variant + combo_idx
        pose_diagnostics: dict[str, Any] = {}
        pose_plan = plan_outfit_pose(
            selected_g_meta, selected_a_meta,
            occasion=look_occasion,
            pose_preference=pose_preference,
            pose_variant=variant,
            body_proportions=outfit.body_proportions,
            head_orientation=plan.get("head_orientation", ""),
            footwear=asdict(outfit.footwear),
            portrait_profile=portrait_profile,
            photography=photography_style,
            framing=outfit.framing,
            pose_diagnostics=pose_diagnostics,
            pose_reference=pose_reference,
            visual_subject=avatar_rgb,
            visual_products=products,
            visual_context={
                "source_landmarks": source_geometry,
                "uploaded_reference_landmarks": uploaded_geometry,
                "preserved_clothing": outfit.preserved_clothing,
                "hem_can_hide_shoes": outfit.covers_footwear,
                "user_styling_note": (custom_prompt or "")[:180],
            },
            pose_history=pose_history,
        )
        director = pose_diagnostics.get("selected", {})
        outfit = apply_footwear_direction(outfit, director.get("footwear"))
        photography_direction = director.get("photography")
        reference_id = "uploaded" if pose_reference is not None else director.get("reference_id")
        reference_head_to_floor = False
        reference_head_pose = ""
        crossing = None
        if pose_reference is not None:
            cues = pose_diagnostics.get("reference_cues")
            if not cues:
                raise RuntimeError("Could not score a pose from the uploaded reference. Please retry.")
            reference_head_pose = pose_diagnostics.get("reference_head_pose", "")
            arm_pose_cues = pose_diagnostics.get("reference_arm_pose", "")
            if uploaded_hands == "hands_together_at_waist":
                arm_pose_cues = "Bend both elbows and bring both hands together in front of the waist."
            if arm_pose_cues:
                cues = f"{arm_pose_cues} {cues}"
            reference_head_to_floor = bool(
                pose_diagnostics.get("reference_head_to_floor")
                or {"nose", "left_foot", "right_foot"} <= uploaded_geometry.keys()
            )
            floor_margin = (
                uploaded_analysis["measurements"].get("margin_below_lowest_visible_foot")
                if {"left_foot", "right_foot"} <= uploaded_geometry.keys() else None
            )
            outfit = frame_uploaded_pose(
                outfit, head_to_floor=reference_head_to_floor,
                reference_shoes=pose_diagnostics.get("reference_footwear_visible", False), floor_margin=floor_margin,
            )
            outfit = replace(outfit, reference_prop=pose_diagnostics.get("reference_prop", ""))
            photography_direction = {key: value for key, value in (photography_direction or {}).items()
                                     if key in ("lighting", "setting")}
            pose_plan = {**pose_plan, "direction": cues}
            if reference_head_pose:
                pose_plan["head_orientation"] = reference_head_pose
            crossing = legs_crossed(uploaded_geometry) if not outfit.covers_footwear else None
        reference = POSE_REFERENCES.get(reference_id)
        target_geometry = uploaded_geometry if reference_id == "uploaded" else (reference or {}).get("geometry", {})
        target_size = pose_reference.size if reference_id == "uploaded" and pose_reference else (3, 4)
        diagram_mode = "diagram" in benchmark_pose_modes
        diagram_reserve = int(diagram_mode)
        if diagram_mode and not target_geometry:
            raise ValueError("A visual pose comparison requires available target landmarks before generation.")
        if pose_plan["source"] != "ai_outfit_pose" and pose_reference is None:
            report("Fashion planning unavailable", look=combo_idx + 1, fallback=True)
        garment_references = garment_images if benchmark_models else [
            prepare_product_reference(image, item) for image, item in zip(garment_images, selected_g_meta)
        ]
        accessory_references = accessory_images if benchmark_models else [
            prepare_product_reference(image, item) for image, item in zip(accessory_images, selected_a_meta)
        ]
        condition_images = [avatar_rgb, *garment_references, *accessory_references]
        pose_instructions = ""
        if pose_reference is not None:
            if len(condition_images) >= reference_limit - diagram_reserve:
                raise ValueError("The selected look has too many image references to include the uploaded pose.")
            condition_images.append(pose_reference)
            pose_tag = f"<image{len(condition_images)}>"
            pose_instructions = (
                f"Use {pose_tag} as the required body pose. Match its head turn, side tilt, chin angle and visible gaze "
                "relative to the camera, including the head's position over the shoulders. "
                "Preserve the original person's facial features and expression. "
                "Match the reference torso turn, weight shift, elbow bends and how both hands meet or rest. "
                "Reproduce which leg crosses in front, the knee bends, the spacing and direction of both toes, "
                "and which heel is lifted. Keep the same left-right arrangement as seen by the camera, including "
                "the side of each hand gesture or prop. Do not mirror the pose. "
                "Use the same hand placement near the hip if the selected garment has no matching pocket. "
                f"Use <image1> for identity, build and explicitly retained clothes. Ignore the identity and clothes in {pose_tag}.\n"
            )
            if reference_head_pose:
                pose_instructions += f"Reference head orientation: {reference_head_pose}\n"
        face_ref = None
        if portrait_context is not None and len(condition_images) < reference_limit - diagram_reserve:
            condition_images.append(portrait_context)
            face_ref = len(condition_images)
        initial_pose_guide = bool(
            pose_reference is not None and not benchmark_models
            and len(condition_images) < reference_limit and "nose" in target_geometry and len(target_geometry) >= 8
        )
        if initial_pose_guide:
            condition_images.append(neutral_pose_map(target_geometry, (out_w, out_h), target_size))
            if uploaded_hands == "hands_together_at_waist":
                pose_instructions += (
                    f"Use <image{len(condition_images)}> only to place the elbows and joined hands. "
                    "Take head orientation from the pose photo. Do not draw the guide in the output.\n"
                )
            else:
                pose_instructions += (
                    f"Use <image{len(condition_images)}> as the exact body and arm-placement skeleton guide "
                    "(keep left and right sides as shown, do not mirror). "
                    "Take head orientation from the pose photo. Do not draw the guide in the output.\n"
                )
        prompt_budget = prompt_limit - (500 if retries and not benchmark_models else 0) - 220 * diagram_reserve
        default_pose = (
            "\nUse a clean, natural, straight-facing standing pose looking directly toward the camera."
            if pose_reference is None else ""
        )
        prompt_budget -= len(format_flux_prompt(pose_instructions or default_pose)) + 1
        base_prompt = pose_instructions + build_tryon_prompt(
            outfit, plan, pose_plan["direction"], look_occasion, photography_style, custom_prompt, face_ref,
            photography_direction=photography_direction,
            character_limit=prompt_budget,
            uploaded_pose=pose_reference is not None,
        ) + default_pose
        prompt_text = base_prompt
        report("Outfit and pose planned", look=combo_idx + 1, outfit=asdict(outfit), pose=pose_plan,
               pose_reason=pose_plan.get("rationale") or "Using conservative source-compatible directions.",
               pose_compatibility=pose_diagnostics, photography=photography_style,
               photography_direction=photography_direction,
               pose_reference=reference_id,
               reference_study=reference,
               expected_landmarks=target_geometry,
               pose_reference_status="used" if pose_reference is not None else None,
               conditioning="Original portrait and head-to-shoulder detail" if face_ref else "Original portrait")
        def render(model_id, prompt, *, baseline=False, images=None, comparison_id=None):
            model = FLUX_IMAGE_MODELS[model_id]
            images = condition_images if images is None else images
            if len(images) > model.max_references:
                raise ValueError(f"{model.label} supports {model.max_references} references; the look requires {len(images)}.")
            staging = stage_flux_reference_urls(images) if model.https_only else nullcontext()
            native_frame = None

            def capture_native(image):
                nonlocal native_frame
                native_frame = image
                report("Provider native image", model_id=model_id if baseline else None, comparison_id=comparison_id,
                       candidate=image, size=list(image.size))

            with staging as urls:
                count_tryon_event("generation_jobs")
                candidate, metadata = generate_image_via_flux1(
                    reference_image=images, prompt=prompt, width=out_w, height=out_h,
                    model_id=model_id, baseline=baseline, reference_urls=urls,
                    compact_reference=bool(selected_a_meta),
                    strict_prompt=True, preserve_frame=outfit.needs_full_length or pose_reference is not None,
                    on_native_image=capture_native if progress or (pose_reference is not None and not baseline) else None,
                    on_submit_prompt=(
                        lambda text: report("Provider prompt submitted", model_id=model_id,
                                            comparison_id=comparison_id, prompt=text)
                    ) if progress else None,
                )
            return candidate, metadata, native_frame

        def review_outfit(image, *, pose_guide=False):
            actual = local_pose_analysis(image)
            head = local_head_geometry(image) if actual["landmarks"] or uploaded_head else {}
            observed_crossing = legs_crossed(actual["landmarks"]) if crossing is not None else None
            observed_hands = waist_hand_pose(actual["landmarks"]) if uploaded_hands else None
            distance = pose_distance(target_geometry, actual["landmarks"],
                                     expected_size=target_size, observed_size=image.size)
            assessment = review_tryon_outfit(
                avatar_rgb, image, products, outfit,
                pose=pose_plan["direction"], pose_reference=pose_reference,
                reference_head_to_floor=reference_head_to_floor,
                pose_experiment=diagram_mode or pose_guide,
                measured_pose={"body": actual["measurements"], "head": head} if actual["measurements"] or head else None,
                reference_geometry={
                    "joint_distance": distance,
                    "reference_legs_crossed": crossing,
                    "candidate_legs_crossed": observed_crossing,
                    "reference_waist_hand_pose": uploaded_hands,
                    "candidate_waist_hand_pose": observed_hands,
                    "reference_head": uploaded_head,
                    "candidate_head": head,
                } if pose_reference is not None else None,
                landmarks=actual["landmarks"],
                reference_head_pose=reference_head_pose,
                hand_pose_details=(waist_pose_detail(image, actual["landmarks"]), uploaded_hand_detail)
                if observed_hands and uploaded_hand_detail is not None else None,
            )
            if assessment["status"] == "accepted":
                pose_issues = []
                if observed_crossing is not None and crossing != observed_crossing:
                    pose_issues.append("Leg crossing differs from the reference.")
                if observed_hands is not None and uploaded_hands != observed_hands:
                    expected_hands = uploaded_hands.replace("_", " ")
                    pose_issues.append(f"Use {expected_hands} as in the reference, with matching elbow bends.")
                if uploaded_head and head and abs(uploaded_head["eye_line_roll_degrees"] - head["eye_line_roll_degrees"]) >= 18:
                    pose_issues.append("Match the reference head tilt while preserving the avatar's face.")
                if pose_issues:
                    assessment = {**assessment, "status": "pose_mismatch", "issues": pose_issues}
            if progress:
                assessment.update(
                    observed_landmarks=actual["landmarks"],
                    observed_pose_measurements=actual["measurements"],
                    pose_measurement_status=actual["status"],
                    reference_pose_distance=distance,
                    previous_pose_distance=pose_distance(previous_pose_landmarks or {}, actual["landmarks"]),
                )
            return assessment

        if benchmark_models:
            results = []
            guidance_image = neutral_pose_map(target_geometry, (out_w, out_h), target_size) if diagram_mode else None
            if diagram_mode and len(condition_images) + 1 > reference_limit:
                raise ValueError("There is no common reference slot for the controlled pose comparison.")
            for mode, model_id in ((mode, model_id) for mode in benchmark_pose_modes for model_id in benchmark_models):
                trial_id = model_id if benchmark_pose_modes == ("text",) else f"{model_id}__{mode}"
                references, prompt = condition_images, base_prompt
                if mode == "diagram":
                    references = [*condition_images, guidance_image]
                    prompt += (f"\n<image{len(references)}> is an abstract joint guide only. "
                               "Match its visible limb arrangement; identity, garment, texture and background come from the other instructions.")
                model = FLUX_IMAGE_MODELS[model_id]
                params = model.parameters(out_w, out_h, baseline=True)
                record = {"model_id": model_id, "comparison_id": trial_id, "conditioning_mode": mode,
                          "label": model.label, "parameters": params,
                          "attempted": False, "generated": False,
                          "accepted": False, "estimated_credits": model.estimate(params, len(references))}
                start = time.perf_counter()
                report("Generating image", model_id=model_id, comparison_id=trial_id,
                       look=1, attempt=1, prompt=prompt)
                try:
                    native, meta, _ = render(model_id, prompt, baseline=True, images=references,
                                             comparison_id=trial_id)
                    candidate = fit_full_body_frame(native, (out_w, out_h))
                    record.update(attempted=True, generated=True, job_id=meta.get("job_id"), credits=meta.get("credits"),
                                  credits_refunded=meta.get("credits_refunded"), native_size=list(native.size),
                                  final_size=list(candidate.size), provider_timings_ms=meta.get("timings_ms"),
                                  generation_seconds=round(time.perf_counter() - start, 2))
                    report("Candidate rendered", model_id=model_id, comparison_id=trial_id, candidate=candidate)
                    record["face"] = review_tryon_face(avatar_rgb, candidate, source_detail=face_detail)
                    record["outfit_review"] = review_outfit(native if pose_reference is not None else candidate)
                    record["accepted"] = (
                        record["face"] == "accepted" and record["outfit_review"]["status"] == "accepted"
                    )
                except Exception as exc:
                    record.update(attempted=record["attempted"] or isinstance(exc, FluxGenerationError),
                                  error=str(exc)[:500], job_id=getattr(exc, "job_id", record.get("job_id")),
                                  provider_status=getattr(exc, "provider_status", None),
                                  credits=getattr(exc, "credits", record.get("credits")),
                                  credits_refunded=getattr(exc, "refunded", record.get("credits_refunded")))
                record["elapsed_seconds"] = round(time.perf_counter() - start, 2)
                credits = record.get("credits")
                if type(credits) is int:
                    count_tryon_event("provider_credits", 0 if record.get("credits_refunded") is True else credits)
                    count_tryon_event("jobs_with_credit_data")
                report("Model complete", **record)
                results.append(record)
            return {"models": results}, "benchmark_complete"

        retry_references = condition_images
        pose_guide_instruction = ""
        for attempt in range(retries + 1):
            if attempt:
                count_tryon_event("retries")
            report("Generating image", look=combo_idx + 1, attempt=attempt + 1, prompt=prompt_text)
            try:
                out_img, gpu_meta, native_frame = render(production_model, prompt_text, images=retry_references)
            except (RuntimeError, ValueError) as exc:
                report("Renderer failed", look=combo_idx + 1, error=str(exc))
                raise
            credits = gpu_meta.get("credits")
            if type(credits) is int:
                count_tryon_event("provider_credits", credits)
                count_tryon_event("jobs_with_credit_data")
            report("Candidate rendered", look=combo_idx + 1, candidate=out_img,
                   native_size=gpu_meta.get("native_size"), final_size=list(out_img.size),
                   provider_timings_ms=gpu_meta.get("timings_ms"), credits=credits)
            report("Reviewing face and outfit", look=combo_idx + 1)
            face_review = review_tryon_face(avatar_rgb, out_img, source_detail=face_detail)
            quality = (
                review_outfit(native_frame if pose_reference is not None and native_frame is not None else out_img,
                              pose_guide=initial_pose_guide or bool(pose_guide_instruction))
                if face_review == "accepted" else {"status": "skipped_for_face"}
            )
            report("Image reviewed", look=combo_idx + 1, face=face_review, garments=quality)
            if face_review == "accepted" and quality["status"] == "accepted":
                break
            reason = face_review if face_review != "accepted" else quality["status"]
            if reason in ("review_unavailable", "pose_review_unavailable") or attempt == retries:
                logger.info("Try-on review rejected look | job_id=%s look=%s reason=%s", job_id, combo_idx + 1, reason)
                return None, "outfit_review_unavailable" if face_review == "accepted" and reason == "review_unavailable" else reason
            if face_review != "accepted":
                correction = (
                    f"Face review found {face_review.replace('_', ' ')}. Use the source facial anatomy and recognizable expression. "
                    "Keep the required pose's head orientation, with the whole face and jaw-to-neck connection "
                    "visible and lit with the body."
                )
            elif reason.startswith("pose_framing_"):
                correction = (
                    "Step the camera back. Keep the reference stance with the whole figure, both complete "
                    "feet or shoes, and a visible strip of floor beyond both toes and heels. "
                    "Preserve natural overlap and full-length hems."
                )
            elif reason == "pose_mismatch":
                correction = (
                    "Match the uploaded reference's body and head pose while retaining the avatar face. Correct these visible differences: "
                    + ", ".join(quality.get("issues") or [quality.get("observed_pose") or "the stance and gestures"])
                )
                if (pose_reference is not None and not initial_pose_guide and not pose_guide_instruction
                        and len(condition_images) < reference_limit
                        and {"nose", "left_shoulder", "right_shoulder", "left_hip", "right_hip"} <= target_geometry.keys()
                        and ({"left_wrist", "right_wrist"} <= target_geometry.keys()
                             or {"left_ankle", "right_ankle"} <= target_geometry.keys()) and len(target_geometry) >= 8):
                    guide = neutral_pose_map(target_geometry, (out_w, out_h), target_size)
                    retry_references = [*condition_images, guide]
                    pose_guide_instruction = (
                        f"\nUse <image{len(retry_references)}> as a joint-placement guide for the same pose. "
                        "Keep its orientation. Do not draw any lines or markers in the photograph."
                    )
            elif reason == "accessory_mismatch":
                correction = (
                    "Make the supplied accessories clearly visible on their correct body positions. "
                    "Correct each item against its product reference and keep its design and count. "
                    + " ".join(quality.get("issues", []))
                )
            else:
                corrections = [
                    f"{instruction}: {', '.join(quality[field])[:130]}."
                    for field, instruction in (("missing", "Restore missing items"), ("unexpected", "Remove unexpected items"),
                                               ("issues", "Correct these visible problems"))
                    if quality.get(field)
                ]
                correction = ("Correct only the reported issues against the numbered references. "
                              "Keep the verified identity and garment details. " + " ".join(corrections))
            correction_header = "\nCorrection from candidate review: "
            guide_length = len(format_flux_prompt(pose_guide_instruction)) + 1 if pose_guide_instruction else 0
            spare = prompt_limit - len(format_flux_prompt(base_prompt)) - len(correction_header) - guide_length
            prompt_text = base_prompt + correction_header + shorten(
                format_flux_prompt(correction), width=spare, placeholder="",
            ) + pose_guide_instruction

        save_dir.mkdir(parents=True, exist_ok=True)
        out_filename = f"{job_id}_look_{combo_idx + 1:03d}.png"
        out_path = save_dir / out_filename
        out_img.save(out_path, format="PNG")

        clean_base = base_url.rstrip("/")
        rel_url = f"/api/outputs/{out_filename}"
        public_url = f"{clean_base}{rel_url}" if clean_base else rel_url

        res_str = f"{out_img.width}x{out_img.height}"
        b64_uri = image_to_base64_data_uri(out_img) if include_base64 else None

        def _format_garment_item_details(g: dict[str, Any]) -> str:
            parts = [f"{g['colors']}; {g['patterns_and_design']}"]
            tex = g.get("fabric_texture") or g.get("fabric_type")
            if tex and tex.lower() not in g.get("patterns_and_design", "").lower():
                parts.append(f"Texture: {tex}")
            if g.get("has_logo") and g.get("logo_and_graphics") and "strictly none" not in g.get("logo_and_graphics", "").lower():
                parts.append(f"Logo/Marks: {g['logo_and_graphics']}")
            elif g.get("has_logo") is False:
                parts.append("Brand logos: None; preserve original decorative patterns and embroidery")
            return " | ".join(parts)

        garment_details = [
            {
                "role": g["role"],
                "index": g["garment_index"],
                "label": g["title"],
                "details": _format_garment_item_details(g),
                "body_placement": None,
                "is_complementary": False,
            }
            for g in selected_g_meta
        ]
        return {
            "combination_index": combo_idx + 1,
            "title": combo["title"],
            "occasion": combo.get("occasion") or occasion,
            "style_reason": combo["style_reason"],
            "url": public_url,
            "resolution": res_str,
            "output_png_url": public_url,
            "output_png_base64": b64_uri,
            "selected_garment_indices": g_indices,
            "selected_accessory_indices": a_indices,
            "garment_details": garment_details,
            "accessory_details": [
                {
                    "role": "accessory",
                    "index": a["accessory_index"],
                    "label": a["title"],
                    "details": a["design_details"],
                    "body_placement": a["body_placement"],
                }
                for a in selected_a_meta
            ],
            "avatar_description": plan["avatar_summary"],
            "prompt_used": prompt_text,
            "engine": gpu_meta.get("model", FLUX1_MODEL_LABEL),
            "gpu_name": gpu_meta.get("gpu_name", "Flux1.ai"),
            "photography_style": photography_style,
            "pose_preference": pose_preference,
            "pose_plan": pose_plan,
        }, face_review

    if benchmark_models:
        if not combos:
            raise RuntimeError("No compatible outfit was available for model comparison.")
        result, _ = _synthesize_combo(0, combos[0])
        return result

    workers = max(1, min(len(combos), FLUX1_PARALLEL_JOBS))
    if len(combos) > 1 and workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [submit_tryon_work(pool, _synthesize_combo, idx, c) for idx, c in enumerate(combos)]
            checked_looks = [fut.result() for fut in futures]
    else:
        checked_looks = [_synthesize_combo(idx, c) for idx, c in enumerate(combos)]

    generated_looks = [look for look, _ in checked_looks if look is not None]
    rejected_looks = [
        {"combination_index": index + 1, "reason": reason}
        for index, (look, reason) in enumerate(checked_looks) if look is None
    ]
    if rejected_looks and not generated_looks:
        if any(item["reason"] == "pose_framing_mismatch" for item in rejected_looks):
            raise RuntimeError("Virtual Try-On rendered a crop that cut off part of the body. Please retry for a full-body shot.")
        if any(item["reason"] == "pose_framing_unavailable" for item in rejected_looks):
            raise RuntimeError("Virtual Try-On could not determine whether the full figure was inside the frame. Please retry.")
        if any(item["reason"].startswith("pose_") for item in rejected_looks):
            raise RuntimeError("Virtual Try-On could not verify a match to the uploaded pose reference. Please retry.")
        if any(item["reason"] == "accessory_mismatch" for item in rejected_looks):
            raise RuntimeError("Virtual Try-On could not verify that the uploaded accessories were worn correctly. Please retry.")
        if any(item["reason"].startswith("outfit_") for item in rejected_looks):
            raise RuntimeError("Virtual Try-On could not verify a generated outfit against the uploaded garments. Please retry.")
        if all(item["reason"] == "review_unavailable" for item in rejected_looks):
            raise RuntimeError("Virtual Try-On could not verify the faces in the generated looks. Please retry.")
        raise RuntimeError("Virtual Try-On could not produce a clear photographic face that matched the uploaded portrait.")

    total_ms = round((time.perf_counter() - t_start) * 1000, 1)
    return {
        "status": "success",
        "success": True,
        "job_id": job_id,
        "total_combinations": len(generated_looks),
        "combinations": generated_looks,
        "garment_catalog": [{key: value for key, value in item.items() if not key.startswith("_")} for item in plan["garments"]],
        "accessory_catalog": [{key: value for key, value in item.items() if not key.startswith("_")}
                              for item in plan["accessories"]],
        "processing_time_sec": round(total_ms / 1000.0, 2),
        "execution_time_ms": total_ms,
        "mode": "virtual_tryon_stylist",
        "diagnostics": {
            "prompt_source": plan["prompt_source"],
            "avatar_gender": plan.get("avatar_gender", "unknown"),
            "photography_style": photography_style,
            "pose_preference": pose_preference,
            "excluded_accessories": [a["title"] for a in plan.get("excluded_accessories", [])],
            "excluded_garments": [g["title"] for g in plan.get("excluded_garments", [])],
            "vision_analysis_ms": vision_ms,
            "garments_uploaded": len(garments),
            "accessories_uploaded": len(accessories),
            "combinations_requested": max_combinations,
            "combinations_generated": len(generated_looks),
            "face_review_rejections": [
                item for item in rejected_looks if not item["reason"].startswith(("outfit_", "pose_", "accessory_"))
            ],
            "output_resolution": f"{out_w}x{out_h}",
        },
    }
