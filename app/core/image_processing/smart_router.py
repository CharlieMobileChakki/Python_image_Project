"""Smart Image Processing Router for Arangtik Garment AI.

Classifies incoming garment photographs into 5 distinct processing routes:
- Route A: Already isolated catalogue garment (flat lay, mannequin, or studio shot on clean/white background).
  -> Preserves original pixels 100%! Bypasses generative AI, normalizes canvas to 1024x1024 white background.
- Route B: Garment photographed against a complex background (bed, carpet, floor, hanger).
  -> Performs segmentation & background removal, preserving original visible pixels.
- Route C: Garment worn by a human model.
  -> Detailed segmentation, reference-conditioned ghost mannequin generation with negative constraints.
- Route D: Multi-piece outfit (Salwar suit, Saree + Blouse, 3-Piece suit, Co-ord set).
  -> Multi-piece component extraction with linked parent-child outfit container.
- Route E: Partially visible or occluded garment.
  -> Reference inpainting with explicit occluded and inferred region tracking.
"""
from __future__ import annotations

from enum import Enum
import logging
import os
from pathlib import Path
import threading
from typing import Any
import numpy as np
from PIL import Image, ImageOps
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

# Path to YuNet ONNX model
_YUNET_PATH = Path(__file__).resolve().parent.parent / "assets" / "face_detection_yunet_2023mar.onnx"
_detector_lock = threading.Lock()
_yunet_detector = None

try:
    if _YUNET_PATH.exists():
        import cv2
        _yunet_detector = cv2.FaceDetectorYN.create(str(_YUNET_PATH), "", (320, 320), score_threshold=0.45)
except Exception as _init_err:
    logger.warning("Could not pre-initialize YuNet detector: %s", _init_err)


def _get_face_detector():
    """Retrieve singleton FaceDetectorYN on standardized 320x320 input canvas."""
    global _yunet_detector
    return _yunet_detector


class ProcessingRoute(str, Enum):
    ROUTE_A_ISOLATED_CATALOGUE = "route_a_isolated_catalogue"
    ROUTE_B_COMPLEX_BACKGROUND = "route_b_complex_background"
    ROUTE_C_HUMAN_WORN = "route_c_human_worn"
    ROUTE_D_MULTI_PIECE_OUTFIT = "route_d_multi_piece_outfit"
    ROUTE_E_OCCLUDED_GARMENT = "route_e_occluded_garment"


class RouteClassification(BaseModel):
    route: ProcessingRoute
    confidence: float
    reason: str
    is_already_isolated: bool = False
    has_human_wearer: bool = False
    face_detected: bool = False
    face_confidence: float | None = None
    background_is_clean_white: bool = False
    estimated_item_count: int = 1
    scene_type: str = Field(default="isolated_flat_lay", description="human_model, isolated_flat_lay, mannequin, hanger, folded, complex_surface")


def is_clean_light_background(image: Image.Image, white_threshold: int = 235, std_max: float = 18.0) -> bool:
    """Detect whether image corners and borders are a solid, clean studio white or light background."""
    try:
        rgb = image.convert("RGB")
        w, h = rgb.size
        arr = np.array(rgb)

        # Sample 4 corners (5% box in each corner)
        cw, ch = max(4, int(w * 0.05)), max(4, int(h * 0.05))
        tl = arr[:ch, :cw]
        tr = arr[:ch, -cw:]
        bl = arr[-ch:, :cw]
        br = arr[-ch:, -cw:]

        corners = [tl, tr, bl, br]
        means = [float(np.mean(c)) for c in corners]
        stds = [float(np.std(c)) for c in corners]

        # Check if all 4 corners are light and uniform
        all_bright = all(m >= white_threshold for m in means)
        all_uniform = all(s <= std_max for s in stds)

        # Check top border strip and bottom border strip
        top_strip = arr[:max(2, int(h * 0.02)), :]
        bot_strip = arr[-max(2, int(h * 0.02)):, :]
        top_mean = float(np.mean(top_strip))
        bot_mean = float(np.mean(bot_strip))

        return (all_bright and all_uniform) or (top_mean >= 240 and bot_mean >= 240)
    except Exception as exc:
        logger.warning("Error checking background cleanliness: %s", exc)
        return False


def detect_human_presence_detailed(image: Image.Image) -> tuple[bool, float, dict[str, Any]]:
    """Robust detection of human models versus flat lays, mannequins, hangers, and skin-toned garments.

    1. Face & Head Detection:
       Uses YuNet ONNX face detection (app/core/assets/face_detection_yunet_2023mar.onnx).
       If face confidence >= 0.45: human model is definitively confirmed.
    2. Garment Fabric De-biasing:
       If the dominant color of the foreground garment matches the YCrCb skin tone range
       (e.g. beige, camel, tan, peach, cream, brown fabric), suppresses false human triggers.
    3. Organic Extremity Verification:
       Skin candidate pixels must differ from the garment body (Delta-E > 18) AND be located
       at anatomical limb extremities (head/neck at top, wrists at cuffs, ankles at hem).
    """
    try:
        import cv2
        rgb = np.array(image.convert("RGB"))
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        h, w = bgr.shape[:2]

        # Step 1: YuNet Face Detection on standardized 320x320 canvas
        has_face = False
        face_conf = 0.0
        detector = _get_face_detector()
        if detector is not None:
            try:
                bgr_320 = cv2.resize(bgr, (320, 320), interpolation=cv2.INTER_LINEAR)
                _, faces = detector.detect(bgr_320)
                if faces is not None and len(faces) > 0:
                    # Filter out faces that are printed on the garment (torso/chest: y > 0.25)
                    # For a real human wearer, the face center y in normalized coords must be in head region (y <= 0.25)
                    valid_head_faces = []
                    graphic_print_faces = []
                    for face in faces:
                        f_conf = float(face[-1])
                        if f_conf < 0.45:
                            continue
                        face_y_center = (float(face[1]) + float(face[3]) / 2.0) / 320.0
                        if face_y_center <= 0.25:
                            valid_head_faces.append((f_conf, face_y_center))
                        else:
                            graphic_print_faces.append((f_conf, face_y_center))

                    if valid_head_faces:
                        best_conf = max(f[0] for f in valid_head_faces)
                        face_conf = round(best_conf, 3)
                        return True, face_conf, {
                            "method": "yunet_face_detector",
                            "face_detected": True,
                            "confidence": face_conf,
                            "reason": f"Human face confirmed via YuNet at head position (confidence {face_conf:.2f})",
                            "graphic_face_detected": False,
                        }
                    elif graphic_print_faces:
                        logger.info(
                            "[SMART ROUTER] Face detected in torso/chest region (y > 0.25). Classifying as graphic print on clothing, NOT human wearer."
                        )
            except Exception as face_err:
                logger.warning("YuNet face detector error: %s", face_err)

        # Step 2: Foreground vs Background Segmentation
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        fg_mask = (gray < 248) & (gray > 12)
        fg_count = int(np.sum(fg_mask))
        total_pixels = w * h

        if fg_count < 100:
            return False, 0.0, {
                "method": "insufficient_foreground",
                "face_detected": False,
                "confidence": 0.0,
                "reason": "Insufficient foreground pixels detected",
            }

        # Step 3: De-bias for beige/tan/camel/peach/brown skin-toned garments
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        fg_lab = lab[fg_mask]
        garment_mean_lab = np.mean(fg_lab, axis=0)

        ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
        cr = ycrcb[:, :, 1]
        cb = ycrcb[:, :, 2]
        candidate_skin = (cr >= 133) & (cr <= 173) & (cb >= 77) & (cb <= 127) & fg_mask
        skin_count = int(np.sum(candidate_skin))

        # If > 55% of the foreground is skin-colored, the garment itself is beige/peach/tan/camel!
        if skin_count > 0.55 * fg_count:
            return False, 0.0, {
                "method": "fabric_debiasing",
                "face_detected": False,
                "confidence": 0.0,
                "reason": "Foreground garment itself is skin-toned (beige/tan/camel/peach fabric)",
            }

        # Step 4: Verify distinct color and anatomical limb distribution
        if skin_count > 0.02 * total_pixels:
            skin_lab = lab[candidate_skin]
            skin_mean_lab = np.mean(skin_lab, axis=0)
            color_distance = float(np.linalg.norm(garment_mean_lab - skin_mean_lab))

            # If skin color is nearly identical to the garment body, it is garment cloth, not skin
            if color_distance < 18.0:
                return False, 0.0, {
                    "method": "color_distance_filter",
                    "face_detected": False,
                    "confidence": 0.0,
                    "reason": f"Candidate skin pixels match garment fabric (Delta-E {color_distance:.1f})",
                }

            # Check if candidate skin is located at anatomical extremities:
            # Top 18% (neck / head), Bottom 18% (legs / feet), or Lateral 15% (hands / arms)
            y_indices, x_indices = np.where(candidate_skin)
            top_skin = np.sum(y_indices < int(h * 0.18))
            bottom_skin = np.sum(y_indices > int(h * 0.82))
            lateral_skin = np.sum((x_indices < int(w * 0.15)) | (x_indices > int(w * 0.85)))
            extremity_skin = top_skin + bottom_skin + lateral_skin

            # Exposed human extremities confirmed
            if extremity_skin > 0.45 * skin_count and skin_count > 0.025 * total_pixels:
                return True, 0.88, {
                    "method": "extremity_landmark_analysis",
                    "face_detected": False,
                    "confidence": 0.88,
                    "reason": f"Human limbs/extremities detected (extremity ratio {extremity_skin/skin_count:.2f})",
                }

        return False, 0.0, {
            "method": "heuristic_pass",
            "face_detected": False,
            "confidence": 0.0,
            "reason": "No human face or organic limbs detected; flat lay or catalogue mannequin display",
        }

    except Exception as exc:
        logger.warning("Human detection error (%s); falling back to non-human.", exc)
        return False, 0.0, {"method": "fallback", "face_detected": False, "confidence": 0.0, "reason": str(exc)}


def detect_human_presence(image: Image.Image) -> bool:
    """Backwards-compatible boolean human presence check."""
    has_human, _, _ = detect_human_presence_detailed(image)
    return has_human


def is_garment_border_clipped(image: Image.Image) -> tuple[bool, str]:
    """Detect whether a garment foreground is clipped or truncated by image frame boundaries."""
    try:
        import cv2
        rgb = np.array(image.convert("RGB"))
        h, w = rgb.shape[:2]

        # Sample border background colors (5% margins)
        cw, ch = max(4, int(w * 0.05)), max(4, int(h * 0.05))
        corners = [rgb[:ch, :cw], rgb[:ch, -cw:], rgb[-ch:, :cw], rgb[-ch:, -cw:]]
        corner_means = [np.mean(c, axis=(0, 1)) for c in corners]
        bg_mean = np.mean(corner_means, axis=0)

        # Distinguish foreground by color distance from background
        diff = np.linalg.norm(rgb.astype(float) - bg_mean, axis=2)
        fg_mask = diff > 24.0

        if np.sum(fg_mask) < 500:
            return False, "Insufficient foreground contrast"

        # Check border touches along boundaries
        left_touch = float(np.sum(fg_mask[:, 0])) / float(h)
        right_touch = float(np.sum(fg_mask[:, -1])) / float(h)
        top_touch = float(np.sum(fg_mask[0, :])) / float(w)

        # If clipped across left or right boundary (> 20% of border height)
        if left_touch > 0.20 or right_touch > 0.20:
            return True, f"Garment clipped at lateral canvas edge (left: {left_touch:.1%}, right: {right_touch:.1%})"

        # If clipped across top border (> 25% of border width)
        if top_touch > 0.25:
            return True, f"Garment clipped at top canvas edge ({top_touch:.1%})"

        return False, "Garment completely within frame boundaries"
    except Exception as exc:
        logger.warning("Border clipping check skipped: %s", exc)
        return False, str(exc)


def detect_multi_piece_studio_ensemble(image: Image.Image) -> tuple[bool, int, str]:
    """Detect whether a clean studio image contains multiple separate garments (e.g. Kurta + Pajama or Blazer + Folded Pants).

    Carefully avoids triggering on single trousers (no upper-torso span above legs) or single dresses
    (continuous skirt across center bottom with no vertical inseam gap).
    """
    try:
        import cv2
        rgb = np.array(image.convert("RGB"))
        h, w = rgb.shape[:2]
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        chroma = np.max(rgb, axis=2).astype(np.int16) - np.min(rgb, axis=2).astype(np.int16)
        is_white = ((gray >= 244) & (chroma < 18)).astype(np.uint8)

        # Flood-fill exterior white background
        _, labels = cv2.connectedComponents(is_white, connectivity=4)
        border_labels = np.unique(np.concatenate([labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]]))
        border_labels = border_labels[border_labels > 0]
        fg = (~np.isin(labels, border_labels)).astype(np.uint8)

        num_fg, _, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
        total_fg = int(np.sum(fg))
        if total_fg < 1500:
            return False, 1, "Single small foreground"

        large_blobs = [
            i for i in range(1, num_fg)
            if stats[i, cv2.CC_STAT_AREA] > 0.06 * total_fg and stats[i, cv2.CC_STAT_AREA] > 1500
        ]
        if len(large_blobs) >= 2:
            return True, min(4, len(large_blobs)), f"Detected {len(large_blobs)} physically separated garments on studio canvas"

        # Vertical 2-piece ensemble check (e.g. ghost-mannequin Kurta + Pajama stacked vertically):
        # 1) Upper torso spans widely with sleeves (up_span >= 0.70) AND narrows sharply from kurta hem down to trousers (bot_span <= 0.62 * mid_span),
        #    which NEVER triggers on single dresses (flared bottom bot_span >= mid_span) or single trousers (up_span < 0.55).
        # 2) Or central vertical inseam gap at bottom (bot_center_cov <= 0.12) below solid torso (torso_center_cov >= 0.80).
        if h >= w * 1.25:
            def _row_fill_width(y0: float, y1: float) -> float:
                band = fg[int(h * y0):int(h * y1), :]
                xs = np.where(np.any(band > 0, axis=0))[0]
                return float(xs[-1] - xs[0]) / float(w) if len(xs) > 1 else 0.0

            up_span = _row_fill_width(0.15, 0.35)
            mid_span = _row_fill_width(0.50, 0.68)
            bot_span = _row_fill_width(0.75, 0.95)
            bot_band = fg[int(h * 0.76):int(h * 0.94), :]
            center_x0, center_x1 = int(w * 0.47), int(w * 0.53)
            torso_center_cov = float(np.mean(fg[int(h * 0.25):int(h * 0.55), center_x0:center_x1]))
            bot_center_cov = float(np.mean(bot_band[:, center_x0:center_x1]))
            bot_left_cov = float(np.mean(bot_band[:, int(w * 0.28):int(w * 0.45)]))
            bot_right_cov = float(np.mean(bot_band[:, int(w * 0.55):int(w * 0.72)]))

            is_hem_step_set = (
                up_span >= 0.70
                and mid_span >= 0.45
                and bot_span > 0.15
                and bot_span <= mid_span * 0.62
                and torso_center_cov >= 0.80
            )
            is_gap_set = (
                up_span >= 0.48
                and mid_span >= 0.30
                and torso_center_cov >= 0.80
                and bot_center_cov <= 0.12
                and bot_left_cov >= 0.30
                and bot_right_cov >= 0.30
            )
            if is_hem_step_set or is_gap_set:
                return True, 2, "Detected stacked 2-piece studio ensemble (upper kurta/top + lower trousers)"

        return False, 1, "Single studio garment"
    except Exception as exc:
        logger.warning("Studio multi-piece detection skipped: %s", exc)
        return False, 1, "Fallback single"


def classify_image_processing_route(
    image: Image.Image,
    target_garment: str = "all",
    detected_items_count: int = 1,
    is_multi_ensemble: bool = False,
) -> RouteClassification:
    """Classify the input image into the optimal processing route to prevent unnecessary generative AI reinterpretation."""
    if is_multi_ensemble or detected_items_count > 1:
        return RouteClassification(
            route=ProcessingRoute.ROUTE_D_MULTI_PIECE_OUTFIT,
            confidence=0.96,
            reason="Multi-piece outfit ensemble detected with multiple distinct components.",
            is_already_isolated=False,
            has_human_wearer=True,
            estimated_item_count=detected_items_count,
            scene_type="human_model",
        )

    has_human, face_conf, human_meta = detect_human_presence_detailed(image)
    clean_bg = is_clean_light_background(image)
    is_clipped, clip_reason = is_garment_border_clipped(image)

    # Route E: Partially visible or occluded garment (clipped by canvas boundary)
    if is_clipped and not has_human:
        return RouteClassification(
            route=ProcessingRoute.ROUTE_E_OCCLUDED_GARMENT,
            confidence=0.93,
            reason=f"Partially visible / occluded garment: {clip_reason}. Reference inpainting required.",
            is_already_isolated=False,
            has_human_wearer=False,
            face_detected=False,
            face_confidence=None,
            background_is_clean_white=clean_bg,
            estimated_item_count=1,
            scene_type="clipped_or_occluded",
        )

    # Route A: Already isolated catalogue garment (flat lay, mannequin, or ghost mannequin on clean white background)
    if clean_bg and not has_human:
        if str(target_garment or "all").strip().lower() == "all":
            is_multi_studio, multi_cnt, multi_reason = detect_multi_piece_studio_ensemble(image)
            if is_multi_studio:
                return RouteClassification(
                    route=ProcessingRoute.ROUTE_D_MULTI_PIECE_OUTFIT,
                    confidence=0.94,
                    reason=f"Multi-piece studio ensemble detected: {multi_reason}",
                    is_already_isolated=False,
                    has_human_wearer=False,
                    face_detected=False,
                    face_confidence=None,
                    background_is_clean_white=True,
                    estimated_item_count=multi_cnt,
                    scene_type="studio_multi_piece",
                )
        return RouteClassification(
            route=ProcessingRoute.ROUTE_A_ISOLATED_CATALOGUE,
            confidence=0.99,
            reason="Already isolated catalogue garment on clean white background. Preserving original pixels directly.",
            is_already_isolated=True,
            has_human_wearer=False,
            face_detected=False,
            face_confidence=None,
            background_is_clean_white=True,
            estimated_item_count=1,
            scene_type="isolated_flat_lay",
        )

    # Route C: Garment worn by a human model
    if has_human:
        return RouteClassification(
            route=ProcessingRoute.ROUTE_C_HUMAN_WORN,
            confidence=0.95,
            reason=f"Garment worn by human model: {human_meta.get('reason', 'human presence confirmed')}.",
            is_already_isolated=False,
            has_human_wearer=True,
            face_detected=human_meta.get("face_detected", False),
            face_confidence=face_conf if face_conf > 0 else None,
            background_is_clean_white=clean_bg,
            estimated_item_count=1,
            scene_type="human_model",
        )

    # Route B: Complex background (garment laid on bed, carpet, floor, table, or hanger)
    return RouteClassification(
        route=ProcessingRoute.ROUTE_B_COMPLEX_BACKGROUND,
        confidence=0.92,
        reason="Garment on complex background surface. Segmentation and direct background removal required.",
        is_already_isolated=False,
        has_human_wearer=False,
        face_detected=False,
        face_confidence=None,
        background_is_clean_white=False,
        estimated_item_count=1,
        scene_type="complex_surface",
    )


def process_isolated_catalogue_route(
    image: Image.Image,
    target_size: tuple[int, int] = (1024, 1024),
    target_canvas_coverage: float = 0.82,
) -> Image.Image:
    """Route A execution: 100% direct pixel preservation without generative AI redesign.

    1. Removes any near-white background noise (clamp > 245 to 255).
    2. Bounding box crop tightly around genuine garment pixels.
    3. Resizes proportionally maintaining exact aspect ratio, flare, and stitch geometry.
    4. Centers on pure solid white #FFFFFF 1024x1024 canvas.
    """
    rgb = image.convert("RGB")
    w, h = rgb.size
    arr = np.array(rgb)

    # Find garment foreground bounding box
    gray = np.mean(arr, axis=2)
    fg_mask = gray < 248

    if not np.any(fg_mask):
        # Fallback if image is solid
        canvas = Image.new("RGB", target_size, (255, 255, 255))
        return canvas

    rows = np.any(fg_mask, axis=1)
    cols = np.any(fg_mask, axis=0)
    ymin, ymax = np.where(rows)[0][[0, -1]]
    xmin, xmax = np.where(cols)[0][[0, -1]]

    # Pad bounding box slightly (2%)
    pad_y = max(4, int((ymax - ymin) * 0.02))
    pad_x = max(4, int((xmax - xmin) * 0.02))
    c_ymin = max(0, ymin - pad_y)
    c_ymax = min(h, ymax + pad_y)
    c_xmin = max(0, xmin - pad_x)
    c_xmax = min(w, xmax + pad_x)

    cropped = rgb.crop((c_xmin, c_ymin, c_xmax, c_ymax))
    cw, ch = cropped.size

    # Clean near-white perimeter to #FFFFFF
    c_arr = np.array(cropped)
    near_white = np.all(c_arr >= 244, axis=2)
    c_arr[near_white] = [255, 255, 255]
    cleaned_cropped = Image.fromarray(c_arr)

    # Scale proportionally to fit 82% of target_size
    tw, th = target_size
    max_target_dim = int(min(tw, th) * target_canvas_coverage)
    scale = min(max_target_dim / float(cw), max_target_dim / float(ch))
    new_w = max(1, int(cw * scale))
    new_h = max(1, int(ch * scale))

    scaled_garment = cleaned_cropped.resize((new_w, new_h), Image.Resampling.LANCZOS)

    # Composite onto 1024x1024 pure solid white canvas
    canvas = Image.new("RGB", target_size, (255, 255, 255))
    paste_x = (tw - new_w) // 2
    paste_y = (th - new_h) // 2
    canvas.paste(scaled_garment, (paste_x, paste_y))

    return canvas
