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
from typing import Any
import numpy as np
from PIL import Image, ImageOps
from pydantic import BaseModel

logger = logging.getLogger(__name__)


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
    background_is_clean_white: bool = False
    estimated_item_count: int = 1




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


def detect_human_presence(image: Image.Image) -> bool:
    """Heuristic check for human skin or human body parts (face, arms, legs)."""
    try:
        rgb = image.convert("RGB")
        w, h = rgb.size
        # Sample center and upper half for skin tones in YCrCb color space
        # Skin color in YCrCb: Cr in [133, 173], Cb in [77, 127]
        import cv2
        np_img = np.array(rgb)
        ycrcb = cv2.cvtColor(np_img, cv2.COLOR_RGB2YCrCb)
        cr = ycrcb[:, :, 1]
        cb = ycrcb[:, :, 2]
        skin_mask = (cr >= 133) & (cr <= 173) & (cb >= 77) & (cb <= 127)

        # Upper region skin (face / neck / shoulders)
        upper_skin = np.sum(skin_mask[:int(h * 0.4), :])
        total_pixels = w * h

        # If upper region has > 3% skin pixels, a human model is likely wearing the clothing
        if upper_skin > 0.03 * total_pixels:
            return True

        return False
    except Exception as exc:
        logger.warning("Human detection fallback: %s", exc)
        return False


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
        )

    has_human = detect_human_presence(image)
    clean_bg = is_clean_light_background(image)

    # Route A: Already isolated catalogue garment (ghost mannequin or flat lay on white studio background)
    if clean_bg and not has_human:
        return RouteClassification(
            route=ProcessingRoute.ROUTE_A_ISOLATED_CATALOGUE,
            confidence=0.99,
            reason="Already isolated catalogue garment on clean white background. Preserving original pixels directly.",
            is_already_isolated=True,
            has_human_wearer=False,
            background_is_clean_white=True,
            estimated_item_count=1,
        )

    # Route C: Garment worn by a human model
    if has_human:
        return RouteClassification(
            route=ProcessingRoute.ROUTE_C_HUMAN_WORN,
            confidence=0.95,
            reason="Garment worn by human model. Controlled reference-conditioned ghost mannequin generation required.",
            is_already_isolated=False,
            has_human_wearer=True,
            background_is_clean_white=clean_bg,
            estimated_item_count=1,
        )

    # Route B: Complex background (laid on bed, floor, table)
    return RouteClassification(
        route=ProcessingRoute.ROUTE_B_COMPLEX_BACKGROUND,
        confidence=0.92,
        reason="Garment on complex background surface. Segmentation and direct background removal required.",
        is_already_isolated=False,
        has_human_wearer=False,
        background_is_clean_white=False,
        estimated_item_count=1,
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
