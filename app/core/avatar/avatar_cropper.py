"""Intelligent bust-up portrait cropper for AI Avatar Generation.

Extracts a perfectly framed bust-up portrait (hair, head, neck, shoulders, upper chest)
using the YuNet neural network face detector with robust portrait fallback.
"""
from __future__ import annotations

import logging
import math
from pathlib import Path
from threading import Lock

import numpy as np
from PIL import Image, ImageEnhance, ImageStat

logger = logging.getLogger(__name__)

ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"
YUNET_ONNX_PATH = ASSETS_DIR / "face_detection_yunet_2023mar.onnx"
_avatar_face_detector = None
_face_detector_lock = Lock()

try:
    if YUNET_ONNX_PATH.exists():
        import cv2
        if hasattr(cv2, "FaceDetectorYN_create"):
            _avatar_face_detector = cv2.FaceDetectorYN_create(
                str(YUNET_ONNX_PATH), "", (320, 320), 0.50, 0.30, 5000
            )
except Exception as _avatar_init_err:
    logger.debug("YuNet avatar pre-init skipped: %s", _avatar_init_err)


def _detect_primary_face(img_rgb: Image.Image) -> np.ndarray | None:
    try:
        import cv2

        if _avatar_face_detector is not None:
            bgr = cv2.cvtColor(np.array(img_rgb), cv2.COLOR_RGB2BGR)
            bgr_320 = cv2.resize(bgr, (320, 320), interpolation=cv2.INTER_LINEAR)
            with _face_detector_lock:
                _, faces = _avatar_face_detector.detect(bgr_320)
            if faces is not None and len(faces) > 0:
                return max(faces, key=lambda face: float(face[2]) * float(face[3]))
    except Exception as exc:
        logger.debug("YuNet face detection skipped: %s", exc)
    return None


def detect_face_bbox_yunet(img_rgb: Image.Image) -> tuple[int, int, int, int] | None:
    """Detect the largest face box in source pixel coordinates."""
    face = _detect_primary_face(img_rgb)
    if face is None:
        return None
    width, height = img_rgb.size
    x, y, face_width, face_height = face[:4]
    return (
        max(0, int(x * width / 320)),
        max(0, int(y * height / 320)),
        min(width, int((x + face_width) * width / 320)),
        min(height, int((y + face_height) * height / 320)),
    )


def portrait_level_angle(img_rgb: Image.Image) -> float:
    """Find a modest whole-photo rotation from the eye line, with no facial warping."""
    face = _detect_primary_face(img_rgb)
    if face is None:
        return 0.0
    left_eye, right_eye = sorted((face[4:6], face[6:8]), key=lambda eye: eye[0])
    dx, dy = right_eye - left_eye
    if dx < face[2] * 0.25:
        return 0.0
    angle = math.degrees(math.atan2(dy * img_rgb.height, dx * img_rgb.width))
    return angle if 2.0 <= abs(angle) <= 15.0 else 0.0


def crop_bust_up_portrait(
    avatar_rgb: Image.Image,
    face_box_2d: list[int] | None = None,
    target_size: int = 1024,
    *,
    enhance: bool = True,
) -> Image.Image:
    """Extract a balanced, centered bust-up portrait suitable for avatar stylization.
    
    Includes hair volume, full head, neck, shoulders, and upper chest/garment.
    Ensures the character is ideally positioned to be framed against a circular halo badge.
    """
    w, h = avatar_rgb.size
    if w < 64 or h < 64:
        return avatar_rgb

    fx1, fy1, fx2, fy2 = (0, 0, 0, 0)
    has_face = False

    # 1. Check Vision face_box_2d [ymin, xmin, ymax, xmax] (0..1000 scale)
    if (
        isinstance(face_box_2d, (list, tuple))
        and len(face_box_2d) == 4
        and all(type(coordinate) is int and 0 <= coordinate <= 1000 for coordinate in face_box_2d)
    ):
        ymin, xmin, ymax, xmax = face_box_2d
        fx1 = max(0, int(xmin * w / 1000.0))
        fy1 = max(0, int(ymin * h / 1000.0))
        fx2 = min(w, int(xmax * w / 1000.0))
        fy2 = min(h, int(ymax * h / 1000.0))
        if fx2 - fx1 >= 32 and fy2 - fy1 >= 32:
            has_face = True

    # 2. Check YuNet neural face detector
    if not has_face:
        yunet_box = detect_face_bbox_yunet(avatar_rgb)
        if yunet_box is not None:
            fx1, fy1, fx2, fy2 = yunet_box
            if fx2 - fx1 >= 32 and fy2 - fy1 >= 32:
                has_face = True

    # Keep the full reference when the face position is unknown.
    if not has_face:
        reference = avatar_rgb.copy()
        reference.thumbnail((target_size, target_size), Image.Resampling.LANCZOS)
        return reference

    fh = float(fy2 - fy1)
    cx = (fx1 + fx2) / 2.0

    # Expand to bust-up framing:
    # - Top: include full hair volume + comfortable headroom (0.65 * fh above face top)
    # - Bottom: include neck, collar, shoulders, and upper chest (1.80 * fh below face bottom)
    crop_top = max(0.0, fy1 - 0.65 * fh)
    crop_bottom = min(float(h), fy2 + 1.80 * fh)
    crop_height = crop_bottom - crop_top

    # Make width roughly proportional for bust-up avatar (near square 1:1 or 4:5)
    desired_width = max(crop_height * 0.95, fx2 - fx1)
    crop_left = max(0.0, cx - desired_width / 2.0)
    crop_right = min(float(w), cx + desired_width / 2.0)

    # Adjust if hitting image borders to keep subject centered
    actual_w = crop_right - crop_left
    if actual_w < desired_width and crop_left <= 0.0:
        crop_right = min(float(w), crop_left + desired_width)
    elif actual_w < desired_width and crop_right >= float(w):
        crop_left = max(0.0, crop_right - desired_width)

    ix1 = int(round(crop_left))
    iy1 = int(round(crop_top))
    ix2 = int(round(crop_right))
    iy2 = int(round(crop_bottom))

    if ix2 - ix1 < 48 or iy2 - iy1 < 48:
        cropped = avatar_rgb
    else:
        cropped = avatar_rgb.crop((ix1, iy1, ix2, iy2))

    # Gentle lighting lift for underexposed / dark images
    if enhance:
        luma = float(ImageStat.Stat(cropped.convert("L")).mean[0])
        if 15.0 < luma < 80.0:
            lift = min(1.22, 92.0 / luma)
            cropped = ImageEnhance.Brightness(cropped).enhance(lift)
        if min(cropped.size) < 500:
            cropped = ImageEnhance.Sharpness(cropped).enhance(1.15)

    # Resize cleanly to target dimension
    cropped_resized = cropped.copy()
    cropped_resized.thumbnail((target_size, target_size), Image.Resampling.LANCZOS)
    return cropped_resized
