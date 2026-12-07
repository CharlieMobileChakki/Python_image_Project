"""Compose a studio avatar using pixels from the original photograph."""
from __future__ import annotations

from pathlib import Path
from threading import Lock

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

from app.core.avatar.avatar_cropper import detect_face_bbox_yunet, portrait_level_angle
from app.core.image_processing.image_utils import reference_box_pixels

_MASK_MODEL = Path(__file__).resolve().parent.parent / "assets" / "u2netp.onnx"
_mask_network = None
_mask_lock = Lock()


def portrait_alpha_mask(photo: Image.Image) -> Image.Image:
    """Predict foreground opacity with U2NETP; the network never renders RGB pixels."""
    global _mask_network
    resized = np.asarray(photo.resize((320, 320), Image.Resampling.LANCZOS), dtype=np.float32) / 255
    mean = np.array((0.485, 0.456, 0.406), dtype=np.float32)
    std = np.array((0.229, 0.224, 0.225), dtype=np.float32)
    blob = ((resized - mean) / std).transpose(2, 0, 1)[None].copy()
    try:
        with _mask_lock:
            if _mask_network is None:
                _mask_network = cv2.dnn.readNetFromONNX(str(_MASK_MODEL))
            _mask_network.setInput(blob)
            scores = _mask_network.forward()[0, 0].copy()
    except cv2.error as exc:
        raise RuntimeError("Avatar Studio could not run the portrait background remover.") from exc

    if not np.isfinite(scores).all() or scores.max() < 0.5:
        raise RuntimeError("Avatar Studio could not separate the portrait from the background.")
    alpha = np.clip((scores - 0.27) / 0.55, 0, 1)
    return Image.fromarray(np.rint(alpha * 255).astype(np.uint8)).resize(photo.size, Image.Resampling.LANCZOS)


def _draw_background(size: int, halo_color: str, doodle: str) -> Image.Image:
    canvas = Image.new("RGB", (size, size), "#FAF8F5")
    draw = ImageDraw.Draw(canvas)

    def points(*coordinates: float) -> tuple[int, ...]:
        return tuple(round(value * size) for value in coordinates)

    draw.ellipse(points(0.075, 0.045, 0.925, 0.895), fill=halo_color)
    ink = "#69758D"
    if doodle == "heart":
        draw.ellipse(points(0.143, 0.247, 0.176, 0.280), fill=ink)
        draw.ellipse(points(0.173, 0.247, 0.206, 0.280), fill=ink)
        draw.polygon(points(0.146, 0.271, 0.203, 0.271, 0.175, 0.302), fill=ink)
    elif doodle in {"sparks", "stars"}:
        accents = [(0.17, 0.26, 0.028), (0.83, 0.32, 0.019)]
        if doodle == "sparks":
            accents.append((0.13, 0.32, 0.013))
        for x, y, radius in accents:
            inner = radius * 0.25
            draw.polygon(points(x, y - radius, x + inner, y - inner, x + radius, y, x + inner, y + inner,
                                x, y + radius, x - inner, y + inner, x - radius, y, x - inner, y - inner), fill=ink)
    return canvas


def _remove_edge_spill(photo: Image.Image, alpha: Image.Image) -> Image.Image:
    """Use nearby foreground colors on the translucent outline to remove background-colored fringes."""
    opacity = np.asarray(alpha)
    solid = opacity >= 248
    if not solid.any() or solid.all():
        return photo

    radius = max(2, round(max(photo.size) / 200))
    near_background = cv2.dilate((opacity <= 24).astype(np.uint8), np.ones((2 * radius + 1,) * 2, np.uint8))
    distance, labels = cv2.distanceTransformWithLabels(
        (~solid).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL,
    )
    edge = (opacity > 0) & ~solid & (near_background > 0) & (distance <= radius)
    if not edge.any():
        return photo

    rgb = np.array(photo)
    colors = np.empty((int(labels.max()) + 1, 3), dtype=np.uint8)
    colors[labels[solid]] = rgb[solid]
    rgb[edge] = colors[labels[edge]]
    return Image.fromarray(rgb)


def compose_photo_avatar(
    photo: Image.Image, size: int, halo_color: str, doodle: str, *, face_box_2d: list[int] | None = None,
) -> Image.Image:
    """Level and frame the original portrait, then composite it onto the selected backdrop."""
    photo = photo.copy()
    photo.thumbnail((1536, 1536), Image.Resampling.LANCZOS)
    face = detect_face_bbox_yunet(photo) or reference_box_pixels(photo, face_box_2d)
    alpha = portrait_alpha_mask(photo)
    bounds = alpha.point(lambda value: 255 if value >= 32 else 0).getbbox()
    if bounds is None:
        raise RuntimeError("Avatar Studio could not separate the portrait from the background.")

    foreground = _remove_edge_spill(photo, alpha).convert("RGBA")
    foreground.putalpha(alpha)
    canvas = _draw_background(size, halo_color, doodle)
    if face:
        x1, y1, x2, y2 = face
        face_height = y2 - y1
        center_x, center_y = (x1 + x2) / 2, (y1 + y2) / 2
        side = max(round(face_height * 2.65), round((x2 - x1) * 2.75))
        top = round(y1 - face_height * 0.66)
        # Keep a clipped source shoulder at the canvas edge, instead of exposing its cut inside the avatar.
        visible = alpha.crop((0, top, photo.width, top + side))
        left_clipped = visible.crop((0, 0, 1, side)).getextrema()[1] >= 128
        right_clipped = visible.crop((photo.width - 1, 0, photo.width, side)).getextrema()[1] >= 128
        if left_clipped or right_clipped:
            side = min(side, photo.width)
        left = round(center_x - side / 2)
        if left_clipped:
            left = max(0, left)
        if right_clipped:
            left = min(photo.width - side, left)
        top_clipped = top < 0 and alpha.crop((left, 0, left + side, 1)).getextrema()[1] >= 128
        bottom_clipped = (
            top + side > photo.height
            and alpha.crop((left, photo.height - 1, left + side, photo.height)).getextrema()[1] >= 128
        )
        if top_clipped and bottom_clipped:
            side = min(side, photo.height)
        if top_clipped:
            top = max(0, top)
        if bottom_clipped:
            top = min(photo.height - side, top)
        if not (left_clipped or right_clipped or top_clipped or bottom_clipped):
            if angle := portrait_level_angle(photo):
                foreground = foreground.rotate(angle, Image.Resampling.BICUBIC, center=(center_x, center_y))
        crop = foreground.crop((left, top, left + side, top + side))
        framed = crop.resize((size, size), Image.Resampling.LANCZOS)
        canvas.paste(framed, (0, 0), framed)
        return canvas.filter(ImageFilter.UnsharpMask(radius=0.7, percent=45, threshold=4)) if size > side * 2 else canvas

    framed = ImageOps.contain(foreground.crop(bounds), (size, round(size * 0.95)), Image.Resampling.LANCZOS)
    canvas.paste(framed, ((size - framed.width) // 2, size - framed.height), framed)
    return canvas
