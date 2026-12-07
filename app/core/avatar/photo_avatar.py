"""Compose a studio avatar using pixels from the original photograph."""
from __future__ import annotations

from pathlib import Path
from threading import Lock

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from app.core.avatar.avatar_cropper import portrait_level_angle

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
    alpha = np.clip((scores - 0.08) / 0.84, 0, 1)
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


def compose_photo_avatar(photo: Image.Image, size: int, halo_color: str, doodle: str) -> Image.Image:
    """Level and frame the original portrait, then composite it onto the selected backdrop."""
    foreground = photo.copy()
    foreground.putalpha(portrait_alpha_mask(photo))
    if angle := portrait_level_angle(photo):
        foreground = foreground.rotate(angle, Image.Resampling.BICUBIC, expand=True)
    bounds = foreground.getchannel("A").point(lambda value: 255 if value >= 32 else 0).getbbox()
    if bounds is None:
        raise RuntimeError("Avatar Studio could not separate the portrait from the background.")
    framed = ImageOps.contain(foreground.crop(bounds), (size, round(size * 0.95)), Image.Resampling.LANCZOS)
    canvas = _draw_background(size, halo_color, doodle)
    canvas.paste(framed, ((size - framed.width) // 2, size - framed.height), framed)
    return canvas
