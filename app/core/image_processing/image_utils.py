"""Image utility helpers (Base64 encoding, format conversion)."""
from __future__ import annotations

import base64
from io import BytesIO
from typing import Any
from PIL import Image


def image_to_base64_data_uri(img: Image.Image) -> str:
    """Convert PIL image to Base64 PNG data URI."""
    buf = BytesIO()
    img.save(buf, format="PNG", optimize=True)
    b64_str = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{b64_str}"


def reference_box_pixels(
    image: Image.Image, box: Any, *, min_size: int = 16,
) -> tuple[int, int, int, int] | None:
    """Convert a normalized Vision box to a crop within the source image."""
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return None
    try:
        coords = [float(value) for value in box]
    except (TypeError, ValueError, OverflowError):
        return None
    scale = 1 if max(coords) <= 1 else 1000
    ymin, xmin, ymax, xmax = coords
    if not (0 <= ymin < ymax <= scale and 0 <= xmin < xmax <= scale):
        return None
    left, top, right, bottom = (
        round(xmin * image.width / scale),
        round(ymin * image.height / scale),
        round(xmax * image.width / scale),
        round(ymax * image.height / scale),
    )
    if right - left < min_size or bottom - top < min_size or (left, top, right, bottom) == (0, 0, *image.size):
        return None
    return left, top, right, bottom

