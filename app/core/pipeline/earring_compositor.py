"""Compose the original earring pixels onto an empty catalog display."""

from itertools import combinations

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from app.core.image_processing.image_utils import reference_box_pixels


def find_high_contrast_earring_pair(source: Image.Image) -> list[tuple[int, int, int, int]] | None:
    """Propose a single similar-shaped pair when both pieces stand out from the background."""
    preview = source.convert("RGB")
    preview.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
    hsv = cv2.cvtColor(np.asarray(preview), cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, (0, 65, 100), (179, 255, 255))
    kernel = max(3, (round(min(preview.size) * 0.006) | 1))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((kernel, kernel), np.uint8))
    _, _, regions, _ = cv2.connectedComponentsWithStats(mask)
    min_area = preview.width * preview.height * 0.00045
    candidates = [
        (int(x), int(y), int(width), int(height))
        for x, y, width, height, area in regions[1:]
        if area >= min_area and min(width, height) >= 16 and 0.25 <= height / width <= 9
        and width < preview.width * 0.3 and height < preview.height * 0.33
    ]
    if len(candidates) > 40:
        return None
    pairs = []
    for left, right in combinations(sorted(candidates), 2):
        lx, ly, lw, lh = left
        rx, ry, rw, rh = right
        gap = rx - (lx + lw)
        if (0 <= gap < 2.5 * max(lw, rw) and abs(ly - ry) < 0.16 * max(lh, rh)
                and min(lh, rh) > 0.8 * max(lh, rh) and min(lw, rw) > 0.73 * max(lw, rw)):
            pairs.append((left, right))
            if len(pairs) > 1:
                return None
    if not pairs:
        return None
    scale_x, scale_y = source.width / preview.width, source.height / preview.height
    bounds = []
    for x, y, width, height in pairs[0]:
        pad_x, pad_y = max(3, round(width * 0.08)), max(3, round(height * 0.035))
        bounds.append((max(0, round((x - pad_x) * scale_x)), max(0, round((y - pad_y) * scale_y)),
                       min(source.width, round((x + width + pad_x) * scale_x)),
                       min(source.height, round((y + height + pad_y) * scale_y))))
    return bounds


def earring_source_bounds(source: Image.Image, boxes, expected_count):
    if not isinstance(boxes, list) or len(boxes) not in {1, 2}:
        return None
    if expected_count is not None and len(boxes) != expected_count:
        return None
    bounds = [reference_box_pixels(source, box, min_size=16) for box in boxes]
    if any(bound is None for bound in bounds):
        return None
    for a, b in combinations(bounds, 2):
        overlap = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
        smaller_area = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
        if overlap > smaller_area * 0.1:
            return None
    return sorted(bounds, key=lambda box: box[0] + box[2])


def _extract_earring(source: Image.Image, bounds: tuple[int, int, int, int]) -> Image.Image:
    left, top, right, bottom = bounds
    width, height = right - left, bottom - top
    pad = max(4, round(min(width, height) * 0.15))
    if left == 0 or top == 0 or right == source.width or bottom == source.height:
        raise ValueError("An earring reaches the photo edge. Upload a close-up showing the whole piece.")
    crop_left, crop_top = max(0, left - pad), max(0, top - pad)
    crop = source.crop((crop_left, crop_top, min(source.width, right + pad), min(source.height, bottom + pad)))
    rgb = np.asarray(crop.convert("RGB"))
    mask = np.zeros(rgb.shape[:2], dtype=np.uint8)
    models = [np.zeros((1, 65), np.float64) for _ in range(2)]
    try:
        cv2.grabCut(rgb, mask, (left - crop_left, top - crop_top, width, height), *models, 5, cv2.GC_INIT_WITH_RECT)
    except cv2.error as exc:
        raise ValueError("Could not isolate the earring from the background. Upload a clear close-up.") from exc
    foreground = (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)
    visible_fraction = int(foreground.sum()) / (width * height)
    if not 0.035 <= visible_fraction <= 0.92:
        raise ValueError("Could not isolate the earring from the background. Upload a clear close-up.")
    alpha = Image.fromarray(foreground.astype(np.uint8) * 255)
    crop.putalpha(alpha)
    return crop.crop(alpha.getbbox())


def compose_source_earrings(source: Image.Image, bounds: list[tuple[int, int, int, int]]) -> Image.Image:
    pieces = [_extract_earring(source, box) for box in bounds]

    canvas = Image.new("RGBA", (2048, 2048), (249, 246, 239, 255))
    shadow = Image.new("RGBA", canvas.size)
    draw = ImageDraw.Draw(shadow)
    draw.ellipse((492, 1728, 1556, 1960), fill=(89, 66, 43, 63))
    canvas.alpha_composite(shadow.filter(ImageFilter.GaussianBlur(45)))

    draw = ImageDraw.Draw(canvas)
    draw.rounded_rectangle((535, 1695, 1513, 1880), radius=76, fill=(220, 201, 171))
    draw.rounded_rectangle((558, 1674, 1490, 1797), radius=57, fill=(239, 224, 199))
    draw.rounded_rectangle((963, 365, 1085, 1739), radius=48, fill=(224, 206, 177))
    draw.rounded_rectangle((972, 372, 1059, 1717), radius=36, fill=(236, 220, 193))
    draw.rounded_rectangle((340, 265, 1708, 463), radius=54, fill=(226, 208, 179))
    draw.rounded_rectangle((353, 270, 1693, 421), radius=47, fill=(239, 224, 200))

    scale = min(1140 / max(piece.height for piece in pieces), 542 / max(piece.width for piece in pieces))
    post_positions = (650, 1398) if len(pieces) == 2 else (1024,)
    for original, center_x in zip(pieces, post_positions, strict=True):
        size = tuple(max(1, round(length * scale)) for length in original.size)
        piece = original.resize(size, Image.Resampling.LANCZOS)
        canvas.alpha_composite(piece, (center_x - piece.width // 2, 420))
    return canvas.convert("RGB")
