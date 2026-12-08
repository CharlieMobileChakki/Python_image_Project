"""Extract visible jewelry pixels and place them on pure white."""
import cv2
import numpy as np
from PIL import Image, ImageOps


class JewelryCutoutError(ValueError):
    """The original image could not produce a usable cutout."""


def has_jewelry_cutout(image: Image.Image) -> bool:
    return image.mode == "RGBA" and image.getchannel("A").getextrema()[0] == 0


def _with_alpha(image: Image.Image, mask: np.ndarray) -> Image.Image:
    cutout = image.convert("RGBA")
    cutout.putalpha(Image.fromarray(mask.astype(np.uint8) * 255))
    return cutout


def _close_mask(mask: np.ndarray, size: int) -> np.ndarray:
    return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((size, size), np.uint8))


def _remove_mask_specks(mask: np.ndarray) -> np.ndarray:
    _, components, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    min_area = max(5, round(np.count_nonzero(mask) * 0.00045))
    keep = stats[:, cv2.CC_STAT_AREA] >= min_area
    keep[0] = False
    return keep[components]


def _dark_display_cutout(image: Image.Image, category: str) -> Image.Image | None:
    """Separate a coordinated necklace and earring pair on a dark, neutral backing."""
    red, green, blue = np.moveaxis(np.asarray(image, dtype=np.int16), -1, 0)
    peak = np.maximum(np.maximum(red, green), blue)
    matte = (peak < 115) & (np.abs(red - blue) < 20) & (np.abs(green - blue) < 17)
    span = max(9, round(min(image.size) * 0.09))
    backdrop = cv2.blur(matte.astype(np.float32), (span, span))
    saturated = ((red - blue > 29) & (green - blue > 18) & (red > 92)) | (
        (green - red > 19) & (green - blue > 12)
    )
    _, labels, stats, centers = cv2.connectedComponentsWithStats(_close_mask(saturated & (backdrop > 0.29), 3))
    min_area = image.width * image.height * 0.0015
    components = [i for i in range(1, len(stats)) if stats[i, cv2.CC_STAT_AREA] >= min_area]
    if len(components) < 3:
        return None

    necklace = max(components, key=lambda i: stats[i, cv2.CC_STAT_WIDTH])
    nx, ny, nw, nh, _ = stats[necklace]
    pairs = [
        (a, b) for a in components for b in components
        if a != necklace and b != necklace and centers[a, 0] < centers[b, 0]
        and nx < centers[a, 0] < centers[b, 0] < nx + nw
        and abs(stats[a, 1] - stats[b, 1]) < nh * 0.06
        and abs(stats[a, 3] - stats[b, 3]) < nh * 0.12
        and max(centers[a, 1], centers[b, 1]) < centers[necklace, 1]
        and max(stats[a, 2], stats[b, 2]) < nw * 0.42
    ]
    if len(pairs) != 1:
        return None

    near_metal = ((red - blue > 22) & (green - blue > 10) & (peak > 48)) | (
        (green - red > 10) & (green - blue > 8)
    )
    earring_area = np.zeros(peak.shape, dtype=bool)
    pair = pairs[0]
    for index in pair:
        x, y, width, height, _ = stats[index]
        margin_x, margin_y = round(width * 0.42), round(height * 0.04)
        earring_area[
            max(0, y - margin_y):min(image.height, y + height + margin_y),
            max(0, x - margin_x):min(image.width, x + width + margin_x),
        ] = True

    if category == "earrings":
        region = earring_area
        strong = _close_mask(near_metal & region, 3).astype(bool)
    else:
        # Earrings on a bust sit above the necklace's center but can overlap its rectangular bounds.
        # Use their vertical span to exclude the display above the necklace's shoulders.
        earring_top = min(stats[i, 1] for i in pair)
        earring_height = round(sum(stats[i, 3] for i in pair) / len(pair))
        bottom = min(image.height, ny + nh + 4)
        top = max(ny, earring_top + round(earring_height * 0.50))
        if bottom - top < earring_height:
            return None
        try:
            crop, alpha = _grabcut(
                image, (max(0, nx - round(nw * 0.085)), top, min(image.width, nx + nw + 10), bottom),
            )
        except JewelryCutoutError:
            return None
        l, t, r, b = crop
        # Remove only the visible earring silhouette and a narrow edge around it.
        earrings = cv2.dilate(_close_mask(earring_area & near_metal, 5), np.ones((7, 7), np.uint8))
        alpha[(earrings[t:b, l:r] > 0) | matte[t:b, l:r]] = 0
        mask = np.zeros(peak.shape, dtype=bool)
        mask[t:b, l:r] = _remove_mask_specks(alpha)
        return _with_alpha(image, mask) if mask.any() else None
    highlights = (peak > 125) & (np.abs(red - blue) > 8)
    edges = cv2.dilate(strong.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    mask = _remove_mask_specks(strong | (edges & highlights & region))
    return _with_alpha(image, mask) if mask.any() else None


def _neutral_ring_cutout(image: Image.Image, bounds: tuple[int, int, int, int]) -> Image.Image | None:
    """Locate a neutral metal band in a warm, skin-colored region."""
    left, top, right, bottom = bounds
    pad = round(min(right - left, bottom - top) * 0.45)
    crop_left, crop_top = max(0, left - pad), max(0, top - pad)
    crop = image.crop((crop_left, crop_top, min(image.width, right + pad), min(image.height, bottom + pad)))
    work = crop.copy()
    work.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
    red, green, blue = np.moveaxis(np.asarray(work, dtype=np.int16), -1, 0)
    peak = np.maximum(np.maximum(red, green), blue)
    neutral = (red - blue < 25) & (red - green < 20) & (peak > 105)
    _, labels, stats, centers = cv2.connectedComponentsWithStats(_close_mask(neutral, 9))
    center_x = ((left + right) / 2 - crop_left) * work.width / crop.width
    center_y = ((top + bottom) / 2 - crop_top) * work.height / crop.height
    candidates = [
        i for i, (x, y, w, h, area) in enumerate(stats[1:], 1)
        if 0 < x < x + w < work.width and 0 < y < y + h < work.height
        and work.width * work.height * 0.006 < area < work.width * work.height * 0.26
        and 0.15 < area / (w * h) < 0.8
        and abs(centers[i, 0] - center_x) < work.width * 0.28
        and abs(centers[i, 1] - center_y) < work.height * 0.22
    ]
    if not candidates:
        return None

    band = max(candidates, key=lambda i: stats[i, cv2.CC_STAT_AREA])
    seed = np.uint8(labels == band)
    contours, _ = cv2.findContours(seed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    largest = max(contours, key=cv2.contourArea)
    # Pick an elongated solid strip only. Let ordinary segmentation handle ring openings.
    _, (w, h), _ = cv2.minAreaRect(largest)
    if min(w, h) < 2 or max(w, h) < 2.0 * min(w, h):
        return None
    mask = np.zeros(seed.shape, dtype=np.uint8)
    cv2.drawContours(mask, [cv2.convexHull(largest)], -1, 1, cv2.FILLED)
    return _with_alpha(crop, cv2.resize(mask, crop.size, interpolation=cv2.INTER_NEAREST))


def find_high_contrast_jewelry(
    image: Image.Image, bounds: tuple[int, int, int, int] | None, plan: dict,
) -> Image.Image | None:
    """Recover certain high-contrast shapes even when Vision's box misses an edge."""
    if image.mode != "RGB":
        return None
    category = plan.get("category", "")
    evidence = " ".join(str(plan.get(key) or "") for key in
                        ("recognized_label", "jewelry_description", "source_position", "visibility_limits")).lower()
    if bounds and (category == "ring" or category.endswith("_ring")) and "silver" in evidence and (
        "finger" in evidence or "hand" in evidence
    ) and "obscur" in evidence:
        return _neutral_ring_cutout(image, bounds)
    if category in {"necklace", "earrings"} and plan.get("paired_necklace_and_earrings"):
        work = image.copy()
        work.thumbnail((1800, 1800), Image.Resampling.LANCZOS)
        cutout = _dark_display_cutout(work, category)
        if cutout is not None:
            original = image.copy()
            original.putalpha(cutout.getchannel("A").resize(image.size, Image.Resampling.NEAREST))
            return original
    return None


def jewelry_reference_crop(source: Image.Image, cutout: Image.Image) -> Image.Image:
    """Show the original product area with enough surrounding context to spot clipped details."""
    bounds = cutout.getchannel("A").getbbox() if cutout.size == source.size and cutout.mode == "RGBA" else None
    if bounds is None:
        return source
    left, top, right, bottom = bounds
    margin = max(2, round(max(right - left, bottom - top) * 0.08))
    return source.crop((
        max(0, left - margin), max(0, top - margin),
        min(source.width, right + margin), min(source.height, bottom + margin),
    ))


def silver_ring_axis_change(reference: Image.Image, output: Image.Image) -> float | None:
    """Measure a visible silver band's rotation when there is one clear elongated component."""
    axes = []
    for index, image in enumerate((reference, output)):
        work = image.convert("RGB")
        work.thumbnail((512, 512), Image.Resampling.LANCZOS)
        rgb = np.asarray(work, dtype=np.int16)
        red, _, blue = np.moveaxis(rgb, -1, 0)
        peak = rgb.max(axis=2)
        spread = peak - rgb.min(axis=2)
        mask = (spread <= 24) & (peak < 225) & (peak > 55) & (red - blue <= 12)
        _, labels, stats, _ = cv2.connectedComponentsWithStats(_close_mask(mask, 5))
        if len(stats) < 2:
            return None
        ranked = np.argsort(stats[1:, cv2.CC_STAT_AREA])[::-1] + 1
        component = ranked[0]
        x, y, width, height, area = stats[component]
        if (
            area < work.width * work.height * 0.005
            or x == 0 or y == 0 or x + width == work.width or y + height == work.height
            or (len(ranked) > 1 and stats[ranked[1], cv2.CC_STAT_AREA] >= area * 0.5)
            or (index == 0 and area < np.count_nonzero(rgb.min(axis=2) < 235) * 0.5)
        ):
            return None
        rows, columns = np.where(labels == component)
        eigenvalues, basis = np.linalg.eigh(np.cov(np.stack((columns, rows))))
        if eigenvalues[0] <= 0 or eigenvalues[1] / eigenvalues[0] < 4:
            return None
        axes.append(float(np.degrees(np.arctan2(basis[1, 1], basis[0, 1]))))
    return abs((axes[1] - axes[0] + 90) % 180 - 90)


def _grabcut(
    image: Image.Image, bounds: tuple[int, int, int, int],
) -> tuple[tuple[int, int, int, int], np.ndarray]:
    left, top, right, bottom = bounds
    pad = max(4, round(max(right - left, bottom - top) * 0.15))
    crop_left, crop_top = max(0, left - pad), max(0, top - pad)
    crop_bounds = crop_left, crop_top, min(image.width, right + pad), min(image.height, bottom + pad)
    crop = image.crop(crop_bounds)
    work = crop.convert("RGB")
    work.thumbnail((1000, 1000), Image.Resampling.LANCZOS)
    scale_x, scale_y = work.width / crop.width, work.height / crop.height
    x, y = max(1, round((left - crop_left) * scale_x)), max(1, round((top - crop_top) * scale_y))
    width = min(work.width - x - 1, round((right - left) * scale_x))
    height = min(work.height - y - 1, round((bottom - top) * scale_y))
    if min(width, height) < 3:
        raise JewelryCutoutError("The jewelry is too small to isolate. Try a closer photo.")
    mask = np.zeros((work.height, work.width), dtype=np.uint8)
    background = np.zeros((1, 65), dtype=np.float64)
    foreground_model = np.zeros_like(background)
    try:
        cv2.grabCut(np.asarray(work), mask, (x, y, width, height), background, foreground_model, 3,
                    cv2.GC_INIT_WITH_RECT)
    except cv2.error as exc:
        raise JewelryCutoutError("Could not separate the jewelry. Try a closer photo.") from exc
    alpha = cv2.resize(mask % 2, crop.size, interpolation=cv2.INTER_NEAREST)
    return crop_bounds, alpha


def render_jewelry_cutout(
    image: Image.Image, bounds: tuple[int, int, int, int] | None = None,
) -> Image.Image:
    """Use the supplied alpha channel or estimate a mask with local image segmentation."""
    if has_jewelry_cutout(image):
        foreground = image
    else:
        if bounds is None:
            raise JewelryCutoutError("Could not locate the jewelry. Upload a closer photo or a transparent PNG.")
        crop, alpha = _grabcut(image, bounds)
        foreground = _with_alpha(image.crop(crop), alpha)

    alpha = foreground.getchannel("A")
    if not (visible := alpha.getbbox()):
        raise JewelryCutoutError("No visible jewelry could be isolated. Upload a closer photo or a transparent PNG.")
    product = ImageOps.contain(foreground.crop(visible), (1760, 1760), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (2048, 2048), "white")
    canvas.paste(product, ((2048 - product.width) // 2, (2048 - product.height) // 2), product.getchannel("A"))
    return canvas
