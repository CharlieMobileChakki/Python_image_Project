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


def find_nested_jewelry_cutout(
    source: Image.Image, bounds: tuple[int, int, int, int], category: str,
) -> Image.Image | None:
    """Separate a necklace and a physically disconnected drop on a dark display."""
    image = source.convert("RGB")
    image.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
    red, green, blue = np.moveaxis(np.asarray(image, dtype=np.int16), -1, 0)
    peak = np.maximum.reduce((red, green, blue))
    dark = (peak < 90) & (peak - np.minimum.reduce((red, green, blue)) < 30)
    scale_x, scale_y = image.width / source.width, image.height / source.height
    left, top, right, bottom = (round(value * scale) for value, scale in zip(
        bounds, (scale_x, scale_y, scale_x, scale_y), strict=True,
    ))
    if right <= left or bottom <= top or dark[top:bottom, left:right].mean() < 0.30:
        return None

    metal = (red > 75) & (red - blue > 25) & (green - blue > 10)
    red_cord = (red > 75) & (red - green > 32) & (red - blue > 30)
    gap = max(3, round(min(image.size) * 0.003) | 1)
    _, components, stats, _ = cv2.connectedComponentsWithStats(_close_mask(metal | red_cord, gap))
    necklaces = [
        index for index, (x, y, width, height, area) in enumerate(stats[1:], 1)
        if 0 < x < x + width < image.width and width >= image.width * 0.35
        and 0 < y < y + height < image.height
        and area >= image.width * image.height * 0.018
    ]
    if len(necklaces) != 1:
        return None

    necklace = necklaces[0]
    nx, ny, nw, nh, necklace_area = stats[necklace]
    drops = [
        index for index, (x, y, width, height, area) in enumerate(stats[1:], 1)
        if nx < x < x + width < nx + nw and ny < y < y + height < ny + nh
        and nx + nw * 0.22 < x + width / 2 < nx + nw * 0.78
        and height >= width * 0.8 and necklace_area * 0.05 <= area <= necklace_area * 0.45
    ]
    if len(drops) != 1:
        return None

    selected = necklace if category == "necklace" else drops[0]
    mask = components == selected
    margin = round(min(image.size) * 0.06)
    target_region = mask[max(0, top - margin):bottom + margin, max(0, left - margin):right + margin]
    if np.count_nonzero(target_region) < stats[selected, cv2.CC_STAT_AREA] * 0.025:
        return None
    edges = cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    visible = (mask | edges) & (peak > 45) & (red - blue > 12)
    alpha = Image.fromarray(visible.astype(np.uint8) * 255).resize(source.size, Image.Resampling.NEAREST)
    cutout = source.convert("RGBA")
    cutout.putalpha(alpha)
    return cutout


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


def recover_chromatic_jewelry_cutout(
    source: Image.Image, bounds: tuple[int, int, int, int] | None, *, isolate_product: bool,
) -> Image.Image | None:
    """Recover a product that contrasts with a chromatically consistent surrounding."""
    if bounds is None:
        return None
    work = source.convert("RGB")
    work.thumbnail((780, 780), Image.Resampling.LANCZOS)
    span = min(work.size)
    if span < 40:
        return None

    lab = cv2.cvtColor(np.asarray(work), cv2.COLOR_RGB2LAB).astype(np.float32)
    lightness = lab[:, :, 0]
    chroma = lab[:, :, 1:] - 128
    border_width = max(2, round(span * 0.02))
    border = np.concatenate((
        lab[:border_width].reshape(-1, 3), lab[-border_width:].reshape(-1, 3),
        lab[:, :border_width].reshape(-1, 3), lab[:, -border_width:].reshape(-1, 3),
    ))
    border_chroma = border[:, 1:] - 128
    cast = np.median(border_chroma, axis=0)
    strength = np.linalg.norm(cast)
    if strength < 12:
        return None
    cast /= strength
    along_cast = border_chroma @ cast
    if np.percentile(along_cast, 15) < strength * 0.65:
        return None

    # Compensate for shading so a shadow on the surroundings is not itself a foreground seed.
    projected = (chroma @ cast) / (lightness + 85)
    cutoff = np.percentile(along_cast / (border[:, 0] + 85), 35) * 0.93
    seed = np.uint8(projected < cutoff)
    cleanup = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    seed = cv2.morphologyEx(seed, cv2.MORPH_OPEN, cleanup)
    seed = _close_mask(seed, max(3, round(span * 0.012) | 1))
    count, labels, stats, centers = cv2.connectedComponentsWithStats(seed)
    eligible = stats[:, cv2.CC_STAT_AREA] >= work.width * work.height * 0.0018
    border_labels = np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1]))
    border_contact = np.bincount(border_labels, minlength=count)
    eligible &= border_contact <= span * 0.05
    eligible[0] = False

    sx, sy = work.width / source.width, work.height / source.height
    left, top, right, bottom = (
        round(value * scale) for value, scale in zip(bounds, (sx, sy, sx, sy), strict=True)
    )
    overlap = np.bincount(labels[top:bottom, left:right].ravel(), minlength=count)
    overlap[~eligible] = 0
    if not overlap.any():
        return None
    x, y, width, height, _ = stats[overlap.argmax()]
    # Nearby exposed pieces can belong to the target even when an occluder separates them.
    margin = round(max(width, height) * 0.15)
    center_x, center_y = centers.T
    eligible &= (
        (x - margin <= center_x) & (center_x <= x + width + margin)
        & (y - margin <= center_y) & (center_y <= y + height + margin)
    )
    if isolate_product:
        eligible &= overlap > 0
    seed = eligible[labels].astype(np.uint8)

    transition = max(3, round(span * 0.025) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (transition, transition))
    definite_foreground = cv2.erode(seed, kernel).astype(bool)
    if not definite_foreground.any():
        return None
    mask = np.where(seed, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
    mask[cv2.dilate(seed, kernel) == 0] = cv2.GC_BGD
    mask[definite_foreground] = cv2.GC_FGD

    across_cast = (chroma @ np.array([-cast[1], cast[0]])) / (lightness + 85)
    features = np.clip(
        np.stack((lightness, projected * 950, 128 + across_cast * 950), axis=-1), 0, 255,
    ).astype(np.uint8)
    try:
        cv2.grabCut(
            features, mask, None, np.zeros((1, 65)), np.zeros((1, 65)), 3, cv2.GC_INIT_WITH_MASK,
        )
    except cv2.error:
        return None
    alpha = cv2.resize(mask % 2, source.size, interpolation=cv2.INTER_NEAREST)
    return _with_alpha(source, alpha)


def recover_textured_jewelry_cutout(
    source: Image.Image, bounds: tuple[int, int, int, int] | None, *, isolate_product: bool,
) -> Image.Image | None:
    """Use clustered fine detail to relocalize a target against a mixed background."""
    work = source.convert("L")
    work.thumbnail((780, 780), Image.Resampling.LANCZOS)
    span = min(work.size)
    if span < 40:
        return None
    gray = np.asarray(work, dtype=np.float32)
    window = round(span * 0.03) | 1
    detail_window = round(span * 0.043) | 1
    mean = cv2.blur(gray, (window, window))
    variance = np.maximum(cv2.blur(gray ** 2, (window, window)) - mean ** 2, 0)
    edges = cv2.blur(np.abs(cv2.Laplacian(gray, cv2.CV_32F)), (detail_window, detail_window))
    texture = edges * np.sqrt(variance)
    seed = _close_mask(texture > np.percentile(texture, 70), window)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(seed)
    area = stats[:, cv2.CC_STAT_AREA]
    score = area.copy()
    sx, sy = work.width / source.width, work.height / source.height
    if bounds is not None:
        left, top, right, bottom = (
            round(value * scale) for value, scale in zip(bounds, (sx, sy, sx, sy), strict=True)
        )
        overlap = np.bincount(labels[top:bottom, left:right].ravel(), minlength=count)
        score += overlap
        if isolate_product:
            score[overlap == 0] = 0
    score[area < work.width * work.height * 0.01] = 0
    score[0] = 0
    if not score.any():
        return None

    x, y, width, height, _ = stats[score.argmax()]
    margin = round(span * 0.05)
    refined_bounds = (
        max(0, round((x - margin) / sx)), max(0, round((y - margin) / sy)),
        min(source.width, round((x + width + margin) / sx)),
        min(source.height, round((y + height + margin) / sy)),
    )
    try:
        return extract_visible_jewelry(source, refined_bounds)
    except JewelryCutoutError:
        return None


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


def extract_visible_jewelry(
    source: Image.Image, bounds: tuple[int, int, int, int],
) -> Image.Image:
    """Put a rectangle-initialized mask into the original photo's coordinates."""
    crop, mask = _grabcut(source, bounds)
    alpha = Image.new("L", source.size)
    alpha.paste(Image.fromarray(mask * 255), crop)
    if not alpha.getbbox():
        raise JewelryCutoutError("No visible jewelry could be isolated.")
    foreground = source.convert("RGBA")
    foreground.putalpha(alpha)
    return foreground


def constrain_generated_jewelry(
    source: Image.Image, generated: Image.Image, alpha: Image.Image,
) -> Image.Image:
    """Register generated detail to the visible source outline and discard everything outside it."""
    if not (bounds := alpha.getbbox()):
        raise JewelryCutoutError("The visible jewelry outline is empty.")
    detector = cv2.SIFT_create(nfeatures=2200)
    reference = source.convert("L")
    candidate = generated.convert("L")
    reference.thumbnail((960, 960), Image.Resampling.LANCZOS)
    candidate.thumbnail((960, 960), Image.Resampling.LANCZOS)
    feature_mask = np.asarray(alpha.resize(reference.size, Image.Resampling.NEAREST))
    feature_mask = cv2.erode(feature_mask, np.ones((7, 7), np.uint8))
    ref_points, ref_descriptors = detector.detectAndCompute(np.asarray(reference), feature_mask)
    gen_points, gen_descriptors = detector.detectAndCompute(np.asarray(candidate), None)
    alignment_error = "The generated jewelry could not be aligned to the visible source."
    if ref_descriptors is None or len(ref_descriptors) < 2 or gen_descriptors is None:
        raise JewelryCutoutError(alignment_error)
    matches = [
        first for first, second in cv2.BFMatcher().knnMatch(gen_descriptors, ref_descriptors, k=2)
        if first.distance < 0.77 * second.distance
    ]
    if len(matches) < 8:
        raise JewelryCutoutError(alignment_error)
    generated_points = np.float32([gen_points[match.queryIdx].pt for match in matches])
    reference_points = np.float32([ref_points[match.trainIdx].pt for match in matches])
    transform, inliers = cv2.estimateAffinePartial2D(
        generated_points, reference_points, method=cv2.RANSAC, ransacReprojThreshold=4,
    )
    if transform is None or np.count_nonzero(inliers) < max(8, len(matches) * 0.30):
        raise JewelryCutoutError(alignment_error)
    matched_extent = np.ptp(reference_points[inliers.ravel() == 1], axis=0)
    _, _, outline_width, outline_height = cv2.boundingRect(feature_mask)
    if max(matched_extent / (outline_width, outline_height)) < 0.30:
        raise JewelryCutoutError(alignment_error)

    left, top, right, bottom = bounds
    width, height = right - left, bottom - top
    scale = 1760 / max(width, height)
    source_to_canvas = np.array([
        [scale, 0, (2048 - width * scale) / 2 - left * scale],
        [0, scale, (2048 - height * scale) / 2 - top * scale],
        [0, 0, 1],
    ])
    from_reference = np.diag([source.width / reference.width, source.height / reference.height, 1])
    to_candidate = np.diag([candidate.width / generated.width, candidate.height / generated.height, 1])
    aligned = source_to_canvas @ from_reference @ np.vstack([transform, [0, 0, 1]]) @ to_candidate
    size = (2048, 2048)
    generated_pixels = cv2.warpAffine(
        np.asarray(generated.convert("RGB")), aligned[:2], size,
        flags=cv2.INTER_LANCZOS4, borderValue=(255, 255, 255),
    )
    visible = cv2.warpAffine(np.asarray(alpha), source_to_canvas[:2], size, flags=cv2.INTER_LINEAR)
    result = Image.new("RGB", size, "white")
    result.paste(Image.fromarray(generated_pixels), mask=Image.fromarray(visible))
    return result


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
