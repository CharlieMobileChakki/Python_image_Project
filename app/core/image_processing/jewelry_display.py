"""Extract visible jewelry pixels and place them on pure white."""
import cv2
import numpy as np
from PIL import Image, ImageOps


def has_jewelry_cutout(image: Image.Image) -> bool:
    return image.mode == "RGBA" and image.getchannel("A").getextrema()[0] == 0


def render_jewelry_cutout(
    image: Image.Image, bounds: tuple[int, int, int, int] | None = None,
) -> Image.Image:
    """Use the supplied alpha channel or estimate a mask with local image segmentation."""
    if has_jewelry_cutout(image):
        foreground = image
    else:
        if bounds is None:
            raise ValueError("Could not locate the jewelry. Upload a closer photo or a transparent PNG.")
        left, top, right, bottom = bounds
        pad = max(4, round(max(right - left, bottom - top) * 0.15))
        crop_left, crop_top = max(0, left - pad), max(0, top - pad)
        crop = image.crop((crop_left, crop_top, min(image.width, right + pad), min(image.height, bottom + pad)))
        work = crop.convert("RGB")
        work.thumbnail((1000, 1000), Image.Resampling.LANCZOS)
        scale_x, scale_y = work.width / crop.width, work.height / crop.height
        x, y = max(1, round((left - crop_left) * scale_x)), max(1, round((top - crop_top) * scale_y))
        width = min(work.width - x - 1, round((right - left) * scale_x))
        height = min(work.height - y - 1, round((bottom - top) * scale_y))
        if min(width, height) < 3:
            raise ValueError("The jewelry is too small to isolate. Upload a closer photo or a transparent PNG.")
        mask = np.zeros((work.height, work.width), dtype=np.uint8)
        background = np.zeros((1, 65), dtype=np.float64)
        foreground_model = np.zeros_like(background)
        try:
            cv2.grabCut(np.asarray(work), mask, (x, y, width, height), background, foreground_model, 3,
                        cv2.GC_INIT_WITH_RECT)
        except cv2.error as exc:
            raise ValueError("Could not separate the jewelry. Upload a closer photo or a transparent PNG.") from exc
        foreground = crop.convert("RGBA")
        alpha = Image.fromarray((mask % 2) * 255).resize(crop.size, Image.Resampling.NEAREST)
        foreground.putalpha(alpha)

    alpha = foreground.getchannel("A")
    if not (visible := alpha.getbbox()):
        raise ValueError("No visible jewelry could be isolated. Upload a closer photo or a transparent PNG.")
    product = ImageOps.contain(foreground.crop(visible), (1760, 1760), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (2048, 2048), "white")
    canvas.paste(product, ((2048 - product.width) // 2, (2048 - product.height) // 2), product.getchannel("A"))
    return canvas
