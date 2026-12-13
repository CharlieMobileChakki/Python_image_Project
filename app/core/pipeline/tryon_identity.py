"""Prepare portrait reference pixels with head, neck and shoulder context."""

from PIL import Image


def portrait_context_crop(
    image: Image.Image, face_box: tuple[int, int, int, int], *, includes_hair: bool = False,
) -> Image.Image | None:
    """Give a distant head more detail while retaining the adjacent anatomy and lighting."""
    left, top, right, bottom = face_box
    width, height = right - left, bottom - top
    if min(width, height) < 32:
        return None
    crop_box = (
        max(0, left - round(width * 0.67)),
        max(0, top - round(height * (0.12 if includes_hair else 0.48))),
        min(image.width, right + round(width * 0.67)),
        min(image.height, bottom + round(height * 0.52)),
    )
    x1, y1, x2, y2 = crop_box
    if y2 - bottom < height * 0.18 or (x2 - x1) * (y2 - y1) >= image.width * image.height * 0.8:
        return None
    return image.crop(crop_box)
