"""Image loading and format validation utilities."""
from __future__ import annotations

from io import BytesIO
from PIL import Image, ImageCms, ImageOps


def load_image_bytes(
    image_bytes: bytes, *, normalize_color: bool = False, preserve_transparency: bool = False,
) -> Image.Image:
    """Load raw image bytes, apply EXIF orientation transpose, and convert to RGB.

    Raises:
        ValueError: If image bytes cannot be decoded or format is invalid.
    """
    try:
        with Image.open(BytesIO(image_bytes)) as raw_image:
            image = ImageOps.exif_transpose(raw_image)
            has_alpha = "A" in image.getbands() or "transparency" in image.info
            if not normalize_color:
                return image.convert("RGBA" if has_alpha and preserve_transparency else "RGB")

            alpha = image.convert("RGBA").getchannel("A") if has_alpha else None
            rgb = image.convert("RGB")
            if profile := image.info.get("icc_profile"):
                profile_image = image if image.mode in ("CMYK", "L") else rgb
                try:
                    rgb = ImageCms.profileToProfile(
                        profile_image, BytesIO(profile), ImageCms.createProfile("sRGB"), outputMode="RGB"
                    )
                except (ImageCms.PyCMSError, OSError, ValueError):
                    # Some phones and editors embed incomplete profiles.
                    rgb.info.pop("icc_profile", None)
            if alpha is not None:
                if preserve_transparency:
                    rgb.putalpha(alpha)
                    return rgb
                canvas = Image.new("RGB", rgb.size, "white")
                canvas.paste(rgb, mask=alpha)
                rgb = canvas
            return rgb
    except Exception as exc:
        raise ValueError("Invalid or corrupted image format. Please upload a valid JPG, PNG, or WEBP.") from exc

