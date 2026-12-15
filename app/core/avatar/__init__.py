"""AI Stylized Avatar Profile Picture Generator package."""
from __future__ import annotations

from app.core.avatar.cropper import (
    crop_bust_up_portrait,
    detect_face_bbox_yunet,
)
from app.core.avatar.pipeline import process_avatar_pipeline
from app.core.avatar.stylist import (
    analyze_avatar_identity,
    resolve_halo_and_doodle,
    HALO_PALETTE,
    DOODLE_STYLES,
)

__all__ = [
    "DOODLE_STYLES",
    "HALO_PALETTE",
    "analyze_avatar_identity",
    "crop_bust_up_portrait",
    "detect_face_bbox_yunet",
    "process_avatar_pipeline",
    "resolve_halo_and_doodle",
]

# Keep historical imports bound to the same module objects.
import sys as _sys

from app.core.avatar import cropper as avatar_cropper
from app.core.avatar import pipeline as avatar_pipeline
from app.core.avatar import stylist as avatar_stylist

_sys.modules[__name__ + ".avatar_cropper"] = avatar_cropper
_sys.modules[__name__ + ".avatar_pipeline"] = avatar_pipeline
_sys.modules[__name__ + ".avatar_stylist"] = avatar_stylist
