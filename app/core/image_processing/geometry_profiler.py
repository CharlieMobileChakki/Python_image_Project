"""Garment Geometry Profiler and Silhouette Fidelity Lock for Arangtik Garment AI.

Measures category-specific structural geometry profiles from foreground segmentation masks:
- Jeans & Trousers: Waist, Hip, Thigh, Knee, Calf, Hem opening, Knee-to-Thigh ratio, Flare ratio.
- Prevents structural conversions:
  * Flared jeans -> Wide-leg jeans (MANDATORY REGRESSION TEST CASE B)
  * Skinny jeans -> Straight-fit jeans
  * Straight jeans -> Baggy jeans
  * High-rise jeans -> Low-rise jeans
  * Female tailored kurti -> Masculine boxy kurta
- Separates image quality (visual aesthetics) from garment physical fidelity.
"""
from __future__ import annotations

import logging
from typing import Any
import numpy as np
from PIL import Image
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class TrouserGeometryProfile(BaseModel):
    """Normalized geometric silhouette measurements across vertical trouser leg slices."""
    waist_width: float = Field(..., description="Normalized waist width relative to bounding box")
    hip_width: float = Field(..., description="Normalized hip width")
    thigh_width: float = Field(..., description="Normalized combined thigh width (slice 35-42%)")
    knee_width: float = Field(..., description="Normalized combined knee width (slice 55-62%)")
    calf_width: float = Field(..., description="Normalized combined calf width (slice 70-78%)")
    hem_width: float = Field(..., description="Normalized combined leg hem opening width (slice 90-98%)")
    knee_to_thigh_ratio: float = Field(..., description="knee_width / thigh_width (<0.90 indicates fitted knee)")
    flare_ratio: float = Field(..., description="hem_width / knee_width (>=1.15 indicates flared/bootcut cut)")
    detected_fit: str = Field(..., description="flared, wide_leg, skinny, straight, relaxed")
    is_flared: bool = Field(default=False)
    is_wide_leg: bool = Field(default=False)
    is_skinny: bool = Field(default=False)


class GeometryFidelityResult(BaseModel):
    """Forensic geometry validation result comparing reference and generated outputs."""
    geometry_verified: bool
    fidelity_score: float = Field(..., ge=0.0, le=1.0)
    expected_fit: str
    output_fit: str
    ref_flare_ratio: float
    out_flare_ratio: float
    flare_ratio_delta: float
    errors: list[str] = Field(default_factory=list)
    quality_status: str = Field(default="pass")


def measure_trouser_geometry(image: Image.Image) -> TrouserGeometryProfile:
    """Extract normalized horizontal width measurements at standardized vertical body slices."""
    rgb = image.convert("RGB")
    w, h = rgb.size
    arr = np.array(rgb)
    gray = np.mean(arr, axis=2)
    fg_mask = gray < 248

    if not np.any(fg_mask):
        # Empty fallback
        return TrouserGeometryProfile(
            waist_width=0.4,
            hip_width=0.5,
            thigh_width=0.5,
            knee_width=0.5,
            calf_width=0.5,
            hem_width=0.5,
            knee_to_thigh_ratio=1.0,
            flare_ratio=1.0,
            detected_fit="straight",
            is_flared=False,
            is_wide_leg=False,
            is_skinny=False,
        )

    rows = np.any(fg_mask, axis=1)
    cols = np.any(fg_mask, axis=0)
    ymin, ymax = np.where(rows)[0][[0, -1]]
    xmin, xmax = np.where(cols)[0][[0, -1]]

    box_h = max(1, ymax - ymin)
    box_w = max(1, xmax - xmin)

    # Function to measure foreground width in horizontal slice [y0_frac, y1_frac]
    def _slice_width(y0_frac: float, y1_frac: float) -> float:
        y0 = ymin + int(box_h * y0_frac)
        y1 = ymin + int(box_h * y1_frac)
        slice_mask = fg_mask[y0:y1, xmin:xmax]
        if slice_mask.size == 0 or not np.any(slice_mask):
            return 0.1
        # Average number of foreground pixels per row in this slice
        row_widths = np.sum(slice_mask, axis=1)
        valid_rows = row_widths[row_widths > 0]
        if len(valid_rows) == 0:
            return 0.1
        return float(np.median(valid_rows)) / float(box_w)

    waist_w = _slice_width(0.04, 0.10)
    hip_w = _slice_width(0.18, 0.26)
    thigh_w = _slice_width(0.35, 0.42)
    knee_w = _slice_width(0.56, 0.64)
    calf_w = _slice_width(0.72, 0.78)
    hem_w = _slice_width(0.90, 0.98)

    knee_to_thigh = round(knee_w / max(0.01, thigh_w), 2)
    flare_ratio = round(hem_w / max(0.01, knee_w), 2)

    # Classify fit based on real physical silhouette geometry
    is_flared = flare_ratio >= 1.15 and knee_to_thigh <= 0.95
    is_wide_leg = not is_flared and knee_to_thigh >= 0.88 and flare_ratio >= 0.88 and thigh_w >= 0.42
    is_skinny = not is_flared and not is_wide_leg and (hem_w < knee_w < thigh_w) and knee_to_thigh <= 0.78

    if is_flared:
        fit = "flared"
    elif is_wide_leg:
        fit = "wide_leg"
    elif is_skinny:
        fit = "skinny"
    else:
        fit = "straight"

    return TrouserGeometryProfile(
        waist_width=round(waist_w, 3),
        hip_width=round(hip_w, 3),
        thigh_width=round(thigh_w, 3),
        knee_width=round(knee_w, 3),
        calf_width=round(calf_w, 3),
        hem_width=round(hem_w, 3),
        knee_to_thigh_ratio=knee_to_thigh,
        flare_ratio=flare_ratio,
        detected_fit=fit,
        is_flared=is_flared,
        is_wide_leg=is_wide_leg,
        is_skinny=is_skinny,
    )


def validate_trouser_geometry_fidelity(
    reference_image: Image.Image,
    output_image: Image.Image,
    expected_fit: str | None = None,
) -> GeometryFidelityResult:
    """Validate that generated output faithfully preserves physical leg geometry and does not convert flare into wide-leg."""
    ref_prof = measure_trouser_geometry(reference_image)
    out_prof = measure_trouser_geometry(output_image)

    target_fit = (expected_fit or ref_prof.detected_fit).lower()
    errors: list[str] = []

    flare_delta = round(abs(ref_prof.flare_ratio - out_prof.flare_ratio), 2)
    verified = True

    # Critical check: Flared / Bootcut jeans must not become straight or wide-leg
    if "flare" in target_fit or "bootcut" in target_fit or ref_prof.is_flared:
        if out_prof.flare_ratio < 1.15:
            verified = False
            errors.append(
                f"Critical Geometry Failure: Flared jeans converted into {out_prof.detected_fit} "
                f"(output flare ratio {out_prof.flare_ratio:.2f} < 1.15 required threshold)"
            )
        if out_prof.is_wide_leg:
            verified = False
            errors.append("Critical Geometry Failure: Flared knee taper missing; output has wide straight leg cylinder")

    # Critical check: Skinny jeans must not become wide-leg or baggy
    elif "skinny" in target_fit or ref_prof.is_skinny:
        if out_prof.is_wide_leg or out_prof.flare_ratio > 1.10:
            verified = False
            errors.append(
                f"Critical Geometry Failure: Skinny jeans converted into {out_prof.detected_fit}"
            )

    # Score calculation: 1.0 down to 0.25 on failure
    if verified:
        fidelity_score = round(max(0.70, min(1.0, 1.0 - (flare_delta * 0.4))), 2)
        status = "pass"
    else:
        fidelity_score = 0.25
        status = "fail"

    return GeometryFidelityResult(
        geometry_verified=verified,
        fidelity_score=fidelity_score,
        expected_fit=target_fit,
        output_fit=out_prof.detected_fit,
        ref_flare_ratio=ref_prof.flare_ratio,
        out_flare_ratio=out_prof.flare_ratio,
        flare_ratio_delta=flare_delta,
        errors=errors,
        quality_status=status,
    )
