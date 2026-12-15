"""ChatGPT Vision prompt generator for Flow B (Model-Worn Garment Extraction).

Analyzes a model-worn photograph via OpenAI Vision (gpt-4o-mini by default) and builds
forensic-grade, textile-accurate descriptions combined with fixed 3D ghost-mannequin studio
rules for the Qwen-Image-2.1-Turbo GPU worker.
"""
from __future__ import annotations

import base64
import io
import json
import logging
import os
import re
from typing import Any

import httpx
from PIL import Image

from app.core.image_processing.image_utils import reference_box_pixels
from app.core.image_processing.jewelry_display import JewelryCutoutError, find_nested_jewelry_cutout

logger = logging.getLogger(__name__)

# Preserve existing imports and provider overrides at the package boundary.
from .common import (
    APPAREL_ONLY_CATEGORIES,
    _encode_image_for_vision,
    _compare_product_images,
    _jewelry_prompt_model,
)
from .jewelry import (
    JEWELRY_KINDS,
    SYSTEM_JEWELRY_VISION_PROMPT,
    JEWELRY_PRODUCT_INVENTORY_PROMPT,
    is_jewelry_domain,
    _RIGID_WRIST_PIECE,
    _jewelry_kind,
    _jewelry_kinds,
    _JEWELRY_STANDS,
    SOURCE_POSE_JEWELRY_STANDS,
    jewelry_stand_for_product,
    _jewelry_product_types,
    _is_mixed_jewelry_product,
    _needs_jewelry_split,
    _has_repeated_jewelry_products,
    _build_final_jewelry_prompt,
    jewelry_design_evidence,
    _jewelry_vision,
    _finalize_jewelry_plan,
    review_jewelry_fidelity,
    analyze_jewelry_views,
    analyze_jewelry_and_build_prompts,
)
from .clothing import (
    OUTERWEAR_STUDIO_RULES,
    WORK_JACKET_STUDIO_RULES,
    TIE_STUDIO_RULES,
    UPPER_STUDIO_RULES,
    LOWER_STUDIO_RULES,
    FULL_OUTFIT_STUDIO_RULES,
    DRESS_AND_GOWN_STUDIO_RULES,
    DUPATTA_STUDIO_RULES,
    ETHNIC_BOTTOM_STUDIO_RULES,
    ETHNIC_KURTA_STUDIO_RULES,
    COMMON_STUDIO_RULES,
    CLOTH_VISION_SCOPE,
    SYSTEM_VISION_PROMPT,
    _build_final_prompt,
    _fallback_garment_plan,
    _consolidate_single_outfit_with_dupatta,
    _overlapping_garment_boxes,
    analyze_garment_and_build_prompts,
    review_cloth_fidelity,
)
