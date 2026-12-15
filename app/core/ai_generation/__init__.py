"""AI generation package: ChatGPT Vision prompt generation + try-on stylist."""
from __future__ import annotations

from app.core.studio.prompts import (
    COMMON_STUDIO_RULES,
    analyze_garment_and_build_prompts,
    analyze_jewelry_and_build_prompts,
    is_jewelry_domain,
)
from app.core.tryon.stylist import (
    analyze_wardrobe_and_plan_tryon,
    build_qwen_tryon_prompt,
)

__all__ = [
    "COMMON_STUDIO_RULES",
    "analyze_garment_and_build_prompts",
    "analyze_jewelry_and_build_prompts",
    "analyze_wardrobe_and_plan_tryon",
    "build_qwen_tryon_prompt",
    "is_jewelry_domain",
]


# Keep historical imports bound to the same module objects.
import sys as _sys

from app.core.tryon import stylist as tryon_stylist
from app.core.tryon import metrics as tryon_metrics
from app.core.tryon import pose_references as tryon_pose_references
from app.core.tryon import accessories as tryon_accessories
from app.core.studio import prompts as prompt_generator
from app.integrations.flux1 import client as flux1_client
from app.integrations.flux1 import models as flux1_models
from app.integrations.flux1 import reference_urls as flux1_reference_urls

_sys.modules[__name__ + ".tryon_stylist"] = tryon_stylist
_sys.modules[__name__ + ".tryon_metrics"] = tryon_metrics
_sys.modules[__name__ + ".tryon_pose_references"] = tryon_pose_references
_sys.modules[__name__ + ".tryon_accessories"] = tryon_accessories
_sys.modules[__name__ + ".prompt_generator"] = prompt_generator
_sys.modules[__name__ + ".flux1_client"] = flux1_client
_sys.modules[__name__ + ".flux1_models"] = flux1_models
_sys.modules[__name__ + ".flux1_reference_urls"] = flux1_reference_urls
