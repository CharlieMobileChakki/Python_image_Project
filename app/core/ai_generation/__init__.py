"""AI generation package: ChatGPT Vision prompt generation + try-on stylist."""
from __future__ import annotations

from app.core.ai_generation.prompt_generator import (
    COMMON_STUDIO_RULES,
    analyze_garment_and_build_prompts,
    analyze_jewelry_and_build_prompts,
    is_jewelry_domain,
)
from app.core.ai_generation.tryon_stylist import (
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

