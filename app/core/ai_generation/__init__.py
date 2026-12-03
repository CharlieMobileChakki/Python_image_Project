"""AI generation package: ChatGPT Vision prompt generation + Provider-Agnostic Remote Qwen GPU client."""
from __future__ import annotations

from app.core.ai_generation.prompt_generator import (
    COMMON_STUDIO_RULES,
    analyze_garment_and_build_prompts,
    analyze_jewelry_and_build_prompts,
    is_jewelry_domain,
)
from app.core.ai_generation.qwen_client import (
    check_gpu_worker_health,
    generate_garment_via_gpu,
    get_worker_capacity,
    is_gpu_worker_configured,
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
    "check_gpu_worker_health",
    "generate_garment_via_gpu",
    "get_worker_capacity",
    "is_gpu_worker_configured",
    "is_jewelry_domain",
]

