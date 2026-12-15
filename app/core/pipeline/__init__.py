"""Pipeline package: End-to-end direct 2048x2048 studio generation."""
from __future__ import annotations

from app.core.image_processing import image_to_base64_data_uri
from app.config import OUTPUT_DIR
from app.core.studio.pipeline import (
    execute_jewelry_studio_pipeline,
    execute_studio_generation,
    process_garment_pipeline,
)
from app.core.tryon.pipeline import process_virtual_tryon_pipeline

__all__ = [
    "OUTPUT_DIR",
    "image_to_base64_data_uri",
    "execute_jewelry_studio_pipeline",
    "execute_studio_generation",
    "process_garment_pipeline",
    "process_virtual_tryon_pipeline",
]

# Keep historical imports bound to the same module objects.
import sys as _sys

from app.core.studio import pipeline as studio_pipeline
from app.core.tryon import pipeline as virtual_tryon
from app.core.tryon import identity as tryon_identity
from app.core.tryon import quality as tryon_quality
from app import config as pipeline_config

_sys.modules[__name__ + ".studio_pipeline"] = studio_pipeline
_sys.modules[__name__ + ".virtual_tryon"] = virtual_tryon
_sys.modules[__name__ + ".tryon_identity"] = tryon_identity
_sys.modules[__name__ + ".tryon_quality"] = tryon_quality
_sys.modules[__name__ + ".pipeline_config"] = pipeline_config
