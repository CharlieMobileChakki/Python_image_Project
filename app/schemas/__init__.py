"""Centralized Pydantic schemas package for Arangtik Garment AI."""
from app.schemas.avatar_schemas import (
    AvatarGenerationResponse,
    AvatarIdentityFeatures,
)
from app.schemas.garment_analysis import (
    ColourPalette,
    EmbroideryRegions,
    GarmentAnalysisSchema,
    NecklineConstruction,
    PatternAndEmbroideryDetails,
    SilhouetteConstruction,
    SleeveConstruction,
)
from app.schemas.pipeline_schemas import (
    DownstreamPackageRequest,
    DownstreamPackageResponse,
    GarmentItem,
    HealthResponse,
    ProcessGarmentResponse,
    TryOnCombination,
    TryOnSelectedItem,
    VirtualTryOnResponse,
)

__all__ = [
    "AvatarGenerationResponse",
    "AvatarIdentityFeatures",
    "ColourPalette",
    "DownstreamPackageRequest",
    "DownstreamPackageResponse",
    "EmbroideryRegions",
    "GarmentAnalysisSchema",
    "GarmentItem",
    "HealthResponse",
    "NecklineConstruction",
    "PatternAndEmbroideryDetails",
    "ProcessGarmentResponse",
    "SilhouetteConstruction",
    "SleeveConstruction",
    "TryOnCombination",
    "TryOnSelectedItem",
    "VirtualTryOnResponse",
]
