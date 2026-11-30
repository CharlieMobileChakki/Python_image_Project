"""Validated Pydantic schema for structured garment attribute extraction and reconstruction.

Ensures forensic-grade attribute capture:
- Structural neckline, collarless vs collar, front slit
- Multi-region embroidery (neckline, body motifs, bottom border, side slits, sleeves)
- Gender category (female, male, unisex, unknown) based on structural cut
- Colour palette (primary, secondary, accents)
- Silhouette, waist fitting, hemline, side slits
- Visible vs occluded regions and unknown attributes
"""
from __future__ import annotations

from typing import Any
from pydantic import BaseModel, Field


class ColourPalette(BaseModel):
    """Detailed colour extraction for garment base, accents and embroidery."""
    primary_color: str = Field(..., description="Main base fabric color and exact tone, e.g. 'deep pitch black'")
    primary_color_hex: str | None = Field(default=None, description="Estimated hex color code if identifiable")
    secondary_colors: list[str] = Field(default_factory=list, description="Secondary panel or major pattern colors")
    accent_colors: list[str] = Field(default_factory=list, description="Embroidery thread colors, piping, or trim colors")
    color_distribution: str = Field(
        default="solid base with contrast accents",
        description="How colors are distributed across the garment"
    )


class NecklineConstruction(BaseModel):
    """Forensic construction details of neckline, collar, and front slit opening."""
    shape: str = Field(
        default="round",
        description="Exact neckline shape: round_neck_with_slit, round, v_neck, boat_neck, sweetheart, scoop, mandarin_stand, pointed_collar, notch_lapel, etc."
    )
    has_collar: bool = Field(
        default=False,
        description="True ONLY if an elevated, stand, or folded collar exists. False for flat collarless necklines."
    )
    slit_opening: str = Field(
        default="none",
        description="Front throat opening: front_vertical_slit, keyhole, button_tab, deep_slit, none"
    )
    collar_style: str | None = Field(
        default=None,
        description="Specific collar name if has_collar is True (e.g. pointed fold-over work collar, notch lapel). Must be None or 'collarless' if has_collar is False."
    )
    closure_type: str = Field(
        default="pullover",
        description="Front closure: pullover, buttons, zipper, snaps, hooks, open_front"
    )
    button_arrangement: str | None = Field(
        default=None,
        description="Description of buttons if present, or None"
    )


class SleeveConstruction(BaseModel):
    """Sleeve cut, length, decorations, and cuff finish."""
    length: str = Field(
        default="full_length",
        description="full_length, three_quarter, elbow_length, short, cap_sleeves, sleeveless"
    )
    shape: str = Field(
        default="straight_fitted",
        description="straight_fitted, bell_sleeve, flared, bishop, raglan, standard"
    )
    cuff_design: str = Field(
        default="clean hem",
        description="Cuff border, embroidery band, buttoned cuff, ribbed trim, or plain hem"
    )
    left_sleeve_decorations: str = Field(
        default="plain",
        description="Decorations on image-left sleeve (wearer's right)"
    )
    right_sleeve_decorations: str = Field(
        default="plain",
        description="Decorations on image-right sleeve (wearer's left)"
    )


class SilhouetteConstruction(BaseModel):
    """Body silhouette, waist shaping, length, and slit architecture."""
    gender_category: str = Field(
        default="unisex",
        description="female, male, unisex, unknown - derived from structural cut, tailored lines, and proportions"
    )
    silhouette_type: str = Field(
        default="straight",
        description="a_line, flared, anarkali, straight, tailored, boxy, fitted, relaxed"
    )
    waist_fitting: str = Field(
        default="straight",
        description="subtle_waist_taper, fitted_waist, flared_waist, straight, relaxed"
    )
    garment_length: str = Field(
        default="standard",
        description="knee_length, calf_length, ankle_length, hip_length, waist_length, cropped"
    )
    hem_shape: str = Field(
        default="straight_horizontal",
        description="straight_horizontal, curved, flared_sweep, asymmetric, high_low"
    )
    side_slits: str = Field(
        default="none",
        description="high_side_slits, standard_side_slits, curved_side_vents, no_slits"
    )


class EmbroideryRegions(BaseModel):
    """Zone-by-zone breakdown of embroidery and surface embellishments."""
    neckline_yoke: str | None = Field(
        default=None,
        description="Embroidery surrounding neckline, throat notch, or front yoke panel"
    )
    body_motifs: str | None = Field(
        default=None,
        description="Scattered floral bootis, sprigs, or small repeated motifs across chest and torso"
    )
    bottom_border: str | None = Field(
        default=None,
        description="Heavy embroidery, lace, cutwork, or decorative border at bottom hemline"
    )
    side_slits: str | None = Field(
        default=None,
        description="Embroidery running along side slits / chaak / daaman"
    )
    sleeves_cuffs: str | None = Field(
        default=None,
        description="Embroidery motifs on sleeves and cuff borders"
    )


class PatternAndEmbroideryDetails(BaseModel):
    """High-precision textile pattern and embroidery specifications."""
    has_embroidery: bool = Field(
        default=False,
        description="True if hand/machine threadwork, zari, sequins, mirror work or lace exists"
    )
    embroidery_technique: str = Field(
        default="none",
        description="threadwork, zari, resham, chikankari, sequins, cutwork, mirror_work, none"
    )
    embroidery_colors: list[str] = Field(
        default_factory=list,
        description="Thread/wire colors used in embroidery (e.g. ['antique gold', 'coral pink', 'sage green'])"
    )
    embroidery_density: str = Field(
        default="none",
        description="heavy, medium, subtle, sparse, none"
    )
    motif_type: str = Field(
        default="none",
        description="floral_motifs, vines, paisley, geometric, abstract, none"
    )
    regions: EmbroideryRegions = Field(default_factory=EmbroideryRegions)
    print_type: str = Field(
        default="solid_plain",
        description="solid_plain, floral_print, block_print, geometric_print, stripes, checks"
    )
    border_thickness: str | None = Field(
        default=None,
        description="Description of hem/cuff border width and structure (e.g. 'approx 3-inch wide dense floral border')"
    )


class GarmentAnalysisSchema(BaseModel):
    """Forensic structured analysis schema for an individual extracted garment item."""
    source_image_id: str = Field(default="source_image")
    garment_id: str = Field(default="garment_001")
    category: str = Field(..., description="upper_clothes, pants, dress, saree, lehenga, dupatta, skirt, tie, etc.")
    subcategory: str = Field(default="apparel", description="kurta_kurti, anarkali, trousers, work_jacket, suit_blazer, churidar, etc.")
    classification_confidence: float = Field(default=0.95, ge=0.0, le=1.0)
    gender_category: str = Field(default="unisex", description="female, male, unisex, unknown")
    recognized_label: str = Field(..., description="Clear descriptive human-readable label")
    box_2d: list[int | float] | None = Field(default=None, description="Normalized [ymin, xmin, ymax, xmax] 0-1000 scale")

    # Materials and Colors
    fabric_texture: str = Field(default="woven textile with matte hand")
    surface_finish: str = Field(default="matte natural finish")
    colour_palette: ColourPalette

    # Anatomy & Construction
    neckline: NecklineConstruction
    sleeves: SleeveConstruction
    silhouette: SilhouetteConstruction
    pattern_and_embroidery: PatternAndEmbroideryDetails

    # Distinctive details and asymmetry
    distinctive_details: dict[str, Any] = Field(default_factory=dict)
    asymmetric_features: list[str] = Field(default_factory=list)

    # Reality audit
    visible_regions: list[str] = Field(default_factory=list)
    occluded_regions: list[str] = Field(default_factory=list)
    unknown_attributes: list[str] = Field(default_factory=list)

    # Multi-piece ensemble tracking
    is_part_of_ensemble: bool = Field(default=False)
    ensemble_role: str | None = Field(default=None, description="kurta_top, trousers_bottom, dupatta_drape, suit_jacket, shirt, tie")
    matching_set_id: str | None = Field(default=None)

    # Descriptions & Prompts
    garment_description: str = Field(..., description="Forensic natural-language description")
    constructed_prompt: str | None = Field(default=None, description="Final diffusion generation prompt")
    negative_constraints: str | None = Field(default=None, description="Strict negative constraint string")
