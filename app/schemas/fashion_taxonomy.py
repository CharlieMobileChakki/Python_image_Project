"""Extensible Hierarchical Fashion Taxonomy for Arangtik Garment AI.

Taxonomy structure:
Gender Category -> Main Category -> Subcategory -> Style -> Construction Attributes.

Supports:
- Female Ethnic Wear (Saree, Blouse, Straight Kurti, Anarkali, Salwar Suit, etc.)
- Female Western Wear (Maxi Dress, Bodycon, Wrap Dress, Jumpsuit, etc.)
- Tops (Basic Tee, Fitted, Oversized, Crop Top, Peplum, Off-Shoulder, Shirts, Tunics)
- Jeans & Bottom Wear (Flared, Wide-Leg, Skinny, Straight, Bootcut, Cargo, Chinos, Churidar, etc.)
- Male Garments (Formal Shirt, Oxford, Polo, Kurta, Kurta Pajama, Sherwani, Nehru Jacket, Suits)
- Outerwear & Winter Wear (Hoodie, Sweatshirt, Blazer, Denim Jacket, Bomber, Trench Coat)
"""
from __future__ import annotations

from enum import Enum
import re
from typing import Any
from pydantic import BaseModel, Field


class GenderCategory(str, Enum):
    FEMALE = "female"
    MALE = "male"
    UNISEX = "unisex"
    UNKNOWN = "unknown"


class MainCategory(str, Enum):
    ETHNIC_WEAR = "ethnic_wear"
    WESTERN_WEAR = "western_wear"
    TOPS = "tops"
    BOTTOM_WEAR = "bottom_wear"
    OUTERWEAR = "outerwear"
    ACCESSORIES = "accessories"
    JEWELRY = "jewelry"


class WaistRise(str, Enum):
    HIGH_RISE = "high_rise"
    MID_RISE = "mid_rise"
    LOW_RISE = "low_rise"
    UNKNOWN = "unknown"


class GarmentLength(str, Enum):
    CROPPED = "cropped"
    WAIST_LENGTH = "waist_length"
    HIP_LENGTH = "hip_length"
    KNEE_LENGTH = "knee_length"
    CALF_LENGTH = "calf_length"
    ANKLE_LENGTH = "ankle_length"
    FLOOR_LENGTH = "floor_length"
    FULL_LENGTH = "full_length"
    UNKNOWN = "unknown"


class FabricType(str, Enum):
    COTTON = "cotton"
    DENIM = "denim"
    LINEN = "linen"
    SILK = "silk"
    SATIN = "satin"
    CHIFFON = "chiffon"
    GEORGETTE = "georgette"
    VELVET = "velvet"
    WOOL = "wool"
    KNIT = "knit"
    JERSEY = "jersey"
    RAYON = "rayon"
    POLYESTER = "polyester"
    CREPE = "crepe"
    ORGANZA = "organza"
    NET = "net"
    BROCADE = "brocade"
    LEATHER = "leather"
    CORDUROY = "corduroy"
    BLENDED = "blended"
    UNKNOWN = "unknown"


class PatternType(str, Enum):
    SOLID = "solid"
    FLORAL = "floral"
    STRIPED = "striped"
    CHECKED = "checked"
    PLAID = "plaid"
    GEOMETRIC = "geometric"
    POLKA_DOT = "polka_dot"
    PAISLEY = "paisley"
    ABSTRACT = "abstract"
    ANIMAL_PRINT = "animal_print"
    GRAPHIC_PRINT = "graphic_print"
    COLOUR_BLOCK = "colour_block"
    TIE_DYE = "tie_dye"
    BANDHANI = "bandhani"
    IKAT = "ikat"
    BLOCK_PRINT = "block_print"
    EMBROIDERY = "embroidery"
    ZARI = "zari"
    SEQUIN = "sequin"
    MIRROR_WORK = "mirror_work"
    CHIKANKARI = "chikankari"
    BROCADE_WEAVE = "brocade_weave"


class PatternRegion(BaseModel):
    """Specific localized pattern/embroidery region within a garment."""
    region_name: str = Field(..., description="neckline, body, bottom_hem, side_slits, cuffs, border, pallu, yoke")
    pattern_type: PatternType = Field(default=PatternType.SOLID)
    primary_color: str = Field(default="base")
    secondary_colors: list[str] = Field(default_factory=list)
    motif_shape: str | None = Field(default=None, description="e.g. floral vine, geometric grid, small bootis")
    motif_density: str | None = Field(default="medium", description="sparse, medium, dense, heavy")
    motif_spacing: str | None = Field(default=None, description="spacing between repeated motifs")
    border_thickness: str | None = Field(default=None, description="e.g. approx 3-4 inches wide")
    orientation: str | None = Field(default="vertical", description="vertical, horizontal, diagonal, scattered")
    confidence: float = Field(default=0.95, ge=0.0, le=1.0)


class FabricIntelligence(BaseModel):
    """Visual fabric inference separated strictly from verified composition."""
    estimated_fabric: FabricType = Field(default=FabricType.UNKNOWN)
    surface_texture: str = Field(default="standard woven textile")
    visible_weave: str = Field(default="plain weave")
    shine: str = Field(default="matte", description="matte, subtle sheen, satin gloss, metallic luster")
    transparency: str = Field(default="opaque", description="opaque, semi_sheer, sheer, translucent")
    apparent_thickness: str = Field(default="medium", description="fine, light, medium, heavy, structured")
    drape: str = Field(default="natural", description="fluid, stiff, cascading, structured")
    wrinkle_characteristics: str = Field(default="smooth")
    verified_composition: str | None = Field(default=None, description="Verified fiber content from label/OCR e.g. 98% Cotton 2% Elastane")
    verification_source: str = Field(default="visual_inference", description="visual_inference, label_ocr, user_confirmed")


class TaxonomyNode(BaseModel):
    """Full hierarchical taxonomy classification result for an extracted garment."""
    gender: GenderCategory = Field(default=GenderCategory.UNISEX)
    main_category: MainCategory = Field(default=MainCategory.WESTERN_WEAR)
    subcategory: str = Field(..., description="Standardized subcategory identifier")
    display_name: str = Field(..., description="Human-readable taxonomy label")
    style: str | None = Field(default=None, description="Specific stylistic cut e.g. flared, anarkali, wide_leg, crop")
    waist_rise: WaistRise = Field(default=WaistRise.UNKNOWN)
    length: GarmentLength = Field(default=GarmentLength.UNKNOWN)
    fabric: FabricIntelligence = Field(default_factory=FabricIntelligence)
    pattern_regions: list[PatternRegion] = Field(default_factory=list)
    attributes: dict[str, Any] = Field(default_factory=dict)


# Extended Fashion Subcategory Mapping Database
_TAXONOMY_RULES: list[dict[str, Any]] = [
    # Female Ethnic Wear
    {
        "patterns": ["saree", "sari"],
        "gender": GenderCategory.FEMALE,
        "main_cat": MainCategory.ETHNIC_WEAR,
        "subcat": "saree",
        "display": "Saree",
    },
    {
        "patterns": ["saree blouse", "choli blouse", "blouse"],
        "gender": GenderCategory.FEMALE,
        "main_cat": MainCategory.ETHNIC_WEAR,
        "subcat": "blouse",
        "display": "Ethnic Blouse",
    },
    {
        "patterns": ["anarkali"],
        "gender": GenderCategory.FEMALE,
        "main_cat": MainCategory.ETHNIC_WEAR,
        "subcat": "anarkali",
        "display": "Anarkali Kurti",
    },
    {
        "patterns": ["a-line kurti", "a line kurti"],
        "gender": GenderCategory.FEMALE,
        "main_cat": MainCategory.ETHNIC_WEAR,
        "subcat": "a_line_kurti",
        "display": "A-Line Kurti",
    },
    {
        "patterns": ["straight kurti", "kurti", "women's kurta", "female kurta"],
        "gender": GenderCategory.FEMALE,
        "main_cat": MainCategory.ETHNIC_WEAR,
        "subcat": "straight_kurti",
        "display": "Straight Kurti",
    },
    {
        "patterns": ["salwar suit", "punjabi suit", "churidar suit", "palazzo suit", "patiala suit"],
        "gender": GenderCategory.FEMALE,
        "main_cat": MainCategory.ETHNIC_WEAR,
        "subcat": "salwar_suit",
        "display": "Salwar Suit Set",
    },
    {
        "patterns": ["sharara", "gharara"],
        "gender": GenderCategory.FEMALE,
        "main_cat": MainCategory.ETHNIC_WEAR,
        "subcat": "sharara_set",
        "display": "Sharara Set",
    },
    {
        "patterns": ["lehenga", "lehenga choli", "ghagra"],
        "gender": GenderCategory.FEMALE,
        "main_cat": MainCategory.ETHNIC_WEAR,
        "subcat": "lehenga_choli",
        "display": "Lehenga Choli Set",
    },
    {
        "patterns": ["dupatta", "chunni", "stole", "shawl"],
        "gender": GenderCategory.FEMALE,
        "main_cat": MainCategory.ETHNIC_WEAR,
        "subcat": "dupatta",
        "display": "Dupatta",
    },

    # Jeans & Bottom Wear
    {
        "patterns": ["flared jeans", "flare jeans", "flared denim", "bell bottoms", "bootcut jeans"],
        "gender": GenderCategory.UNISEX,
        "main_cat": MainCategory.BOTTOM_WEAR,
        "subcat": "flared_jeans",
        "display": "Flared Denim Jeans",
        "style": "flared",
    },
    {
        "patterns": ["wide-leg jeans", "wide leg jeans", "wide leg denim", "baggy jeans", "skater jeans"],
        "gender": GenderCategory.UNISEX,
        "main_cat": MainCategory.BOTTOM_WEAR,
        "subcat": "wide_leg_jeans",
        "display": "Wide-Leg Jeans",
        "style": "wide_leg",
    },
    {
        "patterns": ["skinny jeans", "skinny fit jeans"],
        "gender": GenderCategory.UNISEX,
        "main_cat": MainCategory.BOTTOM_WEAR,
        "subcat": "skinny_jeans",
        "display": "Skinny Jeans",
        "style": "skinny",
    },
    {
        "patterns": ["straight fit jeans", "straight leg jeans", "straight jeans"],
        "gender": GenderCategory.UNISEX,
        "main_cat": MainCategory.BOTTOM_WEAR,
        "subcat": "straight_fit_jeans",
        "display": "Straight Fit Jeans",
        "style": "straight",
    },
    {
        "patterns": ["cargo jeans", "cargo pants", "carpenter jeans"],
        "gender": GenderCategory.UNISEX,
        "main_cat": MainCategory.BOTTOM_WEAR,
        "subcat": "cargo_pants",
        "display": "Cargo Utility Pants",
        "style": "cargo",
    },
    {
        "patterns": ["formal trousers", "suit trousers", "chinos", "dress pants"],
        "gender": GenderCategory.UNISEX,
        "main_cat": MainCategory.BOTTOM_WEAR,
        "subcat": "formal_trousers",
        "display": "Formal Trousers",
    },
    {
        "patterns": ["churidar", "salwar pants", "patiala salwar", "pyjama pants", "pajama pants"],
        "gender": GenderCategory.UNISEX,
        "main_cat": MainCategory.BOTTOM_WEAR,
        "subcat": "ethnic_trousers",
        "display": "Ethnic Trousers",
    },

    # Female Western Wear
    {
        "patterns": ["maxi dress"],
        "gender": GenderCategory.FEMALE,
        "main_cat": MainCategory.WESTERN_WEAR,
        "subcat": "maxi_dress",
        "display": "Maxi Dress",
        "length": GarmentLength.FLOOR_LENGTH,
    },
    {
        "patterns": ["bodycon dress"],
        "gender": GenderCategory.FEMALE,
        "main_cat": MainCategory.WESTERN_WEAR,
        "subcat": "bodycon_dress",
        "display": "Bodycon Dress",
    },
    {
        "patterns": ["wrap dress"],
        "gender": GenderCategory.FEMALE,
        "main_cat": MainCategory.WESTERN_WEAR,
        "subcat": "wrap_dress",
        "display": "Wrap Dress",
    },
    {
        "patterns": ["shirt dress"],
        "gender": GenderCategory.FEMALE,
        "main_cat": MainCategory.WESTERN_WEAR,
        "subcat": "shirt_dress",
        "display": "Shirt Dress",
    },
    {
        "patterns": ["jumpsuit", "playsuit", "romper"],
        "gender": GenderCategory.FEMALE,
        "main_cat": MainCategory.WESTERN_WEAR,
        "subcat": "jumpsuit",
        "display": "Jumpsuit",
    },
    {
        "patterns": ["co-ord", "coord set", "two-piece dress"],
        "gender": GenderCategory.FEMALE,
        "main_cat": MainCategory.WESTERN_WEAR,
        "subcat": "co_ord_set",
        "display": "Co-ord Set",
    },

    # Tops & Shirts
    {
        "patterns": ["crop top"],
        "gender": GenderCategory.FEMALE,
        "main_cat": MainCategory.TOPS,
        "subcat": "crop_top",
        "display": "Crop Top",
        "length": GarmentLength.CROPPED,
    },
    {
        "patterns": ["polo t-shirt", "polo shirt", "polo"],
        "gender": GenderCategory.UNISEX,
        "main_cat": MainCategory.TOPS,
        "subcat": "polo_t_shirt",
        "display": "Polo T-Shirt",
    },
    {
        "patterns": ["graphic t-shirt", "graphic tee"],
        "gender": GenderCategory.UNISEX,
        "main_cat": MainCategory.TOPS,
        "subcat": "graphic_t_shirt",
        "display": "Graphic T-Shirt",
    },
    {
        "patterns": ["oversized t-shirt", "oversized tee"],
        "gender": GenderCategory.UNISEX,
        "main_cat": MainCategory.TOPS,
        "subcat": "oversized_t_shirt",
        "display": "Oversized T-Shirt",
    },
    {
        "patterns": ["formal shirt", "oxford shirt", "button-down shirt", "dress shirt"],
        "gender": GenderCategory.UNISEX,
        "main_cat": MainCategory.TOPS,
        "subcat": "formal_shirt",
        "display": "Formal Button-Down Shirt",
    },
    {
        "patterns": ["casual shirt", "flannel shirt", "checked shirt", "printed shirt"],
        "gender": GenderCategory.UNISEX,
        "main_cat": MainCategory.TOPS,
        "subcat": "casual_shirt",
        "display": "Casual Shirt",
    },

    # Male Ethnic & Formal Wear
    {
        "patterns": ["men's kurta", "male kurta", "kurta pajama", "pathani suit"],
        "gender": GenderCategory.MALE,
        "main_cat": MainCategory.ETHNIC_WEAR,
        "subcat": "mens_kurta",
        "display": "Men's Kurta Pajama",
    },
    {
        "patterns": ["sherwani", "indo-western sherwani"],
        "gender": GenderCategory.MALE,
        "main_cat": MainCategory.ETHNIC_WEAR,
        "subcat": "sherwani",
        "display": "Sherwani",
    },
    {
        "patterns": ["nehru jacket", "modi jacket", "bandi"],
        "gender": GenderCategory.MALE,
        "main_cat": MainCategory.ETHNIC_WEAR,
        "subcat": "nehru_jacket",
        "display": "Nehru Jacket",
    },
    {
        "patterns": ["three-piece suit", "3-piece suit", "tuxedo", "two-piece suit"],
        "gender": GenderCategory.MALE,
        "main_cat": MainCategory.WESTERN_WEAR,
        "subcat": "mens_suit",
        "display": "Men's Tailored Suit",
    },

    # Outerwear & Winter Wear
    {
        "patterns": ["hoodie", "hooded sweatshirt"],
        "gender": GenderCategory.UNISEX,
        "main_cat": MainCategory.OUTERWEAR,
        "subcat": "hoodie",
        "display": "Hoodie",
    },
    {
        "patterns": ["sweatshirt", "crewneck sweatshirt"],
        "gender": GenderCategory.UNISEX,
        "main_cat": MainCategory.OUTERWEAR,
        "subcat": "sweatshirt",
        "display": "Sweatshirt",
    },
    {
        "patterns": ["blazer", "suit jacket"],
        "gender": GenderCategory.UNISEX,
        "main_cat": MainCategory.OUTERWEAR,
        "subcat": "blazer",
        "display": "Tailored Blazer",
    },
    {
        "patterns": ["denim jacket", "work jacket", "chore coat", "bomber jacket"],
        "gender": GenderCategory.UNISEX,
        "main_cat": MainCategory.OUTERWEAR,
        "subcat": "casual_jacket",
        "display": "Casual Jacket",
    },
    {
        "patterns": ["trench coat", "overcoat", "puffer jacket", "leather jacket"],
        "gender": GenderCategory.UNISEX,
        "main_cat": MainCategory.OUTERWEAR,
        "subcat": "heavy_outerwear",
        "display": "Outerwear Coat",
    },
]


def resolve_fashion_taxonomy(
    category: str | None,
    label: str | None = None,
    description: str | None = None,
    gender_hint: str | None = None,
) -> TaxonomyNode:
    """Resolve category and textual cues into an extensible hierarchical taxonomy node."""
    combined = f"{category or ''} {label or ''} {description or ''}".lower()

    # Determine gender category safely
    if gender_hint and gender_hint.lower() in ("female", "male", "unisex"):
        resolved_gender = GenderCategory(gender_hint.lower())
    elif any(k in combined for k in ("women's", "female", "womens", "lady", "girl", "kurti", "anarkali", "saree", "lehenga", "blouse")):
        resolved_gender = GenderCategory.FEMALE
    elif any(k in combined for k in ("men's", "male", "mens", "boy", "sherwani", "pathani", "nehru jacket")):
        resolved_gender = GenderCategory.MALE
    else:
        resolved_gender = GenderCategory.UNISEX

    # Match against rule database
    matched_rule = None
    for rule in _TAXONOMY_RULES:
        if any(pat in combined for pat in rule["patterns"]):
            matched_rule = rule
            break

    # Determine rise and length if bottom wear
    waist_rise = WaistRise.UNKNOWN
    if "high-waist" in combined or "high waist" in combined or "high rise" in combined or "high-rise" in combined:
        waist_rise = WaistRise.HIGH_RISE
    elif "low-waist" in combined or "low waist" in combined or "low rise" in combined or "low-rise" in combined:
        waist_rise = WaistRise.LOW_RISE
    elif "mid-waist" in combined or "mid waist" in combined or "mid rise" in combined or "mid-rise" in combined:
        waist_rise = WaistRise.MID_RISE

    length = GarmentLength.UNKNOWN
    if "cropped" in combined:
        length = GarmentLength.CROPPED
    elif "ankle length" in combined or "ankle-length" in combined:
        length = GarmentLength.ANKLE_LENGTH
    elif "knee length" in combined or "knee-length" in combined:
        length = GarmentLength.KNEE_LENGTH
    elif "floor length" in combined or "floor-length" in combined:
        length = GarmentLength.FLOOR_LENGTH
    elif "full length" in combined or "full-length" in combined:
        length = GarmentLength.FULL_LENGTH

    # Fabric inference
    fab_type = FabricType.UNKNOWN
    for f in FabricType:
        if f.value != "unknown" and f.value in combined:
            fab_type = f
            break

    # Pattern regions extraction
    pattern_regions: list[PatternRegion] = []
    if "embroider" in combined or "zari" in combined or "threadwork" in combined:
        if "neckline" in combined or "yoke" in combined:
            pattern_regions.append(PatternRegion(
                region_name="neckline",
                pattern_type=PatternType.EMBROIDERY,
                motif_shape="floral vine framing neckline",
                motif_density="dense",
            ))
        if "booti" in combined or "motifs across" in combined or "scattered" in combined:
            pattern_regions.append(PatternRegion(
                region_name="body",
                pattern_type=PatternType.EMBROIDERY,
                motif_shape="small scattered floral bootis",
                motif_density="sparse",
            ))
        if "bottom" in combined or "hem" in combined or "border" in combined:
            pattern_regions.append(PatternRegion(
                region_name="bottom_hem",
                pattern_type=PatternType.EMBROIDERY,
                motif_shape="heavy multi-tier floral border",
                motif_density="heavy",
            ))
    elif "floral" in combined:
        pattern_regions.append(PatternRegion(
            region_name="all_over",
            pattern_type=PatternType.FLORAL,
            motif_shape="floral print",
        ))
    elif "stripe" in combined:
        pattern_regions.append(PatternRegion(
            region_name="all_over",
            pattern_type=PatternType.STRIPED,
            motif_shape="stripes",
        ))
    elif "check" in combined or "plaid" in combined:
        pattern_regions.append(PatternRegion(
            region_name="all_over",
            pattern_type=PatternType.CHECKED,
            motif_shape="checks",
        ))
    else:
        pattern_regions.append(PatternRegion(
            region_name="all_over",
            pattern_type=PatternType.SOLID,
        ))

    if matched_rule:
        final_gender = matched_rule.get("gender", resolved_gender)
        if final_gender == GenderCategory.UNISEX and resolved_gender != GenderCategory.UNISEX:
            final_gender = resolved_gender

        return TaxonomyNode(
            gender=final_gender,
            main_category=matched_rule["main_cat"],
            subcategory=matched_rule["subcat"],
            display_name=matched_rule["display"],
            style=matched_rule.get("style"),
            waist_rise=waist_rise,
            length=length if length != GarmentLength.UNKNOWN else matched_rule.get("length", GarmentLength.UNKNOWN),
            fabric=FabricIntelligence(
                estimated_fabric=fab_type,
                surface_texture="denim twill" if fab_type == FabricType.DENIM else ("silk weave" if fab_type == FabricType.SILK else "woven textile"),
            ),
            pattern_regions=pattern_regions,
            attributes={"raw_query": combined[:120]},
        )

    # Fallback to category string
    cat_clean = (category or "garment").strip().lower()
    return TaxonomyNode(
        gender=resolved_gender,
        main_category=MainCategory.WESTERN_WEAR,
        subcategory=cat_clean,
        display_name=cat_clean.replace("_", " ").title(),
        waist_rise=waist_rise,
        length=length,
        fabric=FabricIntelligence(estimated_fabric=fab_type),
        pattern_regions=pattern_regions,
    )
