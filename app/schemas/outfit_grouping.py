"""Multi-Piece Outfit Parent-Child Architecture and Schema for Arangtik Garment AI.

Supports complete multi-component ensembles:
- Salwar Suit (Kurta + Trousers/Churidar + Dupatta)
- Saree Set (Saree + Matching Blouse)
- Lehenga Choli Set (Lehenga + Choli + Dupatta)
- Three-Piece Suit (Blazer + Waistcoat + Trousers)
- Male Kurta Pajama (Kurta + Pajama + Optional Nehru Jacket)
- Co-ord Sets (Matching Top + Matching Bottom)

Ensures:
1. Complete outfit card rendered in wardrobe as 1 unified item.
2. Expands to display individual components with independent inventory IDs.
3. Prevents duplicate wardrobe piece counting (parent holds 1 inventory slot).
4. Enables selecting complete outfit OR individual pieces for Virtual Try-On.
"""
from __future__ import annotations

from enum import Enum
from typing import Any
from pydantic import BaseModel, Field


class EnsembleRole(str, Enum):
    UPPER_GARMENT = "upper_garment"
    LOWER_GARMENT = "lower_garment"
    DUPATTA = "dupatta"
    BLOUSE = "blouse"
    SAREE_BODY = "saree_body"
    LEHENGA_SKIRT = "lehenga_skirt"
    CHOLI = "choli"
    BLAZER = "blazer"
    WAISTCOAT = "waistcoat"
    TROUSERS = "trousers"
    SHIRT = "shirt"
    TIE = "tie"
    JACKET = "jacket"
    STANDALONE = "standalone"


class GroupingStatus(str, Enum):
    CONFIRMED = "confirmed"
    INFERRED_PENDING_CONFIRMATION = "inferred_pending_confirmation"
    USER_OVERRIDE = "user_override"


class OutfitComponent(BaseModel):
    """An individual physical garment component belonging to an outfit set."""
    garment_id: str = Field(..., description="Unique physical inventory ID (e.g. garment_001)")
    role: EnsembleRole = Field(..., description="Role within the outfit ensemble")
    subcategory: str = Field(..., description="kurta, churidar, dupatta, blouse, trousers, etc.")
    title: str = Field(..., description="Display title for component")
    output_png_url: str = Field(..., description="1024x1024 studio isolated PNG URL")
    primary_color: str = Field(default="black")
    secondary_color: str | None = None
    fabric_estimate: str | None = None
    pattern_summary: str | None = None
    is_primary_focal: bool = Field(default=False, description="True for hero piece e.g. Kurta in Salwar Suit")
    independent_selection_allowed: bool = Field(default=True, description="Can be selected independently in Try-On")
    attributes: dict[str, Any] = Field(default_factory=dict)


class ParentOutfit(BaseModel):
    """Parent outfit container holding unified presentation and linked components."""
    parent_outfit_id: str = Field(..., description="Unique parent outfit ID (e.g. outfit_001)")
    display_name: str = Field(..., description="Human-readable outfit title e.g. 'Black Floral Embroidered Salwar Suit'")
    outfit_category: str = Field(..., description="salwar_suit, saree_set, lehenga_choli, three_piece_suit, co_ord_set, kurta_pajama")
    gender_category: str = Field(default="female", description="female, male, unisex")
    original_source_image: str | None = Field(default=None, description="Original reference photograph URL")
    complete_outfit_preview: str = Field(..., description="URL to the complete outfit catalog image")
    components: list[OutfitComponent] = Field(default_factory=list, description="Linked individual components")
    component_count: int = Field(default=1, description="Number of constituent components")
    closet_card_count: int = Field(default=1, description="Primary cards in wardrobe grid (always 1 for the ensemble)")
    outfit_count: int = Field(default=1, description="Curated multi-piece ensemble count (1)")
    physical_garment_count: int = Field(default=1, description="Total physical wearable pieces (equal to len(components))")
    grouping_status: GroupingStatus = Field(default=GroupingStatus.CONFIRMED)
    grouping_confidence: float = Field(default=0.98, ge=0.0, le=1.0)
    inventory_count: int = Field(default=1, description="Always 1 to prevent double-counting in wardrobe stats")
    shared_attributes: dict[str, Any] = Field(
        default_factory=dict,
        description="Shared color palette, embroidery theme, fabric synergy across components"
    )
    styling_suggestions: list[str] = Field(default_factory=list)


class WardrobeInventorySummary(BaseModel):
    """Forensic wardrobe inventory accounting without double-counting."""
    closet_card_count: int = Field(default=0, description="Total primary cards displayed in wardrobe grid")
    outfit_count: int = Field(default=0, description="Total curated multi-piece ensembles")
    standalone_garment_count: int = Field(default=0, description="Independent standalone clothing pieces")
    total_physical_garment_count: int = Field(default=0, description="Total wearable physical garments available")
    outfit_containers: list[ParentOutfit] = Field(default_factory=list)
    standalone_garments: list[OutfitComponent] = Field(default_factory=list)


def calculate_wardrobe_inventory_summary(
    outfits: list[ParentOutfit] | None = None,
    standalone_items: list[OutfitComponent] | None = None,
) -> WardrobeInventorySummary:
    """Calculate accurate closet inventory metrics without double counting."""
    outfit_list = outfits or []
    standalone_list = standalone_items or []

    # Closet cards = 1 card per outfit + 1 card per standalone item
    closet_cards = len(outfit_list) + len(standalone_list)
    # Total physical pieces = sum of all constituent components in outfits + standalone items
    total_physical = sum(o.physical_garment_count for o in outfit_list) + len(standalone_list)

    return WardrobeInventorySummary(
        closet_card_count=closet_cards,
        outfit_count=len(outfit_list),
        standalone_garment_count=len(standalone_list),
        total_physical_garment_count=total_physical,
        outfit_containers=outfit_list,
        standalone_garments=standalone_list,
    )


def create_parent_outfit_from_items(
    job_id: str,
    garment_items: list[dict[str, Any]],
    source_image_url: str | None = None,
    outfit_type_override: str | None = None,
) -> ParentOutfit | None:
    """Detect and group multi-piece ensembles into a ParentOutfit with child components."""
    if not garment_items:
        return None

    # Check if multiple items form an ensemble
    cats = [str(g.get("category", "")).lower() for g in garment_items]
    labels = [str(g.get("recognized_label", "")).lower() for g in garment_items]
    all_text = " ".join(cats + labels)

    is_salwar_suit = any("kurta" in c or "kurti" in c for c in cats) and (
        any(any(k in c for k in ("pant", "salwar", "churidar", "palazzo", "trouser", "bottom")) for c in cats)
        or any("dupatta" in c for c in cats)
    )
    is_saree_set = any("saree" in c for c in cats) and any("blouse" in c for c in cats)
    is_suit_set = any("blazer" in c or "jacket" in c for c in cats) and any("pant" in c or "trouser" in c for c in cats)
    is_lehenga_set = any("lehenga" in c for c in cats) and any("choli" in c for c in cats)

    outfit_cat = outfit_type_override or (
        "salwar_suit" if is_salwar_suit
        else ("saree_set" if is_saree_set
        else ("three_piece_suit" if is_suit_set
        else ("lehenga_choli" if is_lehenga_set
        else "co_ord_set")))
    )

    if len(garment_items) == 1 and not is_salwar_suit and not is_saree_set:
        return None  # Standalone single item, no parent group needed

    components: list[OutfitComponent] = []
    for idx, g in enumerate(garment_items):
        cat = str(g.get("category", "")).lower()
        role = EnsembleRole.STANDALONE
        if "kurta" in cat or "kurti" in cat or "anarkali" in cat or "top" in cat:
            role = EnsembleRole.UPPER_GARMENT
        elif any(k in cat for k in ("pant", "churidar", "salwar", "palazzo", "trousers")):
            role = EnsembleRole.LOWER_GARMENT
        elif "dupatta" in cat or "scarf" in cat:
            role = EnsembleRole.DUPATTA
        elif "blouse" in cat or "choli" in cat:
            role = EnsembleRole.BLOUSE
        elif "saree" in cat:
            role = EnsembleRole.SAREE_BODY
        elif "blazer" in cat or "suit" in cat:
            role = EnsembleRole.BLAZER
        elif "waistcoat" in cat:
            role = EnsembleRole.WAISTCOAT

        g_id = g.get("garment_id") or f"garment_{idx + 1:03d}"
        comp = OutfitComponent(
            garment_id=g_id,
            role=role,
            subcategory=cat,
            title=g.get("recognized_label") or g.get("title") or cat.title(),
            output_png_url=g.get("output_png_url") or g.get("url") or "",
            primary_color="black" if "black" in str(g.get("title", "")).lower() else "assorted",
            is_primary_focal=(idx == 0),
            attributes=g.get("trace", {}),
        )
        components.append(comp)

    # Use first garment's image as preview if no separate composite preview exists
    preview_url = components[0].output_png_url if components else ""
    first_title = components[0].title if components else "Outfit"

    return ParentOutfit(
        parent_outfit_id=f"{job_id}_outfit_001",
        display_name=f"{first_title} Set" if "set" not in first_title.lower() else first_title,
        outfit_category=outfit_cat,
        gender_category="female" if is_salwar_suit or is_saree_set or is_lehenga_set else "unisex",
        original_source_image=source_image_url,
        complete_outfit_preview=preview_url,
        components=components,
        component_count=len(components),
        closet_card_count=1,
        outfit_count=1,
        physical_garment_count=len(components),
        grouping_status=GroupingStatus.CONFIRMED,
        grouping_confidence=0.98,
        inventory_count=1,
        shared_attributes={"component_ids": [c.garment_id for c in components]},
    )
