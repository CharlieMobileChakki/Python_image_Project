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
    output_png_url: str = Field(..., description="2048x2048 studio isolated PNG URL")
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
    complete_outfit_preview_url: str | None = None,
) -> ParentOutfit | None:
    """Detect and group genuine multi-piece ensembles into a ParentOutfit with child components.

    Strictly avoids forcing unrelated garments (e.g. a casual work jacket + carpenter jeans
    or separate uncoordinated items) into a fake outfit set.
    """
    if not garment_items:
        return None

    cats = [str(g.get("category", "")).lower() for g in garment_items]
    labels = [str(g.get("recognized_label", "")).lower() for g in garment_items]
    genders = [str(g.get("gender_category") or "").lower() for g in garment_items]
    ens_flags = [bool(g.get("is_part_of_ensemble", False)) for g in garment_items]
    all_text = " ".join(cats + labels)

    has_kurta = any(k in c for c in cats for k in ("kurta", "kurti", "anarkali", "kameez")) or any(
        k in lbl for lbl in labels for k in ("kurta", "kurti", "anarkali", "kameez")
    )
    has_ethnic_or_bottom = any(
        any(k in c for k in ("pant", "salwar", "churidar", "palazzo", "sharara", "gharara", "trouser", "bottom", "pajama", "pyjama"))
        for c in cats
    ) or any(any(k in lbl for k in ("salwar", "churidar", "palazzo", "sharara", "gharara", "pajama", "pyjama")) for lbl in labels)
    has_dupatta = any("dupatta" in c for c in cats) or any("dupatta" in lbl for lbl in labels)

    is_male_kurta_pajama = (
        has_kurta
        and has_ethnic_or_bottom
        and not has_dupatta
        and (
            any(g == "male" for g in genders)
            or any(k in all_text for k in ("men", "male", "pajama", "pyjama", "sherwani"))
        )
    )
    is_salwar_suit = has_kurta and not is_male_kurta_pajama and (has_ethnic_or_bottom or has_dupatta)
    is_saree_set = any("saree" in c or "sari" in c for c in cats) and (
        any("blouse" in c for c in cats) or any("blouse" in lbl for lbl in labels)
    )
    is_suit_set = (
        any("blazer" in c or "tuxedo" in c or "suit" in c for c in cats)
        or any(k in lbl for lbl in labels for k in ("blazer", "suit jacket", "tuxedo"))
    ) and (
        any("pant" in c or "trouser" in c or "waistcoat" in c for c in cats)
        or any(k in lbl for lbl in labels for k in ("waistcoat", "dress shirt", "trousers", "necktie"))
    )
    is_lehenga_set = any("lehenga" in c for c in cats) and (
        any("choli" in c or "blouse" in c for c in cats) or any("choli" in lbl or "blouse" in lbl for lbl in labels)
    )

    is_explicit_coord = (len(garment_items) > 1 and all(ens_flags)) and not any(
        k in all_text for k in ("work jacket", "carpenter", "denim jeans", "cargo")
    )

    if not outfit_type_override and not (
        is_salwar_suit or is_male_kurta_pajama or is_saree_set or is_suit_set or is_lehenga_set or is_explicit_coord
    ):
        return None  # Standalone or unrelated garments — NEVER combine into a fake ensemble

    outfit_cat = outfit_type_override or (
        "kurta_pajama" if is_male_kurta_pajama
        else ("salwar_suit" if is_salwar_suit
        else ("saree_set" if is_saree_set
        else ("three_piece_suit" if is_suit_set
        else ("lehenga_choli" if is_lehenga_set
        else "co_ord_set"))))
    )

    if len(garment_items) == 1 and not is_salwar_suit and not is_saree_set:
        return None  # Standalone single item, no parent group needed

    components: list[OutfitComponent] = []
    for idx, g in enumerate(garment_items):
        cat = str(g.get("category", "")).lower()
        lbl_low = str(g.get("recognized_label") or g.get("title") or "").lower()
        role = EnsembleRole.STANDALONE
        if "blouse" in cat or "blouse" in lbl_low or "choli" in cat or "choli" in lbl_low:
            role = EnsembleRole.BLOUSE
        elif "saree" in cat or "sari" in cat:
            role = EnsembleRole.SAREE_BODY
        elif "dupatta" in cat or "scarf" in cat or "dupatta" in lbl_low:
            role = EnsembleRole.DUPATTA
        elif "kurta" in cat or "kurti" in cat or "anarkali" in cat or "kurta" in lbl_low or "top" in cat:
            role = EnsembleRole.UPPER_GARMENT
        elif any(k in cat for k in ("pant", "churidar", "salwar", "palazzo", "sharara", "gharara", "trousers", "pajama")):
            role = EnsembleRole.LOWER_GARMENT
        elif "waistcoat" in cat or "waistcoat" in lbl_low:
            role = EnsembleRole.WAISTCOAT
        elif "blazer" in cat or "suit" in cat or "blazer" in lbl_low or "suit jacket" in lbl_low:
            role = EnsembleRole.BLAZER
        elif "tie" in cat or "tie" in lbl_low:
            role = EnsembleRole.TIE
        elif "shirt" in cat or "shirt" in lbl_low:
            role = EnsembleRole.SHIRT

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

    preview_url = complete_outfit_preview_url or (components[0].output_png_url if components else "")
    first_title = components[0].title if components else "Outfit"
    inferred_gender = (
        "male" if (is_male_kurta_pajama or is_suit_set or any(g == "male" for g in genders))
        else ("female" if (is_salwar_suit or is_saree_set or is_lehenga_set or any(g == "female" for g in genders))
        else "unisex")
    )

    return ParentOutfit(
        parent_outfit_id=f"{job_id}_outfit_001",
        display_name=f"{first_title} Set" if "set" not in first_title.lower() else first_title,
        outfit_category=outfit_cat,
        gender_category=inferred_gender,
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
