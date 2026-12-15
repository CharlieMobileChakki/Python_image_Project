from __future__ import annotations

import logging
import os
import re
from typing import Any

import httpx
from PIL import Image

from app.core.image_processing.image_utils import reference_box_pixels
from app.core.image_processing.jewelry_display import JewelryCutoutError, find_nested_jewelry_cutout
from .common import APPAREL_ONLY_CATEGORIES, _jewelry_prompt_model

logger = logging.getLogger(__package__)

# ==============================================================================
JEWELRY_KINDS = {
    **dict.fromkeys(("necklace", "necklaces", "necklace set", "choker", "pendant", "haar", "mangalsutra", "chain"), "necklace"),
    **dict.fromkeys(("earring", "earrings", "jhumka", "jhumkas", "ear cuff", "ear cuffs"), "earrings"),
    **dict.fromkeys(("ring", "rings"), "ring"),
    **dict.fromkeys(("bangle", "bangles", "kada", "kadas", "cuff", "cuffs"), "bangle"),
    **dict.fromkeys(("bracelet", "bracelets"), "bracelet"),
    **dict.fromkeys(("anklet", "anklets", "payal"), "anklet"),
    **dict.fromkeys(("brooch", "brooches"), "brooch"),
    **dict.fromkeys(("nose ring", "nose stud", "nath", "septum ring"), "nose_jewelry"),
    **dict.fromkeys(("maang tikka", "matha patti", "tikka", "headpiece", "head chain", "hair jewelry"), "head_jewelry"),
    **dict.fromkeys(("armlet", "bajuband", "arm band", "armband"), "armlet"),
    **dict.fromkeys(("toe ring", "toe rings", "bichiya"), "toe_ring"),
    **dict.fromkeys(("waist chain", "waist belt", "kamarband", "kamarbandh", "waist jewelry"), "waist_jewelry"),
    "nose jewelry": "nose_jewelry",
    "head jewelry": "head_jewelry",
}

SYSTEM_JEWELRY_VISION_PROMPT = """Inventory only jewelry visible in one reference photograph for a product photo edit.
When jewelry is worn, inspect the hairline, ears, nose, neck, wrists and fingers for individual ornaments such as a
maang tikka, nath, earrings, chokers, layered necklaces, bangles and rings. Ignore the wearer and their clothing.
Exclude sequins, zari, beads and other decorations sewn into the clothing, even when they resemble jewelry.
Report only what you can see. Never assume purity, brand, hidden construction, missing matching pieces, or measurements.
Exclude unrelated accessories and staging objects. Count visible items, including pieces in a pair individually.
Use jewelry_set only if at least two different jewelry types are actually visible together.
A pendant or fringe attached to a necklace is part of that necklace. Never infer companions from motifs or category hints.
For a single type, use a short snake_case product category. List each confirmed visible type once in visible_piece_types.
Use simple values such as necklace, earrings, ring, bangle, bracelet, anklet, or brooch. Use bangle for a rigid
wrist piece including a kada, hinged bangle or rigid cuff. Use bracelet for a flexible wrist piece.
Describe each visible component and its relative size, shape, ordering, color, finish and texture. Pay attention to
alternating or localized bead and stone rows, engraved shapes, settings, links, fringes and clasps when visible.
For rings, explicitly describe the visible band in ring_construction. Trace how each visible arm runs from
the rear band to the center setting. Record any splits, crossings, openings, relative band thickness, which
sections have accent stones versus plain metal, and the visible center setting and prongs. State what is
visible without assuming hidden details. Use null for ring_construction on photos without rings.
For rigid bangles and cuffs, describe the visible band width, outer motif and stone placement, and inner engraving
or openwork in bangle_construction. Specify an open or closed shape only when the photo shows it.
Use null when no rigid wrist piece is visible.
Set partially_visible to true if the wearer, a prop, another object, or the frame edge hides a portion of the
product in this view. A true design opening does not count. Describe where the visible jewelry stops in visibility_limits.
Report existing supports and unrelated objects separately from the jewelry design. They are background.
Return a JSON object with jewelry_item containing category, recognized_label, item_count, visible_piece_types,
piece_descriptor, jewelry_description, ring_construction, bangle_construction, tight box_2d, source_angle,
partially_visible and visibility_limits.
Include visible_design_details as a list of short observations, each pairing the location of a distinctive
feature with its visible color, shape or pattern. Preserve the order of different colors in repeated rows.
Use [ymin, xmin, ymax, xmax] in 0?1000 coordinates for box_2d.
A category hint is secondary to the photo."""

JEWELRY_PRODUCT_INVENTORY_PROMPT = """
Inventory only the visible jewelry. Ignore the wearer, garments and sewn decorations. For a worn portrait, inspect
the hairline, ears, nose, neck, wrists and hands for ornaments such as a maang tikka, nath, earrings, layered
necklaces, bangle stacks and rings. Omit loose wrist threads and indistinct objects.

For boxed sets, display trays, and flat lays, scan the entire frame before listing products. Inspect the center
between and above the earrings, all side recesses, and the full bottom edge or lower compartment. Include visible
smaller or partly cropped ornaments alongside the main necklace. Trace each chain to its own ornament. In a bridal
tray, a strip or chain laid along the upper edge may turn down into a vertical chain with a dangling forehead
ornament between the two earrings. Follow that chain from end to end and record it together with its drop and any
connected upper strip as one maang_tikka, with bounds covering its full length. A horizontal strip on its own is
not evidence of a bangle. A bangle needs a visible rigid curved band. Check every separate side hoop and lower wrist piece.
Trace each component to its physical item before counting. A pendant visibly attached to a necklace, a clasp,
and an extender or loose fastening chain are components and do not get their own rows. In the opening of a
large necklace, check the upper center and lower center separately for small chains and drops. Follow every
visible chain from end to end before deciding which product it belongs to. A separate ornament
with its own chain and end fitting can overlap the necklace's bounding box and still be an independent product.
When a short chain is visibly complete and independently wearable, inventory it separately even if it has no drop
and shares the same gold color. Classify it by its visible construction, using chain when its wearable type is unclear.
Check whether it is simply an extender or fastening hardware before counting it as a product.
Use snake_case categories that match the visible jewelry. Look for the actual attachment to distinguish a
forehead ornament from a necklace pendant. An empty holder or matching design alone does not establish a product.

For eligible jewelry, add jewelry_item to the response using this structure, also when there is only one product.
Keep all requested eligibility fields alongside jewelry_item at the top level. Do not replace the products array
with an aggregate count, a description of the whole photo, or a list of jewelry types.
{
  "jewelry_item": {
    "visible_product_count": null,
    "products": [
      {
        "category": "",
        "recognized_label": "",
        "item_count": null,
        "visible_piece_types": [],
        "piece_descriptor": "",
        "jewelry_description": "",
        "visible_design_details": [],
        "source_position": "",
        "source_angle": "",
        "partially_visible": false,
        "visibility_limits": "",
        "independent_attachment": null,
        "box_2d": []
      }
    ]
  }
}
Count the distinct products found in the full-frame scan as visible_product_count. Count a matching earring pair
as one product here. Fill one products entry per counted product and check the list against the photo for omissions.
When a separate pendant or chain is visible alongside a necklace, set independent_attachment to true only if
you can trace its own chain or fitting, or see that the ornament is physically separate. Explain that evidence
in piece_descriptor and include both the chain and the ornament in its bounds. Otherwise leave the component
in its parent product. Use null for products where this check does not apply.
Check the forehead, nose,
neck, ears, both wrists, and fingers for missed ornaments. A matching necklace and earring pair are TWO
products: one necklace entry and one earrings entry. Never group different types into a jewelry_set even if
they were sold together or share the same motifs. Each earrings entry may contain at most two pieces. Pair earrings
by matching posts, drops, motifs, and proportions. Give different pairs or visibly unmatched earrings their own rows.
Use item_count 2 and bounds covering both members of each confirmed pair. item_count is a physical piece count,
so never use 1 for two visible earrings. If only one earring is visible, record one.
Keep a coordinated stack of bangles together. Count a contiguous stack worn on one wrist as one product entry,
even when it contains different materials, colors or designs. Describe those differences in that one entry and
use bounds covering the full stack. Keep stacks worn on different wrists separate.
List independently worn necklaces, distinct earring pairs, and
individual rings separately even if they share a category. Every visible piece belongs to just one product. Use a positive integer item_count when the pieces
can be counted and null when the exact count is obscured. Do not add unseen pieces. Describe only verified
features of each target in visible_design_details: visible stone shapes, number and arrangement, alternating
links, pendant and drop layout, settings, cutouts, asymmetry, and surface decoration as applicable. Keep each product's
description strictly factual and isolated to that item alone without copying motifs from another piece. Omit exact
counts for details that cannot be counted. Follow the source's order from left to right or top to bottom.
For a colored feature, record its observed color and location together, including isolated accent colors.
Describe rings and rigid bangles in ring_construction or bangle_construction when useful. For an engraving,
describe its visible location and appearance. Set partially_visible to true if the wearer, a prop, another object,
or the frame edge hides a portion of the product. A true design opening does not count. State where the visible
jewelry stops in visibility_limits.
Replace each empty box_2d with four integers [ymin, xmin, ymax, xmax] in 0–1000 coordinates measured against
the original full frame. Every listed product requires a populated, distinct box_2d. Include every visible edge
of that product, even when rectangular bounds overlap another product's bounds. For a matching earring pair, cover
both earrings from posts to drop tips. For a necklace include its visible cords and lowest drop. Check that the
coordinates align with the product's actual position in the full frame. In source_position describe where the
product starts and ends and give a nearby visible landmark when it helps distinguish close products.
Category hints are secondary to the photo.
""".strip()


def is_jewelry_domain(text: Any) -> bool:
    """Check whether a given label, category, or query refers to jewelry rather than garments."""
    if not text:
        return False
    if isinstance(text, list):
        return any(is_jewelry_domain(item) for item in text)
    if not isinstance(text, str):
        text = str(text)
    t = text.strip().lower()
    jewelry_keywords = {
        "jewelry", "jewellery", "gold", "silver", "diamond", "necklace", "ring",
        "earring", "earrings", "jhumka", "jhumkas", "bangle", "bangles", "kada",
        "bracelet", "pendant", "choker", "mangalsutra", "haar", "chain", "anklet",
        "payal", "polki", "kundan", "solitaire", "gemstone", "ornament",
        "tikka", "nath", "armlet",
    }
    tokens = set(t.replace("_", " ").replace("-", " ").split())
    if tokens & jewelry_keywords:
        return True
    return any(kw in t for kw in jewelry_keywords)


_RIGID_WRIST_PIECE = re.compile(r"\b(?:bangles?|kadas?|cuffs?|rigid bracelets?)\b")


def _jewelry_kind(category: str) -> str | None:
    normalized = category.strip().lower().replace("_", " ").replace("-", " ")
    if kind := JEWELRY_KINDS.get(normalized):
        return kind
    if re.search(r"\b(?:nose|septum) (?:ring|rings|stud|studs)\b", normalized):
        return "nose_jewelry"
    if re.search(r"\btoe rings?\b", normalized):
        return "toe_ring"
    if _RIGID_WRIST_PIECE.search(normalized):
        return "bangle"
    if re.search(r"\b(?:earrings?|jhumkas?)(?: pair)?$", normalized):
        return "earrings"
    return None


def _jewelry_kinds(jewelry_data: dict[str, Any]) -> list[str]:
    category = str(jewelry_data.get("category", "")).strip().lower()
    category_kind = _jewelry_kind(category)
    visible_types = jewelry_data.get("visible_piece_types")
    kinds = []
    if isinstance(visible_types, list):
        kinds = list(dict.fromkeys(
            _jewelry_kind(kind) or "other"
            for kind in visible_types if isinstance(kind, str) and kind.strip()
        ))
    count = jewelry_data.get("item_count")
    if len(kinds) > 1 and (count is None or (type(count) is int and count >= len(kinds))):
        return kinds
    if category_kind and category_kind != "bracelet":
        return [category_kind]
    if category.endswith("_ring") and category not in {"nose_ring", "ear_ring"}:
        return ["ring"]
    if category_kind == "bracelet":
        return ["bangle"] if kinds == ["bangle"] or jewelry_data.get("bangle_construction") else ["bracelet"]
    if len(kinds) == 1 and kinds != ["other"]:
        return kinds
    if category in {"", "jewelry", "jewellery", "auto"}:
        evidence = str(jewelry_data.get("jewelry_description") or "").lower()
        if jewelry_data.get("bangle_construction") or _RIGID_WRIST_PIECE.search(evidence):
            return ["bangle"]
    return ["other"]


_JEWELRY_STANDS = {
    "necklace": (
        "necklace_bust",
        "a freestanding matte ivory velvet necklace bust with a shaped neck, two level shoulders, a rounded "
        "chest and a visible low pedestal base",
    ),
    "earrings": (
        "earring_t_bar",
        "a freestanding matte ivory velvet earring T-bar with both ends of the level crossbar visible, a single "
        "centered upright post, and a fully visible weighted base with subtle brushed gold trim",
    ),
    "ring": ("ring_display_block", "a low matte ivory ring display block with a discreet rear rest at the lower edge"),
    "bangle": ("bangle_rim_cradle", "a low matte ivory cradle with two slim rear supports at the bottom outer rim"),
    "bracelet": ("bracelet_bar", "a low narrow matte ivory bracelet bar behind the bracelet"),
    "anklet": ("anklet_display_bar", "a narrow raised matte ivory bar supporting the anklet's visible curve"),
    "brooch": ("brooch_display_block", "a small upright matte ivory brooch block behind the pin"),
    "nose_jewelry": ("nose_jewelry_pedestal", "a small low matte ivory pedestal with a discreet rear rest"),
    "head_jewelry": ("head_jewelry_display", "a shallow curved matte ivory display behind the upper attachment"),
    "armlet": ("armlet_cradle", "a low matte ivory armlet cradle contacting the rear or lower outside rim"),
    "toe_ring": ("toe_ring_pedestal", "a small low matte ivory pedestal contacting the lower band edge"),
    "waist_jewelry": ("waist_jewelry_display", "a shallow curved matte ivory display behind the visible sweep"),
    "other": ("jewelry_display_pedestal", "a small low matte ivory support behind a plain visible edge"),
}

SOURCE_POSE_JEWELRY_STANDS = {"ring_display_block", "bangle_rim_cradle", "toe_ring_pedestal", "armlet_cradle"}


def jewelry_stand_for_product(plan: dict[str, Any]) -> tuple[str, str]:
    kinds = _jewelry_kinds(plan)
    return _JEWELRY_STANDS[kinds[0]] if len(kinds) == 1 else _JEWELRY_STANDS["other"]


def _jewelry_product_types(product: dict[str, Any]) -> set[str]:
    visible = product.get("visible_piece_types")
    category = str(product.get("category") or "").replace("_and_", " and ")
    generic = {"", "auto", "jewelry", "jewellery", "jewelry_set", "jewellery_set", "other", "unknown"}
    categories = {re.sub(r"[^a-z0-9]+", "_", entry).strip("_")
                  for entry in re.split(r"\s+and\s+|[+&,/]", category.lower())} - generic
    types = {kind for entry in categories if (kind := _jewelry_kind(entry))}
    if len(categories) > 1:
        types.update(_jewelry_kind(entry) or entry for entry in categories)
    entries = visible if isinstance(visible, list) else []
    for entry in entries:
        if isinstance(entry, str):
            normalized = re.sub(r"[^a-z0-9]+", "_", entry.lower()).strip("_")
            if normalized not in generic:
                kind = _jewelry_kind(normalized)
                if categories and normalized in {"chain", "pendant"}:
                    continue
                if kind or not categories:
                    types.add(kind or normalized)
    return types or categories


def _is_mixed_jewelry_product(product: dict[str, Any]) -> bool:
    category = re.sub(r"[^a-z0-9]+", "_", str(product.get("category", "")).lower()).strip("_")
    return category in {"jewelry_set", "jewellery_set"} or len(_jewelry_product_types(product)) > 1


def _needs_jewelry_split(product: dict[str, Any]) -> bool:
    count = product.get("item_count")
    if _is_mixed_jewelry_product(product):
        return True
    if type(count) is not int or count <= 1:
        return False
    types = _jewelry_product_types(product)
    return bool(types & {"ring", "necklace", "toe_ring"}) or (count > 2 and types == {"earrings"})


def _has_repeated_jewelry_products(image: Image.Image, products: list[dict[str, Any]]) -> bool:
    has_necklace = any(
        _jewelry_kind(str(product.get("category", ""))) == "necklace"
        and str(product.get("category", "")).strip().lower() not in {"pendant", "chain"}
        for product in products
    )
    localized = []
    for product in products:
        category = str(product.get("category", "")).strip().lower()
        kind = _jewelry_kind(category)
        if has_necklace and category in {"pendant", "chain"} and product.get("independent_attachment") is not True:
            return True
        box = reference_box_pixels(image, product.get("box_2d"), min_size=1)
        if box and kind:
            left, top, right, bottom = box
            area = (right - left) * (bottom - top)
            for other_kind, (x1, y1, x2, y2) in localized:
                overlap = max(0, min(right, x2) - max(left, x1)) * max(0, min(bottom, y2) - max(top, y1))
                if kind == other_kind and overlap >= 0.85 * max(area, (x2 - x1) * (y2 - y1)):
                    return True
            localized.append((kind, box))
    return False


def _build_final_jewelry_prompt(jewelry_data: dict[str, Any], custom_prompt: str | None = None) -> str:
    """Describe the white-background edit for older consumers of the inventory."""
    sections = [
        "Keep the original visible jewelry, angle, colors and details on a pure white background. "
        "Exclude hands, existing stands, clothing and other objects. Preserve openings and partial shapes. "
        "Leave hidden or off-frame portions absent. Never connect visible ends across an occlusion or add unseen details."
    ]
    for key in ("piece_descriptor", "jewelry_description", "ring_construction", "bangle_construction"):
        if value := jewelry_data.get(key):
            sections.append(str(value))
    return "\n".join(sections)


def jewelry_design_evidence(plan: dict[str, Any]) -> str:
    """Format the inventory's observations for this product, within the image prompt budget."""
    details = plan.get("visible_design_details")
    observations = details[:10] if isinstance(details, list) else [details]
    descriptions = [plan.get(key) for key in (
        "ring_construction", "bangle_construction", "jewelry_description", "piece_descriptor", "visibility_limits",
    )]
    return "\n".join(dict.fromkeys(
        " ".join(value.split())[:240] for value in [*observations, *descriptions]
        if isinstance(value, str) and value.strip()
    ))[:1000]


def _jewelry_vision(
    instruction: str, request: str, *images: Image.Image, prompt_analysis: bool = True,
    stage: str = "jewellery_inventory",
) -> dict[str, Any]:
    from . import _compare_product_images

    return _compare_product_images(
        instruction, request, *images, stage=stage, model=_jewelry_prompt_model() if prompt_analysis else None,
    )


def _finalize_jewelry_plan(plan: dict[str, Any], custom_prompt: str | None) -> dict[str, Any]:
    category = re.sub(r"[^a-z0-9_]+", "_", str(plan.get("category") or "").lower()).strip("_")
    label = str(plan.get("recognized_label") or "").lower()
    if category == "necklace" and not re.search(r"\bnecklace\b", label):
        if ornament := re.search(r"\b(pendant|chain)$", label.strip()):
            category = ornament.group(1)
    plan["category"] = category[:48] or "jewelry"
    count = plan.get("item_count")
    if type(count) is not int or count < 1:
        plan.pop("item_count", None)
    kinds = _jewelry_kinds(plan)
    main_kind = "necklace" if "necklace" in kinds else kinds[0]
    plan.pop("stand_type", None)
    if len(kinds) > 1:
        plan["category"] = "jewelry_set"
    elif main_kind != "other" and plan["category"] in {"jewelry", "jewellery", "auto"}:
        plan["category"] = main_kind
    plan["prompt"] = _build_final_jewelry_prompt(plan, custom_prompt)
    return plan


def review_jewelry_fidelity(
    source: Image.Image, output: Image.Image, plan: dict[str, Any],
    *, removed_pixels: Image.Image | None = None,
) -> bool:
    """Check a local cutout against the original visible design."""
    from . import _compare_product_images, _jewelry_vision

    label = plan.get("recognized_label") or plan["category"]
    count = plan.get("hero_item_count") if "hero_reference_index" in plan else plan.get("item_count")
    photo_count = "three" if removed_pixels is not None else "two"
    try:
        instruction = (
            f"Compare {photo_count} photos for catalog jewelry fidelity. Image 1 is the original source or a crop of it. Image 2 is "
            "the proposed result. Judge only the requested product, keeping every visible part of it, "
            "including the posts and drops of each requested earring. Other jewelry in the original must be "
            "absent. Check the number of visible pieces, their outline, engravings, stones, and openings. "
            "The original background must be white in the output, including the background visible through openings. "
            "Trace what is actually visible in Image 1 before judging its outline. For example, a wrist can "
            "hide the rear of a kada while leaving part of its inner rim visible. Keep the visible rim and leave "
            "the region where the wrist hid the band white. Accept partial or disconnected shapes when they "
            "match the source visibility. Reject removal of visible jewelry or additions across hidden or "
            "off-frame regions, including a reconstructed rim, closed loop, or invented engraving. "
            "Require the jewelry alone on pure white. Reject if a display stand, holder, hand, or cloth remains. "
            "Before deciding, identify the distinct jewelry features actually visible in Image 1 and where they appear. "
            "Reject a missing feature only if you can locate that visible metal or stone in Image 1. "
            "If part of the rear band peeks out from behind skin, verify that exposed piece separately from the part behind skin. "
            "Return JSON with status "
            "equal to match, mismatch, or uncertain. Only return match when the product is clearly present "
            "and preserves all of its visible portions. Also return partially_visible as a boolean: true if the wearer, "
            "a prop, another object or the frame edge hides part of the jewelry in Image 1. "
            "For mismatch or uncertain, return mismatch_reason "
            "as one short sentence describing the specific missing part, altered detail, remaining background "
            "or comparison uncertainty you can see. Describe the images and avoid upload advice."
        )
        request = (
            f"Target: {label}. Visible pieces: {count or 'as visible in the source'}. "
            f"Source position: {plan.get('source_position') or 'primary subject'}. "
            f"Reported visibility limits (verify against Image 1): {plan.get('visibility_limits') or 'unspecified'}."
        )
        if removed_pixels is not None:
            instruction += (
                " All three images use identical coordinates and scale. Image 2 shows the kept pixels on white. "
                "Image 3 shows only the removed source pixels on white. White in Image 3 means those pixels were kept. "
                "If you think a visible edge or feature was removed, locate the same recognizable jewelry detail "
                "in both Image 1 and Image 3. A wrist, support, shadow cast onto the wearer, or background in Image 3 "
                "is expected removal. The absence of a hidden section or of the original background is not a defect. "
                "Minor edge pixels are acceptable if there is no identifiable remaining background or occluder."
            )
            try:
                result = _compare_product_images(
                    instruction, request, source, output, removed_pixels,
                    model=os.getenv("OPENAI_JEWELRY_RECOVERY_MODEL", "gpt-4o-mini").strip(),
                    stage="jewellery_removed_pixels_review",
                )
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code not in (400, 404):
                    raise
                result = _jewelry_vision(instruction, request, source, output, removed_pixels, prompt_analysis=False, stage="jewellery_recovery_review")
        else:
            result = _jewelry_vision(instruction, request, source, output, prompt_analysis=False, stage="jewellery_fidelity")
        status = result.get("status")
        if status not in ("match", "mismatch", "uncertain"):
            raise ValueError("Invalid jewelry review status.")
    except (httpx.HTTPError, RuntimeError, ValueError, KeyError, IndexError, TypeError) as exc:
        raise RuntimeError("Jewelry cutout verification is unavailable. Please retry.") from exc
    if status != "match":
        reason = result.get("mismatch_reason")
        reason = " ".join(reason.split())[:240] if isinstance(reason, str) else ""
        logger.info("Jewelry cutout review rejected category=%s status=%s reason=%s",
                    plan["category"], status, reason or "unspecified")
        raise JewelryCutoutError(
            f"{label} cutout review failed. "
            + (reason or "The review could not confirm that all visible jewelry was preserved on white.")
        )
    return result.get("partially_visible") is True


def analyze_jewelry_views(
    images: list[Image.Image], jewelry_type: str = "auto", custom_prompt: str | None = None,
) -> dict[str, Any]:
    """Check product consistency and describe what each uploaded view actually shows."""
    from . import _jewelry_vision

    try:
        parsed = _jewelry_vision(
            SYSTEM_JEWELRY_VISION_PROMPT + (
                "\nThe user grouped these photos as views of the same product. Inspect each image independently "
                "to confirm it shows designed jewelry; exclude unrelated objects and loose or ritual threads. "
                "Then compare persistent design details such as shape, settings and engravings across views. "
                "Return same_product as true only if all photos show the same product or members of the same "
                "identifiable matching set. Return false if different, or null if uncertain. Use jewelry_item "
                "to inventory physical pieces across the group exactly once, never counting photo repetitions. "
                "Return hero_index (zero-based), choosing the sharpest view showing the most distinctive design. "
                "Return views in upload order, one object per image with jewelry (boolean), angle (short label), "
                "visible_item_count (count of pieces visible in that image or null if obscured), "
                "partially_visible and visibility_limits as defined above, evaluated independently for this photo, "
                "details (only construction clearly visible in that photo), and box_2d (tight bounds around all "
                "visible product jewelry, [ymin, xmin, ymax, xmax] on a 0–1000 scale). Return missing_views as short "
                "labels for useful product angles or close-ups still needed to confirm obscured details. "
                "Keep it empty if nothing material is missing. Never infer hidden or mirrored features."
            ),
            f"Analyze these {len(images)} views of one product. Category hint: {jewelry_type}.",
            *images,
            stage="jewellery_multi_view",
        )
    except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as exc:
        raise RuntimeError("Jewelry angle analysis could not be completed. Please retry.") from exc

    views = parsed.get("views")
    if not isinstance(views, list) or len(views) != len(images) or any(
        not isinstance(view, dict) or not isinstance(view.get("jewelry"), bool) for view in views
    ):
        raise RuntimeError("Jewelry angle analysis did not return a result for every upload.")
    if any(not view["jewelry"] for view in views):
        raise ValueError("Each angle must show identifiable jewelry. Remove unrelated photos and try again.")
    if parsed.get("same_product") is not True:
        raise ValueError("These views could not be confirmed as one jewelry product. Upload clearer matching angles or use Separate products.")

    inventory = parsed.get("jewelry_item")
    hero_index = parsed.get("hero_index")
    if not isinstance(inventory, dict) or not inventory or type(hero_index) is not int or not 0 <= hero_index < len(views):
        raise RuntimeError("Jewelry angle analysis did not identify a product and hero angle.")
    if str(inventory.get("category", "")).strip().lower() in APPAREL_ONLY_CATEGORIES:
        raise ValueError("No jewelry product was identified in the supplied views.")
    if _needs_jewelry_split(inventory):
        raise ValueError("Multiple jewelry products are visible. Use Separate products to generate an image for each.")
    angle_gallery = [
        {
            "angle": str(view.get("angle") or f"Angle {index + 1}").strip()[:64],
            "details": str(view.get("details") or "").strip()[:400],
        }
        for index, view in enumerate(views)
    ]
    hero = angle_gallery[hero_index]
    hero_count = views[hero_index].get("visible_item_count")
    hero_count = hero_count if type(hero_count) is int and hero_count > 0 else None
    # Aggregate descriptions can mention details that are absent from the hero photograph.
    plan = _finalize_jewelry_plan({
        "category": inventory.get("category"),
        "recognized_label": inventory.get("recognized_label"),
        "visible_piece_types": inventory.get("visible_piece_types"),
        "source_angle": hero["angle"],
        "visible_design_details": [hero["details"]],
        "partially_visible": views[hero_index].get("partially_visible"),
        "visibility_limits": views[hero_index].get("visibility_limits"),
        "item_count": hero_count,
        "preserve_source_angle": True,
        "prompt_source": "openai_vision",
    }, custom_prompt)
    if type(inventory.get("item_count")) is int and inventory["item_count"] > 0:
        plan["item_count"] = inventory["item_count"]
    plan["hero_reference_index"] = hero_index
    plan["hero_item_count"] = hero_count
    plan["angle_gallery"] = angle_gallery
    plan["angle_boxes"] = [view.get("box_2d") for view in views]
    missing = parsed.get("missing_views")
    plan["suggested_angles"] = [
        label.strip()[:120] for label in missing if isinstance(label, str) and label.strip()
    ][:6] if isinstance(missing, list) else []
    return plan


def analyze_jewelry_and_build_prompts(
    image: Image.Image,
    jewelry_type: str = "auto",
    custom_prompt: str | None = None,
    *,
    validate_upload: bool = False,
    preserve_source_angle: bool = False,
    group_products: bool = False,
) -> dict[str, Any]:
    """Build a reference-grounded studio prompt for a single photo."""
    from . import _jewelry_vision

    instruction = JEWELRY_PRODUCT_INVENTORY_PROMPT if group_products else SYSTEM_JEWELRY_VISION_PROMPT
    if preserve_source_angle and not group_products:
        instruction += (
            "\nFor a same-angle catalog edit, include source_angle in jewelry_item. Describe the visible side, "
            "the camera elevation and the orientation of distinctive features in the frame. Also include box_2d "
            "as tight [ymin, xmin, ymax, xmax] bounds for the entire jewelry inventory on a 0 to 1000 scale. "
            "Keep the bounds off the person as far as the product shape permits."
        )
    if validate_upload:
        from app.core.image_processing.content_validation import validate_image_subject

        parsed = validate_image_subject(
            image,
            expected="jewelry",
            prompt_instruction=f"{instruction} Category hint: {jewelry_type}.",
            model=_jewelry_prompt_model(),
        )
    else:
        try:
            parsed = _jewelry_vision(
                instruction,
                f"Analyze the visible jewelry. Category hint: {jewelry_type}.",
                image,
                stage="jewellery_inventory",
            )
        except (httpx.HTTPError, RuntimeError, ValueError, KeyError, IndexError, TypeError) as exc:
            logger.warning("Jewelry prompt inventory unavailable (%s); using the source photo.", type(exc).__name__)
            parsed = {}

    inventory = parsed.get("jewelry_item", {} if validate_upload else parsed)
    needs_separation_review = False
    missing_products = False
    if group_products and isinstance(inventory, dict):
        products = inventory.get("products")
        visible_product_count = inventory.get("visible_product_count")
        missing_products = type(visible_product_count) is int and visible_product_count > (
            len(products) if isinstance(products, list) else 0
        )
        candidates = products if isinstance(products, list) and products else [inventory]
        candidates = [
            product for product in candidates if isinstance(product, dict)
            and str(product.get("category", "")).strip().lower() not in APPAREL_ONLY_CATEGORIES
        ]
        single_earrings = sum(
            product.get("item_count") == 1 and _jewelry_product_types(product) == {"earrings"}
            for product in candidates
        )
        earring_count_conflict = any(
            product.get("item_count") != 2
            and _jewelry_product_types(product) == {"earrings"}
            and re.search(r"\b(?:pair|two|both)\b", str(product.get("piece_descriptor") or ""), re.I)
            for product in candidates
        )
        needs_separation_review = (
            missing_products or any(map(_needs_jewelry_split, candidates)) or single_earrings > 1 or earring_count_conflict
            or _has_repeated_jewelry_products(image, candidates)
        )
        if len(candidates) > 1:
            bounds = [reference_box_pixels(image, product.get("box_2d"), min_size=1) for product in candidates]
            needs_separation_review |= None in bounds or len(set(bounds)) != len(bounds)
    if needs_separation_review:
        observed_types = set().union(*(
            _jewelry_product_types(product) for product in candidates
        ))
        try:
            inspected = _jewelry_vision(
                instruction,
                "Return the populated jewelry_item.products array. Recheck product boundaries in the original "
                "photo. Separate different jewelry types and independent products of the same type. Check any individual "
                "earring for a counterpart with the same design. Give each matching pair one row with item_count 2 "
                "and bounds that include both visible earrings. Count physical earrings, not pairs. For each row "
                "return category, recognized_label, item_count, source_position, "
                "a populated box_2d of four integer coordinates, and concise visible_design_details about that product. "
                "Never return null or an empty array for box_2d. "
                "Check whether any listed pendant is physically attached to a listed necklace. In that case use "
                "one necklace row. If a separate pendant has its own visible chain or fitting, trace that chain "
                "and set independent_attachment to true for that row. Inspect the space inside the necklace for any "
                "other complete, independently wearable chains. Do not count loose clasp hardware."
                + (
                    f" The first scan counted {visible_product_count} products. Check the center, sides and "
                    "bottom of the photo for missing entries. Only include visible products."
                    if missing_products else ""
                ),
                image,
                stage="jewellery_separation",
            )
        except (httpx.HTTPError, RuntimeError, ValueError, KeyError, IndexError, TypeError) as exc:
            raise RuntimeError("Jewelry product separation is temporarily unavailable. Please retry.") from exc
        recovered = inspected.get("jewelry_item", inspected)
        products = recovered.get("products") if isinstance(recovered, dict) else None
        recovered_types = set().union(*(
            _jewelry_product_types(product) for product in products if isinstance(product, dict)
        )) if isinstance(products, list) else set()
        if "nose_jewelry" in recovered_types and "nose_jewelry" not in observed_types:
            # A second look can identify a hoop previously labeled as a ring.
            observed_types.discard("ring")
        if not isinstance(products, list) or not products or (missing_products and len(products) < visible_product_count) or any(
            not isinstance(product, dict) or _needs_jewelry_split(product) for product in products
        ) or not observed_types.issubset(recovered_types):
            raise ValueError("Could not separate all visible jewelry products. Upload a clearer photo or close-ups.")
        inventory = recovered

    product_inventory_missing = group_products and isinstance(inventory, dict) and (
        type(inventory.get("item_count")) is not int or inventory["item_count"] != 1
    ) and not inventory.get("products")
    if validate_upload and (
        product_inventory_missing
        or not isinstance(inventory, dict)
        or _jewelry_kinds(inventory or {"jewelry_description": parsed.get("product_evidence")}) == ["other"]
        or (inventory.get("category") == "jewelry_set" and len(_jewelry_kinds(inventory)) < 2)
    ) and not (
        group_products and isinstance(inventory, dict) and inventory.get("products")
    ):
        try:
            inspected = _jewelry_vision(
                instruction,
                "Return the populated jewelry_item.products array for this image." if group_products
                    else "Identify the confirmed individual jewelry types and counts.",
                image,
                stage="jewellery_inventory_recheck",
            )
            recovered = inspected.get("jewelry_item", inspected)
            if isinstance(recovered, dict) and (
                (group_products and recovered.get("products")) or _jewelry_kinds(recovered) != ["other"]
            ):
                inventory = recovered
        except (httpx.HTTPError, RuntimeError, ValueError, KeyError, IndexError, TypeError) as exc:
            logger.warning("Jewelry inventory could not be refined (%s).", type(exc).__name__)
    if isinstance(inventory, dict) and inventory:
        plan = inventory.copy()
        plan["prompt_source"] = "openai_vision"
    else:
        plan = {"category": jewelry_type if jewelry_type != "auto" else "jewelry", "prompt_source": "reference"}
        if evidence := parsed.get("product_evidence"):
            plan["jewelry_description"] = evidence

    if group_products:
        count = plan.get("item_count")
        products = plan.get("products")
        visible_product_count = plan.get("visible_product_count")
        if products or type(count) is not int or count != 1:
            grouping_error = "Could not identify separate jewelry products. Upload a clearer photo or close-ups."
            if not isinstance(products, list) or not products:
                raise ValueError(grouping_error)
            product_plans = []
            products = [product for product in products if not isinstance(product, dict)
                        or str(product.get("category", "")).strip().lower() not in APPAREL_ONLY_CATEGORIES]
            if not products:
                raise ValueError("No jewelry product was identified in the photo.")
            if type(visible_product_count) is int and len(products) < visible_product_count:
                raise ValueError(grouping_error)
            bounds = [
                reference_box_pixels(image, product.get("box_2d"), min_size=1) if isinstance(product, dict) else None
                for product in products
            ]
            if len(products) > 1 and (None in bounds or len(set(bounds)) != len(bounds)):
                raise ValueError(grouping_error)
            paired_necklace_and_earrings = (
                len(products) == 2 and all(isinstance(product, dict) for product in products)
                and {_jewelry_kind(str(product.get("category", ""))) for product in products} == {"necklace", "earrings"}
            )
            for product in products:
                if not isinstance(product, dict) or _needs_jewelry_split(product):
                    raise ValueError(grouping_error)
                if not product.get("category") or not product.get("recognized_label"):
                    raise ValueError(grouping_error)
                count = product.get("item_count")
                if count is not None and (type(count) is not int or count < 1):
                    raise ValueError(grouping_error)
                product_plans.append(_finalize_jewelry_plan({
                    **product,
                    "isolate_product": len(products) > 1,
                    "paired_necklace_and_earrings": paired_necklace_and_earrings,
                    "companion_products": [
                        str(other.get("recognized_label") or other["category"])[:120]
                        + (f" at {str(other['source_position'])[:120]}" if other.get("source_position") else "")
                        for other in products if other is not product and isinstance(other, dict)
                        and (other.get("recognized_label") or other.get("category"))
                    ],
                    "preserve_source_angle": preserve_source_angle,
                    "source_angle": str(product.get("source_angle") or "").strip()[:240],
                    "prompt_source": "openai_vision",
                }, custom_prompt))
            nested_indices = [index for index, plan in enumerate(product_plans)
                              if plan["category"] in {"necklace", "pendant", "chain"}]
            nested_categories = {product_plans[index]["category"] for index in nested_indices}
            if len(nested_indices) == len(nested_categories) == 2 and "necklace" in nested_categories:
                for index in nested_indices:
                    product_plans[index]["has_nested_necklace_product"] = True
                if _has_repeated_jewelry_products(image, products) and all(
                    bounds[index] and find_nested_jewelry_cutout(image, bounds[index], product_plans[index]["category"])
                    is not None for index in nested_indices
                ):
                    for index in nested_indices:
                        category = product_plans[index]["category"]
                        if category != "necklace":
                            product_plans[index]["independent_attachment"] = True
                            products[index] = {**products[index], "category": category, "independent_attachment": True}
            if _has_repeated_jewelry_products(image, products):
                raise ValueError("The inventory describes the same jewelry more than once. Upload clearer product views.")
            return {"product_plans": product_plans}

        if str(plan.get("category", "")).strip().lower() in APPAREL_ONLY_CATEGORIES:
            raise ValueError("No jewelry product was identified in the photo.")
        if _is_mixed_jewelry_product(plan):
            raise ValueError("Could not separate all visible jewelry products. Upload a clearer photo or close-ups.")

    if preserve_source_angle or group_products:
        if not reference_box_pixels(image, plan.get("box_2d"), min_size=1):
            try:
                angle = _jewelry_vision(
                    "Localize only the jewelry in this photo. Return JSON containing box_2d as tight jewelry "
                    "bounds [ymin, xmin, ymax, xmax] on a 0 to 1000 scale, and source_angle as a description "
                    "of the visible side, angle and orientation. Exclude the hand from the box wherever possible.",
                    "Identify the original jewelry angle and tight crop bounds.",
                    image,
                    stage="jewellery_localization",
                )
                if not reference_box_pixels(image, plan.get("box_2d"), min_size=1) and angle.get("box_2d"):
                    plan["box_2d"] = angle["box_2d"]
                if not plan.get("source_angle") and angle.get("source_angle"):
                    plan["source_angle"] = angle["source_angle"]
            except (httpx.HTTPError, RuntimeError, ValueError, KeyError, IndexError, TypeError) as exc:
                logger.warning("Jewelry angle localization could not be refined (%s).", type(exc).__name__)
        plan["preserve_source_angle"] = preserve_source_angle
        plan["source_angle"] = str(plan.get("source_angle") or "").strip()[:240]
    return _finalize_jewelry_plan(plan, custom_prompt)
