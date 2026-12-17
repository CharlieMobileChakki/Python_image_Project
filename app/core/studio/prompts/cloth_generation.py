from __future__ import annotations

from typing import Any

from PIL import Image

from app.core.image_processing.image_utils import reference_box_pixels
from app.schemas.outfit_grouping import ParentOutfit

FABRIC_PREVIEW = "Original photographed fabric detail."
SINGLE_VIEW = (
    "Show exactly one centered product in one front view on one invisible form. "
    "All references describe the same product. No duplicates, side-by-side variants, split panels or collage."
)
DUPATTA_STYLE = (
    "Use one continuous dupatta behind the neck over both shoulders. Let its two loose ends fall "
    "vertically down the left and right front edges at equal length in soft natural folds. "
    "Keep the neckline, placket and central embroidery exposed. No diagonal chest wrap, neck loop "
    "or separate scarf display. Match the source fabric, color, transparency, borders, length and tassels. "
    "This layout overrides the photographed draping pose."
)
DUPATTA_REFERENCE = (
    "\n<image1> is the only outfit. <image2> is a fabric detail of its dupatta only. "
    "Use it for texture and trim only, never as a second view."
)

_UPPER_SEPARATES = {
    "upper_clothes", "shirt", "tshirt", "t-shirt", "top", "blouse", "waistcoat", "vest", "blazer", "jacket", "coat", "hoodie",
}
_TROUSER_SEPARATES = {"pants", "trousers", "jeans", "chinos", "shorts"}


def _build_outfit_generation_plan(
    outfit: ParentOutfit,
    garments: list[dict[str, Any]],
    custom_prompt: str | None,
) -> dict[str, Any]:
    """Create one catalog composition from the details of the visible outfit pieces."""
    sections = [
        "Reconstruct the clothing as a single invisible ghost mannequin product photo. Remove the reference "
        "wearer completely, including head, hair, face, neck, skin, arms, hands, legs and feet. "
        "Show empty garment openings with the garment interior visible where appropriate. "
        "Rebuild the sleeves in a relaxed position and let any trouser legs hang naturally. "
        "Use one centered, upright, front-facing composition, with space around the outfit from the shoulders "
        "to the lowest hem, on a seamless white studio background.",
        "Use the references for garment construction, fabric, colors, embroidery, trim and how the pieces layer. "
        "Arrange the clothing in a neutral catalog pose in one assembled catalog view. Keep every distinct "
        "garment layer visible. Preserve each piece's own decorative borders at their original positions. "
        "Where the reference shows embroidered trouser or skirt hems, reproduce those borders on the lower "
        "garment itself and keep them visible below the top garment.",
    ]
    drape = next(
        (garment for piece, garment in zip(outfit.components, garments) if piece.role.value == "dupatta"),
        None,
    )
    described_drape = next(
        (garment["dupatta_description"] for garment in garments if garment.get("dupatta_description")),
        None,
    )
    includes_dupatta = drape is not None or bool(described_drape) or any(g.get("includes_dupatta") for g in garments)
    if includes_dupatta:
        sections.insert(1, DUPATTA_STYLE)
        if not drape and described_drape:
            sections.append(f"Visible dupatta in the source: {described_drape}.")
    for piece, garment in zip(outfit.components, garments):
        description = garment.get("garment_description") or piece.title
        sections.append(f"{piece.role.value.replace('_', ' ')}: {piece.title}. {description}")
        for field in (
            "colour_palette", "pattern_and_embroidery", "distinctive_details",
            "trouser_fit", "hem_style", "cuff_design",
        ):
            if details := garment.get(field):
                sections.append(f"{field.replace('_', ' ')}: {details}")
    if custom_prompt and custom_prompt.strip():
        sections.append(f"Apply compatible presentation instructions: {custom_prompt.strip()}")
    sections.append("Final image: one fully visible garment-only outfit, with empty openings and no visible wearer or mannequin parts.")
    return {
        "category": outfit.outfit_category,
        "recognized_label": outfit.display_name,
        "prompt": "\n".join(sections),
        "garment_description": " ".join(
            f"{piece.title}: {item.get('garment_description') or piece.title}."
            for piece, item in zip(outfit.components, garments)
        ),
        "includes_dupatta": includes_dupatta,
        "dupatta_description": (drape or {}).get("garment_description") or described_drape,
        "studio_styling": custom_prompt,
        "prompt_source": garments[0].get("prompt_source"),
        "gender_category": outfit.gender_category,
        "is_part_of_ensemble": True,
        "outfit_component_count": outfit.component_count,
        "outfit_component_boxes": [garment.get("box_2d") for garment in garments],
        "dupatta_box_2d": drape.get("box_2d") if drape else None,
        "wearer_exclusion_boxes": garments[0].get("wearer_exclusion_boxes"),
        "has_embroidery": any(garment.get("has_embroidery") for garment in garments),
        "negative_constraints": (
            "person, visible mannequin, face, head, hair, exposed skin, hands, feet, shoes, raised arm, "
            "bent elbows, walking pose, original background, portrait, collage, separate product views, extra garments"
        ),
    }


def build_seedream_cloth_prompt(plan: dict[str, Any]) -> str:
    """Describe the catalog product directly from the garment analysis."""
    subject = plan.get("garment_description") or plan.get("recognized_label") or plan.get("category") or "garment"
    category = plan.get("category")
    partial = plan.get("cropped_by_frame") and not plan.get("outfit_component_count")
    accessory_instruction = (
        "Keep the selected tie and remove all other accessories, clothing and jewelry."
        if category == "tie"
        else "Remove body-worn jewelry and accessories belonging to other garments. Keep the selected garment's "
        "sewn embroidery, beadwork, trims and fasteners, and any clearly visible pocket chain, pin or brooch "
        "mounted to it. Preserve the original placement, scale, attachment points and visible drape."
    )
    lines = [
        "Create one front-facing apparel catalog photograph using the reference clothing as the product.",
        f"Product: {subject}.",
        "Use the photographed fabric as the authority for dye darkness, regional wash, weave, and contrast stitching. "
        "Preserve local fading and the original pattern's color sequence, repeat size, orientation, and placement "
        "across visible panels. Keep the exact observed neckline height and shape, pocket geometry, seam paths "
        "and closures. Use close-ups for surface details only and the first image for garment construction. "
        "Keep open fronts open and preserve the observed lapel outline and fastening positions. "
        "Retain the fabric's original grain and tonal variation under the new lighting. "
        "Match the original fabric weight, brushed or smooth surface, button scale, construction and graphics. "
        "Preserve the relative widths and color order of all bands across a pattern repeat.",
        (
            "Match the source crop and isolate only the photographed portion on pure white. Let fabric continue "
            "past the same frame edges where it is cut off in the photo. Do not reconstruct off-frame hems, "
            "cuffs, pockets or buttons. Keep hidden design features out of view."
            if partial else
            "Show the complete garment by itself in a ghost mannequin presentation, with empty garment openings "
            "and generous margins on a seamless pure white studio background. Use soft studio lighting and "
            "keep the entire hem in frame. Extend the observed design conservatively into hidden areas."
        ),
        accessory_instruction,
    ]
    isolation = None
    if category in _TROUSER_SEPARATES:
        isolation = (
            "Isolate exactly one lower garment. Preserve its actual construction. For a wrapped textile, "
            "keep one continuous cloth, its overlapping folds, tucks and border. Never invent trouser legs, "
            "a fly, cuffs or a sewn waistband. For stitched trousers or shorts show one pair from the "
            "waistband to both hems. For these sewn pairs the waistband is the highest edge. Remove upper layers and leave white space around the product."
        )
        if any(term in str(plan.get("recognized_label", "")).lower()
               for term in ("nauvari", "kashta", "dhoti", "mundu", "veshti", "lungi", "phanek", "mekhela")):
            isolation += (
                " Keep the continuous wrapped cloth, its visible between-leg tuck, overlapping pleats "
                "and border. Do not straighten the wrap into stitched trouser legs."
            )
    elif category in _UPPER_SEPARATES:
        isolation = (
            "Isolate exactly one upper garment named in the product description, from its collar or neckline to its own hem. "
            "Remove separate trousers, skirts, neckties, and other upper layers. Each visible sleeve and cuff must "
            "belong to the selected garment. If it is sleeveless, show empty armholes."
        )
    elif category in {"saree", "sari", "lehenga"} and not plan.get("outfit_component_count") and not plan.get("includes_dupatta"):
        isolation = (
            "Show only the selected textile, retaining its original folds, pleating, draped edges and borders. "
            "Exclude separate blouses, sleeves, underskirts, veils and neighboring layers. Leave white space "
            "where the other layers were visible. Never attach a bodice to a standalone wrap or skirt."
        )
    elif category == "tie":
        isolation = "Isolate exactly one standalone necktie or bow tie. Omit the shirt, collar, vest and jacket behind it."
    elif category == "headwear":
        isolation = "Isolate exactly one standalone headwear item, such as the pagdi or turban named in the product description. Show only the complete wrapped textile and its own ornamentation on white; omit the wearer, hair, face, and all clothing."
    elif category == "skirt":
        isolation = "Isolate exactly one skirt from its waistband to its hem. Omit the top and any other garments."
    elif category in {"scarf", "stole", "shawl", "dupatta"} and not plan.get("outfit_component_count"):
        isolation = "Isolate only the selected draped textile. Show its fabric and edges without a torso or adjacent layers."
    if partial:
        isolation = "Isolate the visible portion of the selected garment. Remove the wearer and neighboring garments."
    if isolation:
        lines.insert(1, isolation)
    details = plan.get("distinctive_details")
    if isinstance(details, dict):
        for field in ("pockets", "stitching", "reinforcement_panels"):
            if detail := details.get(field):
                lines.append(f"Preserve observed {field}: {str(detail)[:300]}.")
    for trim in (plan.get("mounted_trim") or [])[:3]:
        lines.append(f"Required visible garment-mounted detail: {trim['description'][:400]}. Retain it on this garment.")
    for field in ("neckline", "collar_style", "sleeve_length", "closure_state", "trouser_fit", "wash_and_finish",
                  "closure_type", "button_arrangement", "hem_style", "fabric_appearance", "surface_finish", "colour_palette", "logo_and_graphics",
                  "pattern_and_embroidery", "distinctive_details", "asymmetric_features", "dupatta_description"):
        if detail := plan.get(field):
            lines.append(f"{field.replace('_', ' ')}: {str(detail)[:400]}.")
    if plan.get("outfit_component_count"):
        lines.append("Keep each original piece visible in one assembled outfit, with all borders in their original places.")
    if styling := plan.get("studio_styling"):
        lines.append(f"Additional presentation instructions for the selected product only: {styling}")
    if not partial:
        lines.insert(1, SINGLE_VIEW)
        if category not in {"scarf", "stole", "shawl", "dupatta"} and (
            plan.get("includes_dupatta") or plan.get("dupatta_description") or plan.get("dupatta_box_2d")
        ):
            lines.insert(2, DUPATTA_STYLE)
    if isolation and not partial:
        lines.append("Show one centered product only, with no extra views, duplicates or fabric from neighboring garments.")
    return "\n".join(lines)


def build_seedream_cloth_inputs(
    source: Image.Image, plan: dict[str, Any], garment_reference: Image.Image,
) -> tuple[Image.Image | list[Image.Image], str]:
    """Send the garment in context and close-ups of its visible details."""
    prompt = build_seedream_cloth_prompt(plan)
    garment_bounds = reference_box_pixels(source, plan.get("box_2d"))
    references = [garment_reference]
    trim_count = 0
    if garment_bounds:
        gx1, gy1, gx2, gy2 = garment_bounds
        for trim in (plan.get("mounted_trim") or [])[:3]:
            bounds = reference_box_pixels(source, trim.get("box_2d"), min_size=6)
            if not bounds:
                continue
            x1, y1, x2, y2 = bounds
            if not (gx1 <= x1 < x2 <= gx2 and gy1 <= y1 < y2 <= gy2):
                continue
            pad = max(4, round(max(x2 - x1, y2 - y1) * 0.25))
            references.append(source.crop((
                max(gx1, x1 - pad), max(gy1, y1 - pad), min(gx2, x2 + pad), min(gy2, y2 + pad),
            )))
            trim_count += 1
        detail_boxes = plan.get("visible_detail_boxes")
        for box in detail_boxes[:3] if isinstance(detail_boxes, list) else []:
            if len(references) >= 4:
                break
            bounds = reference_box_pixels(source, box, min_size=16)
            if bounds and gx1 <= bounds[0] < bounds[2] <= gx2 and gy1 <= bounds[1] < bounds[3] <= gy2:
                references.append(source.crop(bounds))
    if len(references) == 1:
        return garment_reference, prompt
    prompt += "\n<image1> shows the target garment in context."
    for index in range(2, len(references) + 1):
        if index <= trim_count + 1:
            prompt += f" <image{index}> shows original trim on this garment. Preserve its mounting and fine details."
        else:
            prompt += f" <image{index}> shows visible fabric on this garment. Match its dye, weave and pattern repeat."
    return references, prompt
