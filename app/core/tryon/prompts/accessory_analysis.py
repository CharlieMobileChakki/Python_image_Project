from ..accessories import JEWELRY_WEAR

ACCESSORY_ANALYSIS_SYSTEM_PROMPT = """Inspect ONE standalone fashion accessory image. It may show a matching jewelry set.

Identify carefully:
- `accessory_type`: e.g., "wristwatch", "sneakers", "leather_shoes", "sunglasses", "necklace", "earrings", "jhumkas", "bangles", "kada", "ring", "belt", "handbag", "bracelet", "cap", "heels", "anklet", "dupatta", "stole", "shawl", "scarf".
- `target_gender`: "men" | "women" | "unisex". Jewelry is wearable by any person. Do not use its style, size, metal, or catalog display to infer gender.
- `body_placement`: exact natural wearing position (e.g., "left wrist", "worn on both feet", "on face/eyes", "around neck against collarbone", "both earlobes", "around wrist", "around waist", "on ring finger", "draped gracefully over the shoulder and cascading down over the arm and side").
- `title`: Specific concise title.
- `design_details`: Visible design, finish, colors, count, and distinctive details. Do not infer gold purity.
- `jewelry_components`: list every visible jewelry type supplied in the photo, including sets. List each kind once, with kind from necklace, earrings, bangles (including chudi, bracelet and kada), ring, anklet, nose_ring, headpiece and count equal to the number of visible pieces of that kind or null if unclear. A maang tikka with a single chain and forehead pendant is a headpiece. A pair of earrings has count 2; a single earring has count 1. Do not count reflections, watch straps or bag chains as separate pieces. For bangles, set wrists to 2 only if the reference clearly shows a separate matching group for each wrist; otherwise set wrists to 1. For other kinds set wrists to null.
- `product_box_2d`: tight [ymin, xmin, ymax, xmax] normalized 0..1000 around all parts of the supplied product or set, excluding empty background, stand or unrelated objects where possible. Use null if the full product cannot be localized.

Return STRICTLY valid JSON:
{
  "accessory_type": "...",
  "target_gender": "unisex",
  "body_placement": "...",
  "title": "...",
  "design_details": "...",
  "jewelry_components": [],
  "product_box_2d": null
}"""

_ACCESSORY_ANALYSIS_PROPERTIES = {
    **dict.fromkeys(("accessory_type", "target_gender", "body_placement", "title", "design_details"), {"type": "string"}),
    "jewelry_components": {
        "type": "array",
        "items": {
            "type": "object", "additionalProperties": False,
            "properties": {
                "kind": {"type": "string", "enum": list(JEWELRY_WEAR)},
                "count": {"type": ["integer", "null"]},
                "wrists": {"type": ["integer", "null"]},
            },
            "required": ["kind", "count", "wrists"],
        },
    },
    "product_box_2d": {"type": ["array", "null"], "items": {"type": "integer"}},
}
ACCESSORY_ANALYSIS_SCHEMA = {
    "name": "tryon_accessory", "strict": True,
    "schema": {
        "type": "object", "additionalProperties": False, "properties": _ACCESSORY_ANALYSIS_PROPERTIES,
        "required": list(_ACCESSORY_ANALYSIS_PROPERTIES),
    },
}


def accessory_instruction(idx, hint) -> str:
    return (
        f"[ACCESSORY_{idx}] Identify the exact product and every supplied piece, its natural wear position, "
        "and visible colors and materials. Use the wearer or a stand to judge scale, but do not describe it "
        "as part of the product." + hint
    )
