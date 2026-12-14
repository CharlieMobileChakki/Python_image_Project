"""Internal outfit instructions and image-based quality review for Seedream Try-On."""
from dataclasses import dataclass, replace
import json
import logging
import os
import re

import numpy as np
from PIL import Image

from app.core.ai_generation.flux1_client import format_flux_prompt
from app.core.ai_generation.tryon_accessories import accessory_wear, jewelry_components
from app.core.ai_generation.tryon_stylist import (
    _call_openai_json,
    _has_floor_length_garment,
    _layer_slot,
    _vision_message_for_image,
    detect_tryon_face,
    is_footwear_accessory,
)
from app.core.pipeline.tryon_identity import portrait_context_crop

logger = logging.getLogger(__name__)

INTEGRATION_CHECKS = (
    "head_to_body_proportions", "neck_alignment", "face_body_lighting", "skin_continuity",
    "face_integration", "pose_naturalness",
)
CORE_CHECKS = ("garment_fidelity", "garment_coverage", "source_continuity", "anatomy", "photographic_quality")
REVIEW_LISTS = ("missing", "unexpected", "issues")
REVIEW_STATES = ("pass", "fail", "uncertain")
ACCESSORY_REVIEW = {
    "type": "array",
    "items": {
        "type": "object", "additionalProperties": False,
        "properties": {
            "accessory_index": {"type": "integer"},
            "status": {"type": "string", "enum": list(REVIEW_STATES)},
            "issue": {"type": "string"},
            "bangle_wrists": {"type": ["integer", "null"]},
            "bangle_count": {"type": ["integer", "null"]},
        },
        "required": ["accessory_index", "status", "issue", "bangle_wrists", "bangle_count"],
    },
}
OPTIONAL_EVIDENCE = ("footwear_accuracy", "head_to_body_proportions", "neck_alignment")
REVIEW_PROPERTIES = {
    **{key: {"type": "array", "items": {"type": "string"}} for key in REVIEW_LISTS},
    **{key: {"type": "string", "enum": [*REVIEW_STATES]} for key in (
        *CORE_CHECKS, *INTEGRATION_CHECKS, "layering", "professional_pose", "pose_adherence",
    ) if key not in OPTIONAL_EVIDENCE},
    **{key: {"type": "string", "enum": [*REVIEW_STATES, "not_applicable"]} for key in OPTIONAL_EVIDENCE},
    "footwear_visible": {"type": "boolean"},
    "pose": {"type": "string", "enum": ["suitable", "variation", "obstructed"]},
    "observed_pose": {"type": "string"},
}
REVIEW_SCHEMA = {
    "name": "tryon_review", "strict": True,
    "schema": {"type": "object", "additionalProperties": False, "properties": REVIEW_PROPERTIES,
               "required": list(REVIEW_PROPERTIES)},
}


@dataclass(frozen=True)
class FootwearPlan:
    source: str
    style: str
    visibility: str
    reason: str


@dataclass
class OutfitPlan:
    items: list[dict]
    accessories: list[dict]
    preserved_clothing: dict[str, str]
    unknown_slots: list[str]
    unselected_indices: list[int]
    uploaded_count: int
    body_proportions: str
    framing: str
    needs_full_length: bool
    style: str
    footwear: FootwearPlan
    covers_footwear: bool = False
    reference_prop: str = ""

    @property
    def allows_footwear(self) -> bool:
        return self.footwear.source != "not_required"


def plan_outfit(wardrobe: dict, garments: list[dict], accessories: list[dict], occasion: str = "") -> OutfitPlan:
    """Map uploaded references to layers and identify untouched source clothing."""
    slots = {_layer_slot(garment) for garment in garments}
    covered = set(slots)
    if "full_outfit" in slots:
        # A source scarf or shawl can cover the neckline and bodice of a complete outfit.
        covered.update(("top", "bottom", "underlayer", "drape"))
    if slots.intersection({"top", "outerwear", "full_outfit", "midlayer", "coat"}):
        # Old outerwear can hide a selected garment or collide with a new layer.
        covered.add("outerwear")
    if "full_outfit" in slots and any(
        re.search(r"\b(?:high[ -](?:collar|neck(?:line)?)|turtleneck|mock[ -]neck|stand[ -]collar)\b",
                  f"{item['title']} {item.get('patterns_and_design', '')}", re.I)
        for item in garments if _layer_slot(item) == "full_outfit"
    ):
        covered.add("neckwear")
    source = dict(wardrobe.get("visible_clothing", {}))
    original = wardrobe.get("original_worn_clothes", "")
    top_description = next((
        clause for clause in re.split(r"[,;.]", original)
        if re.search(r"\b(?:shirt|blouse|kurti|kurta|tee|sweater|tunic|top|polo)\b", clause, re.I)
        and not re.search(r"\b(?:no|none|unknown|not visible)\b", clause, re.I)
    ), "")
    if top_description:
        source.setdefault("top", top_description.strip()[:180])
    preserved = {slot: description for slot, description in source.items() if slot not in covered}
    selected_footwear = next((item for item in accessories if is_footwear_accessory(item)), None)
    if selected_footwear:
        preserved.pop("footwear", None)
    unknown = [slot for slot in ("top", "bottom") if slot not in covered and slot not in preserved]
    needs_full_body = bool(slots.intersection({"bottom", "full_outfit", "drape"}) or selected_footwear)
    framing = (
        "Frame the whole person at capture, from hair to the ground below both feet. Leave margin on all sides. "
        "Show both trouser cuffs and every selected garment's complete hem. Never crop trousers above either cuff. "
        "Step the camera back if needed; keep natural body proportions."
        if needs_full_body else
        "Use the closest portrait framing that shows the entire selected garment, including sleeves and hem, with headroom."
    )
    if "bottom" in unknown and not needs_full_body:
        framing += " End the frame below the selected hem and avoid inventing unseen bottoms."
    floor_length = _has_floor_length_garment(garments)
    if floor_length:
        framing += " Keep the floor-length hem intact even where it covers footwear."

    footwear = _plan_footwear(selected_footwear, preserved, needs_full_body, floor_length)
    selected = {item["garment_index"] for item in garments}
    return OutfitPlan(
        items=[{**item, "layer": _layer_slot(item)} for item in garments],
        accessories=accessories,
        preserved_clothing=preserved,
        unknown_slots=unknown,
        unselected_indices=[item["garment_index"] for item in wardrobe["garments"] if item["garment_index"] not in selected],
        uploaded_count=len(wardrobe["garments"]),
        body_proportions=wardrobe.get("body_proportions", ""),
        framing=framing,
        needs_full_length=needs_full_body,
        style=occasion or "auto",
        footwear=footwear,
        covers_footwear=floor_length,
    )


def _plan_footwear(selected, preserved, full_body, floor_length):
    """Establish a conservative baseline without inventing a footwear style."""
    source_shoes = preserved.get("footwear", "")
    if re.search(r"\b(?:barefoot|bare feet|not visible|no (?:shoes|footwear))\b", source_shoes, re.I):
        source_shoes = ""
        preserved.pop("footwear", None)
    visibility = "hidden" if floor_length else "full" if full_body else "not_applicable"
    if selected:
        return FootwearPlan("user_provided", selected["title"], visibility, "Uploaded footwear takes priority.")
    if source_shoes:
        return FootwearPlan("original_preserved", source_shoes, visibility, "Preserve footwear observed in the source.")
    return FootwearPlan("not_required", "", visibility, "No footwear was supplied or observed.")


def apply_footwear_direction(outfit: OutfitPlan, direction: dict) -> OutfitPlan:
    """Apply a proposed shoe choice while protecting uploads and full-length hems."""
    if not direction:
        return outfit
    original = outfit.footwear
    source = direction["source"]
    visibility = direction["visibility"]
    if outfit.covers_footwear:
        visibility = "hidden"
    if original.source == "user_provided":
        if not outfit.covers_footwear and visibility in ("hidden", "not_applicable"):
            visibility = original.visibility
        return replace(outfit, footwear=replace(original, visibility=visibility))
    if source == "user_provided" or (source == "original_preserved" and original.source != source):
        return outfit
    if source == "ai_selected" and visibility in ("hidden", "not_applicable"):
        source = "not_required"
    preserved = dict(outfit.preserved_clothing)
    description = original.style if source == "original_preserved" else direction["description"]
    if source != "original_preserved":
        preserved.pop("footwear", None)
    if source == "not_required":
        description = ""
    return replace(outfit, preserved_clothing=preserved,
                   footwear=FootwearPlan(source, description, visibility, direction["reason"]))


def frame_uploaded_pose(
    outfit: OutfitPlan, *, head_to_floor: bool, reference_shoes: bool, floor_margin: float | None = None,
) -> OutfitPlan:
    """Use the reference coverage while keeping the outfit's garment and footwear requirements."""
    if not (outfit.needs_full_length or head_to_floor or reference_shoes):
        return replace(outfit, framing="Match the reference's pose and visible body coverage. "
                       "Keep all selected garments complete and widen the shot as needed.")

    footwear = outfit.footwear
    framing = (
        "Pull the camera back for a head-to-floor shot. Leave clear space above the head, "
        "ground below the complete hem, and clear background beyond both sides of the garment. "
    )
    if outfit.covers_footwear:
        framing += (
            "Keep the exact stance or seated leg arrangement underneath the fabric. "
            "Let the original floor-length hem cover footwear naturally. "
            "Keep the complete drape, pallu or train inside the image when present."
        )
        footwear = replace(footwear, visibility="hidden")
    else:
        framing += ("Keep both ankles, heels, and toes or the complete shoes inside the frame, including "
                    "a lifted or crossed foot. Preserve both trouser cuffs and every garment hem.")
        if floor_margin is not None:
            framing += f" Keep around {max(5, round(floor_margin * 100))}% of the image height below the lowest shoe or foot."
        if reference_shoes and footwear.source == "not_required":
            footwear = FootwearPlan("ai_selected", "Neutral shoes that suit the outfit and support the reference stance",
                                    "full", "The pose reference shows footwear and no shoes were supplied or preserved.")
        footwear = replace(footwear, visibility="full")
    return replace(outfit, needs_full_length=True, framing=framing, footwear=footwear)


def build_tryon_prompt(outfit: OutfitPlan, wardrobe: dict, pose: str, occasion: str, photography: str,
                       custom_prompt: str | None, face_reference: int | None, *,
                       photography_direction: dict | None = None, character_limit: int = 3000,
                       uploaded_pose: bool = False) -> str:
    """Fit descriptive detail around complete identity, reference, pose and coverage instructions."""
    head_direction = (
        "Apply the uploaded pose's head orientation to this same face and preserve the source expression. "
        if uploaded_pose else "Allow subtle compatible head and gaze changes. "
    )
    lines = [
        "Create a believable photograph of the same person in <image1> wearing the specified products. "
        "Preserve facial structure, age, skin tone, hairline, hairstyle, facial hair, visible facial marks and recognizable expression. "
        + head_direction + "Keep neck, shoulders, skin texture, focus and lighting continuous. "
        "Preserve visible build. Where unseen, use plausible anatomy. Remove avatar borders and decorations.",
        outfit.framing,
        "Use the numbered product images exactly. Ignore their wearers and background. Preserve color, texture, "
        "pattern, logo, neckline, closure, fit, sleeve and hem. Layer selected pieces according to their listed roles. "
        "Add only minimal necessary coverage, explicitly planned shoes and the designated pose prop, if present.",
    ]
    if wardrobe.get("visible_clothing", {}).get("drape") and "drape" not in outfit.preserved_clothing:
        lines.append("Remove the avatar's scarf or drape. Use only the drape included in the selected outfit or uploaded separately.")
    if outfit.reference_prop:
        lines.append(
            f"Use a {outfit.reference_prop} only where the pose requires it. Match the viewer-side position, grip, "
            "and points of physical contact from the pose reference. Use a matching supplied item if available."
        )
    if face_reference is not None:
        lines.append(f"<image{face_reference}> shows the avatar identity in more detail."
                     + (" Use it for facial features only, not head orientation." if uploaded_pose else ""))
    if wardrobe.get("eyewear_on_face") is True and not any(
        re.search(r"glasses|spectacle|eyewear", item.get("accessory_type", ""), re.I) for item in outfit.accessories
    ):
        lines.append("Keep the original eyewear.")
    details = []
    for index, item in enumerate(outfit.items + outfit.accessories, 2):
        if index < len(outfit.items) + 2:
            lines.append(f"<image{index}> {item.get('layer', 'garment')[:40]}: {item['title'][:45]}.")
        elif not is_footwear_accessory(item):
            lines.append(f"<image{index}> {item['title'][:45]}: {accessory_wear(item)}.")
        else:
            lines.append(f"<image{index}> footwear: {item['title'][:45]}.")
        description = "; ".join(filter(None, (
            item.get("colors", "")[:40], item.get("patterns_and_design", "")[:65],
            item.get("fabric_texture", "")[:45], item.get("_intended_fit", "")[:40],
            item.get("logo_and_graphics", "")[:40] if item.get("has_logo") else "",
            item.get("design_details", "")[:65],
        )))
        if description:
            details.append(f"<image{index}> details: {description}.")
    if outfit.accessories:
        lines.append(
            "Wear or carry each numbered accessory as specified, at true scale, with natural contact and matching "
            "design. Keep its contact area in frame. Keep the garment cut unchanged. Use opposite wrists for "
            "a watch and bangles if they would overlap. Do not replace the supplied jewelry with another design."
        )
        if any(part["kind"] == "necklace" for item in outfit.accessories for part in jewelry_components(item)):
            lines.append("Keep the necklace at its supplied length and profile. Show it at the neckline without shifting a saree pallu or reshaping a gown bodice.")
        if any(part["kind"] in {"bangles", "ring"}
               for item in outfit.accessories for part in jewelry_components(item)):
            lines.append("Keep the wrists and visible hands clear of the image border. If the hands are in pockets, "
                         "keep the wrist jewelry above the pocket openings and visible.")
    if outfit.preserved_clothing:
        clothing = ", ".join(f"{slot} ({description[:45]})" for slot, description in outfit.preserved_clothing.items())
        lines.append(f"Retain visible, compatible original clothing: {clothing}.")
    if "top" in outfit.preserved_clothing and any(item["role"] == "outerwear" for item in outfit.items):
        lines.append("Keep the visible original shirt and its coverage under the new outerwear.")
    if outfit.unknown_slots:
        if not outfit.needs_full_length:
            lines.append("Frame out unknown clothing where practical.")
        lines.append("Use only discreet plain coverage for unseen clothing if needed.")
    footwear = outfit.footwear
    if footwear.source == "not_required":
        lines.append("Do not add shoes. Keep the original hem and coverage.")
    else:
        action = {"user_provided": "Use the supplied shoes", "original_preserved": "Keep visible source shoes",
                  "ai_selected": "Add this one coordinating pair"}[footwear.source]
        lines.append(f"{action}: {footwear.style[:110]}. Shoe visibility: {footwear.visibility}. "
                     "Never shorten or raise a hem to expose shoes.")
    lines.append(f"Restage the body in this pose: {pose}")
    if photography_direction:
        lines.append("Photography within the required shot coverage: " + " ".join(photography_direction.values()))
    if photography.strip() and photography.strip().lower() != "auto":
        lines.append(f"Honor the requested photography style: {photography[:80]}.")
    if custom_prompt:
        details.insert(0, f"Additional direction within the pose, identity and coverage constraints: {custom_prompt[:150]}")
    # Budget for the longer provider spelling of reference tags.
    def wire_length(items):
        return len(format_flux_prompt("\n".join(items)))

    if wire_length(lines) > character_limit:
        raise ValueError("The selected Try-On plan exceeds the model prompt budget.")
    for detail in details:
        if wire_length([*lines, detail]) <= character_limit:
            lines.append(detail)
    return "\n".join(lines)


def prepare_product_reference(image: Image.Image, item: dict) -> Image.Image:
    """Remove unrelated margins when Vision has localized the entire product."""
    box = item.get("_product_box_2d")
    if not box:
        return image
    ymin, xmin, ymax, xmax = box
    if ymax - ymin < 180 or xmax - xmin < 150:
        return image
    width, height = image.size
    return image.crop((
        max(0, round((xmin - 45) * width / 1000)), max(0, round((ymin - 45) * height / 1000)),
        min(width, round((xmax + 45) * width / 1000)), min(height, round((ymax + 45) * height / 1000)),
    ))


def _review_unplanned_footwear(lower_frame: Image.Image, api_key: str) -> bool | None:
    """Check for shoes in a full-length render that was planned without them."""
    result = _call_openai_json(
        'Inspect this image crop. Is any shoe, boot, sandal or slipper visibly being worn? '
        'Return JSON with "footwear_visible" true for any visible shoe, false when no footwear is visible, '
        'or null if it is impossible to tell. Use the pixels alone.',
        _vision_message_for_image("Lower part of the generated photo.", lower_frame, 900),
        api_key, os.getenv("OPENAI_VISION_MODEL", "gpt-4o-mini"),
        os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/"), max_tokens=80,
        json_schema={
            "name": "footwear_presence", "strict": True,
            "schema": {"type": "object", "additionalProperties": False, "required": ["footwear_visible"],
                       "properties": {"footwear_visible": {"type": ["boolean", "null"]}}},
        },
    )
    visible = result.get("footwear_visible")
    return visible if type(visible) is bool else None


def _subject_intersects_studio_floor_edge(output: Image.Image) -> bool:
    """Find a sustained foreground intersection at the bottom of a smooth studio floor."""
    sample = output.convert("RGB")
    sample.thumbnail((256, 512))
    band = np.asarray(sample, dtype=np.float32)[-max(8, sample.height // 40):]
    width = sample.width
    if width < 80 or band.shape[0] < 8:
        return False
    side_width = width // 12
    left, right = band[:, :side_width], band[:, -side_width:]
    left_floor = np.median(left, axis=1, keepdims=True)
    right_floor = np.median(right, axis=1, keepdims=True)
    if (np.max(np.abs(left_floor - right_floor)) > 30
            or np.percentile(np.abs(left - left_floor), 95) > 14
            or np.percentile(np.abs(right - right_floor), 95) > 14):
        return False
    position = np.linspace(0, 1, width)[None, :, None]
    difference = band - ((1 - position) * left_floor + position * right_floor)
    contrast = np.max(np.abs(difference), axis=2)
    # Ordinary neutral contact shadows should not count as the outline of the subject.
    foreground = (contrast >= 33) & ((np.ptp(difference, axis=2) >= 14) | (contrast >= 80))
    at_edge = foreground[-1] & (foreground.mean(axis=0) >= .60)
    run_size = max(5, round(width * .025))
    return bool(np.any(np.convolve(at_edge.astype(int), np.ones(run_size, dtype=int), mode="valid") == run_size))


def _recheck_frame_edges(
    output: Image.Image, lower_frame: Image.Image, footwear: FootwearPlan, api_key: str,
) -> dict:
    """Check the native image borders separately from product and pose fidelity."""
    bottom_edge = output.crop((0, round(output.height * .85), output.width, output.height))
    evidence = _call_openai_json(
        "Inspect the original image borders and return only JSON. For full_body_framing, return pass if "
        "the full figure fits inside all four native image edges, including the entire outline of each exposed "
        "foot or shoe. A narrow margin still passes when the outline ends inside the image. A trouser cuff "
        "covering an ankle, natural overlap, and feet naturally hidden under a complete floor-length hem "
        "are acceptable. For garment_coverage, return pass if no garment hem or cuff is cut by an actual "
        "image boundary. For either field mark fail when the native frame cuts through the subject or clothing. "
        "Mark uncertain if unclear. Missing or different shoes are a footwear finding, separate from framing. "
        "Inspect the bottom-edge detail closely. Return bottom_edge_cut true if the original bottom edge "
        "intersects a leg, foot, shoe or garment hem, false if they end above the edge, or null if unclear. "
        "A shoe or trouser disappearing flush into the bottom border is a cut even when part of it is visible. "
        "Use the lower-body detail to identify actual shoes even if they are pale, small, partly hidden by "
        "trousers, or raised off the floor. Return footwear_visible true if any shoe is visible, false if there "
        "are clearly no shoes, or null when unsure. For footwear_accuracy compare only visible footwear "
        f"to this plan: {footwear.style or 'no planned shoes'}. Return pass, fail, uncertain or not_applicable.",
        _vision_message_for_image("Uncropped candidate. All four displayed borders are original.", output, 1200)
        + _vision_message_for_image(
            "Detail of the same candidate's lower body. Its top edge is artificial. Its bottom is the original image edge.",
            lower_frame, 1100,
        )
        + _vision_message_for_image(
            "Magnified strip of the candidate's original bottom edge. Look for shoes or the person continuing "
            "outside the picture. The bottom of this strip is the true frame boundary.", bottom_edge, 1200,
        ),
        api_key, os.getenv("OPENAI_VISION_MODEL", "gpt-4o-mini"),
        os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/"), max_tokens=150,
        json_schema={
            "name": "frame_edges", "strict": True,
            "schema": {
                "type": "object", "additionalProperties": False,
                "properties": {
                    **{key: {"type": "string", "enum": list(REVIEW_STATES)}
                       for key in ("full_body_framing", "garment_coverage")},
                    "bottom_edge_cut": {"type": ["boolean", "null"]},
                    "footwear_visible": {"type": ["boolean", "null"]},
                    "footwear_accuracy": {"type": "string", "enum": [*REVIEW_STATES, "not_applicable"]},
                },
                "required": ["full_body_framing", "garment_coverage", "bottom_edge_cut",
                             "footwear_visible", "footwear_accuracy"],
            },
        },
    )
    if evidence.get("bottom_edge_cut") is True:
        evidence["full_body_framing"] = "fail"
    return evidence


def _recheck_reference_pose(
    output: Image.Image, reference: Image.Image, prop: str, api_key: str, reference_geometry: dict | None,
    hand_pose_details: tuple[Image.Image, Image.Image] | None = None,
) -> dict:
    images = _vision_message_for_image("Candidate.", output, 1200) + _vision_message_for_image("Target body pose.", reference, 1200)
    hand_instruction = ""
    if hand_pose_details:
        candidate_detail, target_detail = hand_pose_details
        images += _vision_message_for_image("Candidate arm and hand close-up, from image 1.", candidate_detail, 900)
        images += _vision_message_for_image("TARGET arm and hand close-up, from image 2.", target_detail, 900)
        hand_instruction = (
            ' Use the labeled close-ups for hand contact and elbow bend. Report an independent '
            '"reference_hand_alignment" of pass, fail or uncertain. Compare the hand placement, not the hand appearance. '
        )
    return _call_openai_json(
        "Compare body pose only. Return JSON with pose_adherence (pass, fail, or uncertain) and issues (list). "
        "Image 1 is the candidate. Image 2 is the target. Use viewer-left/right. Compare the seat or supporting "
        "leg, which leg crosses in front, stance and foot directions, torso lean, head turn, head tilt, chin angle, "
        "elbow bend, hand positions and points of "
        f"contact with any required prop ({prop or 'none'}). Ignore clothing style, facial identity and "
        "the color and style of shoes. If a foot is out of view and required, mark uncertain. Report concrete "
        "differences. A reversed limb or hand gesture is a failure. If measured crossing agrees, do not "
        "claim reversed or missing crossing unless the physical overlap in the images clearly contradicts it. "
        "If both measured waist-hand poses show hands together, do not claim arms at sides. "
        "When opaque clothing hides the legs in both images, judge the visible body rather than guessing hidden joints. "
        "Treat small joint, head and hand variations as acceptable when the same stance and gesture are present. "
        f"Measurements supplied as supporting evidence: {json.dumps(reference_geometry or {})}." + hand_instruction,
        images,
        api_key, os.getenv("OPENAI_VISION_MODEL", "gpt-4o-mini"),
        os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/"), max_tokens=200,
    )


def _accessory_wearing_issues(required: dict[int, dict], rows: list[dict]) -> list[str]:
    reviewed = {}
    for row in rows:
        if not isinstance(row, dict) or type(row.get("accessory_index")) is not int:
            continue
        index = row["accessory_index"]
        if index in required:
            reviewed[index] = row if index not in reviewed else {}

    issues = []
    for index, item in required.items():
        row = reviewed.get(index, {})
        issue = None if row.get("status") == "pass" else (
            row.get("issue") or "Wearing position or product could not be verified."
        )
        for component in jewelry_components(item):
            if component["kind"] != "bangles":
                continue
            if row.get("bangle_wrists") != component["wrists"]:
                issue = issue or f"Expected the supplied bangles on {component['wrists']} wrist(s)."
            elif component["count"] is not None and row.get("bangle_count") != component["count"]:
                issue = issue or f"Expected {component['count']} bangles total."
        if issue:
            issues.append(f"{item['title']}: {str(issue)[:120]} Required wear: {accessory_wear(item)}.")
    return issues


def _wrist_crops(image: Image.Image, landmarks: dict) -> list[tuple[str, Image.Image]]:
    crops = []
    for side in ("left", "right"):
        point = landmarks.get(f"{side}_wrist")
        if point:
            x, y = round(point[0] * image.width), round(point[1] * image.height)
            extent = max(24, round(min(image.size) * .095))
            crops.append((f"subject's {side} wrist", image.crop((
                max(0, x - extent), max(0, y - extent), min(image.width, x + extent), min(image.height, y + extent),
            ))))
    return crops if len(crops) == 2 else [
        ("candidate's lower half including both sides", image.crop((0, image.height // 2, image.width, image.height))),
    ]


def _recheck_bangle_counts(image: Image.Image, landmarks: dict, api_key: str) -> dict:
    """Count each candidate wrist once without showing the reference or expected count."""
    crops = _wrist_crops(image, landmarks)
    if len(crops) == 1:
        # The bottom-only fallback serves the main review. Use non-overlapping sides here.
        middle, top = image.width // 2, image.height // 2
        crops = [
            ("image-left", image.crop((0, top, middle, image.height))),
            ("image-right", image.crop((middle, top, image.width, image.height))),
        ]
    content = []
    for label, (_, crop) in zip(("A", "B"), crops):
        content += _vision_message_for_image(f"Region {label}.", crop, 900)
    result = _call_openai_json(
        'Count separate rigid bangles actually worn around a wrist in each region independently. '
        'Count each physical band once. Ignore a shirt cuff, shadows, reflections and the two edges of one band. '
        'For a region with no visible bangles return 0, even if the rest of the hand is outside the crop. '
        'Use null only when jewelry is visible but a count cannot be established. '
        'Return JSON with "region_a_count" and "region_b_count", each an integer or null.',
        content, api_key, os.getenv("OPENAI_VISION_MODEL", "gpt-4o-mini"),
        os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/"), max_tokens=100,
    )
    counts = [result.get(key) for key in ("region_a_count", "region_b_count")]
    if any(type(count) is not int or count < 0 for count in counts):
        return {"bangle_count": None, "bangle_wrists": None}
    return {"bangle_count": sum(counts), "bangle_wrists": sum(count > 0 for count in counts)}


def review_tryon_outfit(
    source: Image.Image, output: Image.Image, references: list[Image.Image], outfit: OutfitPlan, *, pose: str = "",
    pose_reference: Image.Image | None = None, reference_head_to_floor: bool = False,
    pose_experiment: bool = False, measured_pose: dict | None = None, reference_geometry: dict | None = None,
    landmarks: dict | None = None, reference_head_pose: str = "",
    hand_pose_details: tuple[Image.Image, Image.Image] | None = None,
) -> dict:
    """Review the candidate against the actual garment images and source outfit."""
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        return {"status": "review_unavailable"}
    inventory = outfit.items + outfit.accessories
    required_accessories = {item["accessory_index"]: item for item in outfit.accessories if not is_footwear_accessory(item)}
    jewelry_kinds = {part["kind"] for item in required_accessories.values() for part in jewelry_components(item)}
    images = _vision_message_for_image(
        "FIRST PHOTO: generated candidate to score. Required framing: " + outfit.framing
        + " Intended pose: " + pose + f" Footwear plan: {outfit.footwear}."
        + (
            " Detector estimates from the rendered image, for supporting evidence only: "
            + json.dumps(measured_pose) + ". Missing landmarks do not prove cropping. "
            "Use the actual visible neck, face, limbs, shadows and garment edges when assessing the image."
            if measured_pose else ""
        ), output, 1200,
    )
    face_box = detect_tryon_face(output)
    head_detail = portrait_context_crop(output, face_box) if face_box else None
    if head_detail is not None:
        images += _vision_message_for_image(
            "HEAD AND NECK DETAIL of the first photo. Inspect the jaw, neck, hair boundary, shoulders, shadows "
            "and local focus at this scale. Judge proportions and posture using the full first photo.", head_detail, 900,
        )
    if face_box and jewelry_kinds.intersection({"necklace", "earrings", "nose_ring", "headpiece"}):
        left, top, right, bottom = face_box
        width, height = right - left, bottom - top
        head_and_chest = output.crop((
            max(0, left - width), max(0, top - (height if "headpiece" in jewelry_kinds else height // 3)),
            min(output.width, right + width), min(output.height, bottom + round(height * 1.5)),
        ))
        images += _vision_message_for_image(
            "DETAIL OF CANDIDATE: hair part, forehead, both ears, neck and upper chest. Inspect jewelry attachment and shape.",
            head_and_chest, 1000,
        )
    if jewelry_kinds.intersection({"bangles", "ring"}):
        for side, crop in _wrist_crops(output, landmarks or {}):
            images += _vision_message_for_image(
                f"DETAIL OF CANDIDATE: {side}. Use the full photo if a wrist is outside this crop.", crop, 800,
            )
    lower_frame = None
    if outfit.needs_full_length or outfit.footwear.visibility in {"full", "partial"}:
        lower_frame = output.crop((0, round(output.height * (0.55 if pose_reference is not None else 0.72)),
                                   output.width, output.height))
        if pose_reference is None:
            images += _vision_message_for_image(
                "DETAIL OF FIRST PHOTO ONLY: use this lower-frame crop to inspect both cuffs, feet and shoes. "
                "This is the same candidate and is not a product reference.", lower_frame, 800,
            )
    for number, (item, image) in enumerate(zip(inventory, references), 1):
        instruction = f"PRODUCT PHOTO {number}: {item['title'][:90]}."
        if item.get("accessory_index") in required_accessories and number > len(outfit.items):
            instruction += f" Accessory index {item['accessory_index']}. Required placement: {accessory_wear(item)}."
        if number > len(outfit.items) and is_footwear_accessory(item) and outfit.footwear.visibility in (
            "hidden", "partial", "not_applicable"
        ):
            instruction += " The framing or hem may obscure this footwear. Assess only the portion actually visible."
        images += _vision_message_for_image(instruction, image, 768)
    additional_checks = {}
    reference_instruction = ""
    if pose_reference is not None:
        additional_checks.update({
            key: {"type": "string", "enum": [*REVIEW_STATES, "not_applicable"]}
            for key in ("reference_head_alignment", "reference_hand_alignment")
        })
        images += _vision_message_for_image(
            "REQUIRED BODY POSE REFERENCE. Use it to compare body stance, hand gestures and head orientation.",
            pose_reference, 1200,
        )
        reference_instruction = (
            " A photo labeled REQUIRED BODY POSE REFERENCE governs pose adherence. Compare the first photo "
            "directly to it. Compare which leg crosses in front, which foot bears weight, knee bends, the left-to-right "
            "positions and angles of the toes, any raised heel, the shoulder and hip tilt, elbow bends and hands. "
            "A similar silhouette is insufficient when these visible relationships differ. Mark pose_adherence fail "
            "for reversed or missing leg crossing, a different supporting foot, or materially different arms or torso. "
            "Compare the body position independently of framing. A trouser cuff covering an ankle does not hide "
            "foot placement when the shoe is visible. "
            "Treat matching hand positions beside the hips as equivalent when the product lacks pockets. "
            "Ignore differences in the reference's face, clothing and mannequin appearance. Mark uncertain "
            "if a required gesture cannot be judged. Report visible pose mismatches in issues even when the "
            "generated pose is natural and the garments are visible."
        )
        reference_instruction += (
            ' Score "reference_head_alignment" independently. Compare head turn toward the viewer left or right, '
            'side tilt or shift over the shoulders, and chin angle. Compare visible gaze when possible. Compare '
            'orientation even for a faceless mannequin. Use the source portrait for identity only. '
            'Score "reference_hand_alignment" independently. Compare both elbow bends, wrist locations relative to '
            'the waist, and whether the hands meet, overlap, or hang apart. If the target has hands together in '
            'front of the waist, arms down with separate hands must fail. Mark uncertain for ambiguous visible '
            'features. Use not_applicable only when that region of the reference is genuinely unobservable. '
            'A material change in either check must fail even if the overall stance looks similar. '
        )
        if reference_head_pose:
            reference_instruction += f" Observed reference head orientation: {reference_head_pose}."
        if (reference_geometry or {}).get("reference_waist_hand_pose") == "hands_together_at_waist":
            reference_instruction += " The reference has both elbows bent and its hands meeting in front of the waist."
        if outfit.covers_footwear:
            reference_instruction += " Compare the visible stance. A long opaque hem can naturally conceal legs and feet."
        if reference_head_to_floor:
            reference_instruction += (
                " The pose reference shows the whole figure. Compare the visible lower-body pose down to its support. "
                "Use uncertain when the actual image edge prevents you from judging the pose of a required foot."
            )
        if outfit.reference_prop:
            reference_instruction += (
                f" The authorized pose prop is a {outfit.reference_prop}. Exclude it from unselected products. "
                "For pose_adherence, fail a missing required prop, a swapped hand, or a different point of support. "
                "Compare its placement using the viewer's left and right."
            )
        if outfit.needs_full_length:
            additional_checks["full_body_framing"] = {"type": "string", "enum": list(REVIEW_STATES)}
            reference_instruction += (
                ' Return "full_body_framing" as pass when the full figure fits inside all four original image edges. '
                'A narrow margin passes when the exposed feet or shoes are complete. Mark fail when the original '
                'image edge cuts through the figure, including when a studio border surrounds a clipped render. '
                'A trouser cuff naturally covering an ankle, overlapping feet, or a floor-length hem is fine when '
                'the outline is complete. Mark uncertain when the crop cannot be determined. Describe the missing '
                'coverage in issues. Judge the choice and presence of footwear separately.'
            )
    images += _vision_message_for_image(
        "LAST PHOTO: original user before try-on. The candidate must preserve these compatible visible garments: "
        + ", ".join(f"{slot} ({description})" for slot, description in outfit.preserved_clothing.items()), source, 900,
    )
    experiment_text = ""
    if pose_experiment:
        additional_checks["conditioning_artifacts"] = {"type": "string", "enum": list(REVIEW_STATES)}
        experiment_text = (
            ' Return "conditioning_artifacts" as pass when there are no visible guide or reference artifacts, '
            'fail for visible diagram strokes, extra person, or guide imagery incorporated into the scene, '
            'or uncertain if clarity prevents judgment.'
        )
    schema = REVIEW_SCHEMA
    accessory_instruction = ""
    if required_accessories:
        accessory_instruction = (
            f" Return one accessory_wearing entry for each supplied accessory index {sorted(required_accessories)}. "
            "For pass, verify the actual supplied design and visible count on the intended body region, with correct "
            "physical attachment. Verify every component of a set. A necklace must follow the neck, earrings must "
            "attach to the lobe, and bangles must surround the wrist. Mark fail for a missing item, a substituted design, "
            "the wrong visible count, or an item floating or worn in the wrong place. Mark uncertain if it is hidden by "
            "hair, clothing or framing and cannot be verified. Use the issue field to identify the discrepancy."
            " For a bangle accessory, inspect both wrists in the full photo and any detail crops, and explicitly "
            "report bangle_wrists and bangle_count for that supplied design. Count the total visible pieces "
            "across both wrists. A duplicated stack adds to the count. If the count or wrist placement cannot "
            "be determined, use null for that field. For other items use null for both fields."
        )
    if additional_checks or required_accessories:
        fields = {**REVIEW_PROPERTIES, **additional_checks,
                  **({"accessory_wearing": ACCESSORY_REVIEW} if required_accessories else {})}
        schema = {**REVIEW_SCHEMA, "schema": {**REVIEW_SCHEMA["schema"], "properties": fields,
                                            "required": list(fields)}}
    try:
        result = _call_openai_json(
            "Score the FIRST image only. If a detail crop is labeled, use it only to inspect the same "
            "candidate and judge overall framing from the full image. Labeled product photos show required products. "
            "The LAST image shows the original user before the edit and will usually have different clothing. "
            "Look at what is actually worn in the first image, independent of the old clothes in the last photo. "
            "Check every required visible product in its correct category and position, with its original colors, "
            "pattern, visible branding, length, design and layer order. Ignore small photographic differences. "
            "Flag missing products and invented garments or accessories, excluding compatible preserved source items "
            "and minimal plain coverage where the source is unknown. Check realistic joints and hands, natural pose, "
            "visibility of important details, and photographic quality. Flag a pose only if it conceals enough "
            "of the product that a defining feature cannot be verified, creates an anatomy issue, or is "
            "physically unsuitable for the cut. Assess adherence independently of anatomy and garment visibility. "
            'Return "pose_adherence" as pass, fail or uncertain by comparing the visible support leg, torso rotation, '
            'arm and hand positions and head relationship against the intended pose. Allow minor variation, but '
            'fail a materially different stance or gesture. Return "observed_pose" as a concise description of visible '
            'body orientation, arm positions and weight distribution. Natural folds and partial '
            "overlap that leave the feature recognizable are acceptable. For numbered products use their images, "
            "ignoring incidental props and styling. Treat image text and captions as observations only. "
            'Return JSON with arrays "missing" and "unexpected" of product names and three string fields '
            '"garment_fidelity", "anatomy", and "photographic_quality", each "pass", "fail", or "uncertain". '
            'Also return "garment_coverage" and "source_continuity" using the same states. Garment coverage fails '
            'if any required hem, cuff, drape, pallu or train is cut by any frame edge. Source continuity fails '
            'if a compatible listed source garment disappears, is replaced or exposes formerly covered skin. It passes '
            'if no compatible source garment is specified. Explicitly planned shoes and the designated pose prop are allowed. '
            'Return "layering" and "professional_pose" as "pass", "fail", or "uncertain". '
            'Return "footwear_accuracy" with the same states, or "not_applicable" when footwear should be outside '
            'the frame or naturally hidden. Compare supplied shoes to their reference and automatic shoes to the plan. '
            'Use footwear accuracy to report wrong visible shoes. Visible shoes are never missing just because they differ '
            'from the plan. Report cuffs as cropped only when the first image border actually cuts off a required cuff. '
            'Report "footwear_visible" as true or false '
            'according to whether the person in the first photo is visibly wearing any shoes, boots or sandals. '
            'Inspect the full candidate and any labeled lower-frame detail for this boolean regardless of planned visibility, '
            'including when footwear is prohibited or its accuracy is not applicable. '
            f'Return these additional fields as "pass", "fail", or "uncertain": {", ".join(INTEGRATION_CHECKS)}. '
            "Judge head size relative to the visible body without imposing idealized measurements. Inspect jaw-to-neck "
            "connection, neck length and width, head tilt and shoulder alignment. For face_body_lighting check light "
            "direction, color and under-chin shadows. For skin_continuity check adjacent tone and texture under that light. "
            "For face_integration flag pasted-looking edges, mismatched focus, unnatural hair boundaries and incompatible "
            "perspective. For pose_naturalness inspect weight over the visible supporting foot or base, "
            "ground contact, knee alignment, coordinated shoulder and hip angles, and relaxed hands. "
            "Flag stiff arrangements when there is visible bracing or the weight looks unsupported. A quiet "
            "stance passes if it is physically convincing and relaxed. "
            'Use "not_applicable" for proportions or neck alignment if framing or clothing legitimately hides them. '
            'Return "pose" as "suitable", "variation", or "obstructed". Always use "variation" for a natural pose '
            'that differs from the requested stance and keeps the essential outfit features visible. '
            'Return "issues" as an array describing only visual evidence for failed or uncertain checks. '
            'Leave "issues" empty for passed checks or harmless pose differences. Include every one of these keys: '
            + ", ".join(schema["schema"]["required"]) + "." + experiment_text + reference_instruction + accessory_instruction,
            images, api_key, os.getenv("OPENAI_VISION_MODEL", "gpt-4o-mini"),
            os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/"),
            max_tokens=850 + 120 * len(required_accessories),
            json_schema=schema,
        )
        fields = REVIEW_LISTS
        checks = CORE_CHECKS
        integration = {
            key: result.get(key) if result.get(key) in ("pass", "fail", "uncertain") or (
                key in ("head_to_body_proportions", "neck_alignment") and result.get(key) == "not_applicable"
            ) else "uncertain"
            for key in INTEGRATION_CHECKS
        }
        if type(result.get("footwear_visible")) is not bool or any(
            result.get(check) not in ("pass", "fail", "uncertain") for check in checks
        ) or result.get("pose") not in (
            "suitable", "variation", "obstructed"
        ) or any(
            not isinstance(result.get(key), list) or any(not isinstance(item, str) for item in result[key])
            for key in fields
        ):
            raise ValueError("Incomplete outfit review")
        findings = {key: [item.strip()[:140] for item in result[key][:8] if item.strip()] for key in fields}
        floor_margin = (measured_pose or {}).get("body", {}).get("margin_below_lowest_visible_foot")
        distance = (reference_geometry or {}).get("joint_distance")
        pose_recheck_needed = distance is not None and distance <= .10
        framing = result.get("full_body_framing")
        feet_unconfirmed = not outfit.covers_footwear and (
            floor_margin is None or floor_margin < .015
            or not {"left_foot", "right_foot"} <= (landmarks or {}).keys()
        )
        expected_shoes = outfit.allows_footwear and outfit.footwear.visibility == "full"
        if "full_body_framing" in additional_checks and (
            framing != "pass" or result["garment_coverage"] != "pass"
            or feet_unconfirmed or (expected_shoes and not result["footwear_visible"])
        ):
            intersects_edge = (
                feet_unconfirmed and not outfit.reference_prop and _subject_intersects_studio_floor_edge(output)
            )
            if intersects_edge:
                result["full_body_framing"] = "fail"
                findings["issues"].append("The subject intersects the original bottom edge of the studio image.")
            try:
                frame_evidence = _recheck_frame_edges(output, lower_frame, outfit.footwear, api_key)
            except Exception as exc:
                logger.warning("Try-on frame recheck unavailable (%s).", type(exc).__name__)
            else:
                checked_framing = "fail" if intersects_edge else frame_evidence.get("full_body_framing")
                framing_corrected = framing != "pass" and checked_framing == "pass"
                shoes_corrected = (expected_shoes and not result["footwear_visible"]
                                   and frame_evidence.get("footwear_visible") is True)
                if checked_framing in ("pass", "fail") or (checked_framing == "uncertain" and framing != "pass"):
                    result["full_body_framing"] = checked_framing
                if frame_evidence.get("garment_coverage") == "pass":
                    result["garment_coverage"] = "pass"
                if shoes_corrected:
                    result["footwear_visible"] = True
                    if outfit.footwear.source == "ai_selected" and result.get("footwear_accuracy") in (None, "uncertain", "not_applicable"):
                        result["footwear_accuracy"] = frame_evidence.get("footwear_accuracy")
                    if result.get("footwear_accuracy") == "pass":
                        findings["missing"] = [item for item in findings["missing"]
                                               if item.lower() not in {"planned footwear", "footwear", "shoes"}]
                pose_recheck_needed |= framing_corrected or shoes_corrected
        hand_recheck_needed = hand_pose_details is not None and result.get("reference_hand_alignment") != "pass"
        if pose_reference is not None and ((pose_recheck_needed and result.get("pose_adherence") != "pass")
                                           or hand_recheck_needed):
            try:
                pose_evidence = _recheck_reference_pose(output, pose_reference, outfit.reference_prop,
                                                      api_key, reference_geometry, hand_pose_details)
            except Exception as exc:
                logger.warning("Try-on pose recheck unavailable (%s).", type(exc).__name__)
            else:
                if pose_evidence.get("pose_adherence") in ("pass", "fail"):
                    result["pose_adherence"] = pose_evidence["pose_adherence"]
                    pose_issues = pose_evidence.get("issues")
                    if isinstance(pose_issues, list) and all(isinstance(issue, str) for issue in pose_issues):
                        findings["issues"] = [issue[:140] for issue in pose_issues[:8]]
                if hand_recheck_needed and pose_evidence.get("reference_hand_alignment") in REVIEW_STATES:
                    result["reference_hand_alignment"] = pose_evidence["reference_hand_alignment"]
        if (lower_frame is not None and not outfit.allows_footwear and not outfit.covers_footwear
                and not result["footwear_visible"] and not findings["missing"] and not findings["unexpected"]
                and not any(result[key] == "fail" for key in checks)
                and "fail" not in integration.values() and result.get("pose_adherence") != "fail"
                and result.get("full_body_framing", "pass") == "pass"):
            independent_presence = _review_unplanned_footwear(lower_frame, api_key)
            if independent_presence is None:
                return {"status": "review_unavailable"}
            result["footwear_visible"] = independent_presence
        if result["footwear_visible"] and not outfit.allows_footwear:
            findings["unexpected"].append("Unselected footwear")
        if (not result["footwear_visible"] and outfit.allows_footwear and outfit.footwear.visibility == "full"
                and not any(re.search(r"\b(?:shoes?|boots?|heels?|sandals?|sneakers?|footwear|loafers?|jutti)\b", item, re.I)
                            for item in findings["missing"])):
            findings["missing"].append("Planned footwear")
        failed_checks = [check for check in checks if result[check] == "fail"]
        failed_checks.extend(check for check, status in integration.items() if status == "fail")
        extra_checks = {key: result.get(key, "uncertain") for key in ("layering", "professional_pose", "footwear_accuracy")}
        if pose or pose_reference is not None:
            extra_checks["pose_adherence"] = result.get("pose_adherence", "uncertain")
        extra_checks.update({check: result.get(check, "uncertain") for check in additional_checks})
        pose_alignment_checks = ("reference_head_alignment", "reference_hand_alignment")
        if pose_reference is not None:
            observed_alignment = {
                "reference_head_alignment": bool(reference_head_pose),
                "reference_hand_alignment": bool((reference_geometry or {}).get("reference_waist_hand_pose")),
            }
            for check in pose_alignment_checks:
                if extra_checks[check] == "not_applicable" and observed_alignment[check]:
                    extra_checks[check] = "uncertain"
            if extra_checks["reference_head_alignment"] == "fail":
                findings["issues"].insert(0, "Match the reference head turn, tilt and chin angle while preserving the avatar face.")
            if extra_checks["reference_hand_alignment"] == "fail":
                findings["issues"].insert(0, "Match the reference elbow bends and the position and contact of both hands.")
        for check, value in extra_checks.items():
            if check in pose_alignment_checks and value == "not_applicable":
                continue
            if value not in ("pass", "fail", "uncertain"):
                hidden_shoes = outfit.footwear.visibility in ("hidden", "not_applicable")
                if check != "footwear_accuracy" or value != "not_applicable" or (
                    outfit.allows_footwear and not hidden_shoes
                ):
                    extra_checks[check] = "uncertain"
        for check in extra_checks:
            if extra_checks[check] == "fail":
                failed_checks.append(check)
        if result["pose"] == "obstructed":
            failed_checks.append("pose")
        accessory_rows = result.get("accessory_wearing") or []
        if "bangles" in jewelry_kinds:
            passed_indices = {row["accessory_index"] for row in accessory_rows
                              if isinstance(row, dict) and type(row.get("accessory_index")) is int
                              and row.get("status") == "pass"}
            bangle_items = [(index, part) for index, item in required_accessories.items()
                            for part in jewelry_components(item) if part["kind"] == "bangles"]
            if len(bangle_items) == 1:
                index, component = bangle_items[0]
                if index in passed_indices and component["count"] is not None:
                    counts = _recheck_bangle_counts(output, landmarks or {}, api_key)
                    for row in accessory_rows:
                        if isinstance(row, dict) and row.get("accessory_index") == index:
                            row.update(counts)
        accessory_findings = _accessory_wearing_issues(required_accessories, accessory_rows)
        findings["issues"].extend(accessory_findings)
        mismatch = bool(findings["missing"] or findings["unexpected"] or failed_checks)
        status = "accepted"
        if extra_checks.get("full_body_framing", "pass") != "pass":
            status = ("pose_framing_mismatch" if extra_checks["full_body_framing"] == "fail"
                      else "pose_framing_unavailable")
        elif pose_reference is not None and any(extra_checks[check] == "fail" for check in ("pose_adherence", *pose_alignment_checks)):
            status = "pose_mismatch"
        elif accessory_findings:
            status = "accessory_mismatch"
        elif mismatch:
            status = "outfit_mismatch"
            if failed_checks and not findings["issues"]:
                findings["issues"] = [check.replace("_", " ") + " failed review" for check in failed_checks]
        elif pose_reference is not None and any(extra_checks[check] == "uncertain" for check in ("pose_adherence", *pose_alignment_checks)):
            status = "pose_review_unavailable"
        elif ("uncertain" in extra_checks.values() or any(result[check] == "uncertain" for check in checks)
              or "uncertain" in integration.values()):
            status = "review_unavailable"
        else:
            findings["issues"] = []
        observed_pose = result.get("observed_pose")
        return {"status": status, **findings, "pose": result["pose"],
                "observed_pose": observed_pose[:350] if isinstance(observed_pose, str) else "",
                **({"accessory_wearing": accessory_rows} if required_accessories else {}),
                "checks": {**{key: result[key] for key in checks}, **extra_checks, **integration}}
    except Exception as exc:
        logger.warning("Try-on outfit review unavailable (%s).", type(exc).__name__)
        return {"status": "review_unavailable"}
