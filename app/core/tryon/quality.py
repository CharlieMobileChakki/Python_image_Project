"""Internal outfit instructions and image-based quality review for Seedream Try-On."""
from dataclasses import dataclass, replace
import json
import logging
import os
import re

import numpy as np
from PIL import Image

from app.integrations.flux1.client import format_flux_prompt
from app.core.tryon.accessories import accessory_wear, jewelry_components
from app.core.tryon.stylist import (
    _call_openai_json,
    _has_floor_length_garment,
    _layer_slot,
    _vision_message_for_image,
    detect_tryon_face,
    is_footwear_accessory,
)
from app.core.tryon.identity import portrait_context_crop

from .prompts import verification
from .prompts.outfit import FootwearPlan, OutfitPlan
from .prompts.generation import build_tryon_prompt
from .prompts.verification import (
    INTEGRATION_CHECKS,
    CORE_CHECKS,
    REVIEW_LISTS,
    REVIEW_STATES,
    ACCESSORY_REVIEW,
    OPTIONAL_EVIDENCE,
    REVIEW_PROPERTIES,
    REVIEW_SCHEMA,
)

logger = logging.getLogger(__name__)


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
    if full_body and not floor_length:
        return FootwearPlan(
            "ai_selected",
            "A coordinated, realistic pair of shoes that suits the garment, occasion, and avatar",
            visibility,
            "Full-body outfit with visible feet; add appropriate footwear.",
        )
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
        verification.FOOTWEAR_PROMPT,
        _vision_message_for_image("Lower part of the generated photo.", lower_frame, 900),
        api_key, os.getenv("OPENAI_VISION_MODEL", "gpt-4o-mini"),
        os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/"), max_tokens=80,
        json_schema={
            "name": "footwear_presence", "strict": True,
            "schema": {"type": "object", "additionalProperties": False, "required": ["footwear_visible"],
                       "properties": {"footwear_visible": {"type": ["boolean", "null"]}}},
        },
        stage="footwear_review",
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
        verification.frame_review_prompt(footwear),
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
        stage="frame_review",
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
        verification.pose_review_prompt(hand_instruction, prop, reference_geometry),
        images,
        api_key, os.getenv("OPENAI_VISION_MODEL", "gpt-4o-mini"),
        os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/"), max_tokens=200,
        stage="pose_review",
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
        verification.BANGLE_COUNT_PROMPT,
        content, api_key, os.getenv("OPENAI_VISION_MODEL", "gpt-4o-mini"),
        os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/"), max_tokens=100,
        stage="bangle_count_review",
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
        instruction = verification.product_instruction(number, item, required_accessories, outfit)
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
        reference_instruction = verification.reference_checks(
            outfit, reference_head_pose, reference_geometry, reference_head_to_floor,
        )
        if outfit.needs_full_length:
            additional_checks["full_body_framing"] = {"type": "string", "enum": list(REVIEW_STATES)}
    images += _vision_message_for_image(
        "LAST PHOTO: original user before try-on. The candidate must preserve these compatible visible garments: "
        + ", ".join(f"{slot} ({description})" for slot, description in outfit.preserved_clothing.items()), source, 900,
    )
    experiment_text = ""
    if pose_experiment:
        additional_checks["conditioning_artifacts"] = {"type": "string", "enum": list(REVIEW_STATES)}
        experiment_text = verification.CONDITIONING_CHECKS
    schema = REVIEW_SCHEMA
    accessory_instruction = ""
    if required_accessories:
        accessory_instruction = verification.accessory_checks(required_accessories)
    if additional_checks or required_accessories:
        fields = {**REVIEW_PROPERTIES, **additional_checks,
                  **({"accessory_wearing": ACCESSORY_REVIEW} if required_accessories else {})}
        schema = {**REVIEW_SCHEMA, "schema": {**REVIEW_SCHEMA["schema"], "properties": fields,
                                            "required": list(fields)}}
    try:
        result = _call_openai_json(
            verification.outfit_review_prompt(schema, experiment_text, reference_instruction, accessory_instruction),
            images, api_key, os.getenv("OPENAI_VISION_MODEL", "gpt-4o-mini"),
            os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/"),
            max_tokens=850 + 120 * len(required_accessories),
            json_schema=schema,
            stage="outfit_review",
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
                # Do not let a language-model recheck overwrite contradictory
                # landmark or head/hand evidence from the supplied pose.
                geometry_rejected = result.get("pose_adherence") == "fail"
                if pose_evidence.get("pose_adherence") in ("pass", "fail") and not geometry_rejected:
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
