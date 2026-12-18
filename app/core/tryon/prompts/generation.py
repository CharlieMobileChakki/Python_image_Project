from __future__ import annotations

import re
from typing import Any

from app.integrations.flux1.client import format_flux_prompt
from ..accessories import accessory_wear, jewelry_components
from .pose import _determine_dynamic_pose, _determine_photography_style, _has_floor_length_garment

from .outfit import OutfitPlan


def build_tryon_prompt(outfit: OutfitPlan, wardrobe: dict, pose: str, occasion: str, photography: str,
                       custom_prompt: str | None, face_reference: int | None, *,
                       photography_direction: dict | None = None, character_limit: int = 3000,
                       uploaded_pose: bool = False) -> str:
    """Fit descriptive detail around complete identity, reference, pose and coverage instructions."""
    from ..stylist import is_footwear_accessory

    head_direction = (
        "Apply the uploaded pose's head orientation to this same face and preserve the source expression. "
        if uploaded_pose else "Allow subtle compatible head and gaze changes. "
    )
    lines = [
        "Create a believable photograph of the same person in <image1> wearing the specified products. "
        "Preserve this exact person's recognizable identity, age, skin tone, hairline, hairstyle, facial hair, visible facial marks, glasses and expression. Do not substitute a different person, mannequin, or blank face. "
        "Give the face a clean, naturally polished finish: reduce temporary blemishes and harsh shine while retaining pores and real skin texture. A subtly leaner look with gently defined cheeks and jaw is welcome, but keep the person's distinctive proportions and avoid hollow cheeks, a sharp V-shaped jaw, or a different identity. "
        + head_direction + "Keep neck, shoulders, skin texture, focus and lighting continuous. "
        "Preserve visible build. Where unseen, use plausible anatomy. Remove avatar borders and decorations.",
        outfit.framing,
        "Use EVERY numbered garment reference listed below exactly once in its stated role; do not omit, substitute, merge, or invent any selected item. Ignore garment-photo wearers and backgrounds. Replace the avatar's original clothing wherever a selected garment covers that body area. Preserve each product's color, texture, "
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
    if any(item.get("role") == "headwear" for item in outfit.items):
        lines.append("Wear each selected headwear item on the avatar's head in its culturally and physically correct wrapped position. Keep the original face, glasses, and hairline visible and unchanged.")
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
        # Keep baseline requests inside Flux's 3K prompt cap while preserving the
        # identity, framing, garment references, footwear policy, and pose cues.
        compact = [
            "Photograph the same person in <image1>; preserve recognizable face, age, skin tone, hair, facial hair, glasses, and expression. Keep natural skin texture and proportions.",
            outfit.framing[:500],
            "Use every numbered garment reference exactly once in its stated role. Ignore the garment photo wearer. Preserve each item's color, print, embroidery, cut, neckline, sleeves, and hem; replace covered source clothing. Do not invent extra garments.",
        ]
        if face_reference is not None:
            compact.append(f"<image{face_reference}> is a face identity reference only.")
        for index, item in enumerate(outfit.items + outfit.accessories, 2):
            kind = item.get("layer", "garment") if index < len(outfit.items) + 2 else "accessory"
            compact.append(f"<image{index}> {kind}: {item.get('title', 'selected item')[:55]}.")
        if outfit.footwear.source != "not_required":
            compact.append(f"{outfit.footwear.visibility}. Do not shorten or raise a long hem to expose shoes.")
        compact.append("Pose: " + pose[:550])
        if photography_direction:
            compact.append("Photo: " + " ".join(photography_direction.values())[:220])
        if photography.strip() and photography.strip().lower() != "auto":
            compact.append(f"Style: {photography[:60]}.")
        if custom_prompt:
            compact.append(f"Extra direction: {custom_prompt[:100]}.")
        if wire_length(compact) > character_limit:
            compact[-1] = compact[-1][: max(0, character_limit // 8)]
        if wire_length(compact) > character_limit:
            compact = compact[:3] + compact[3:-1] + ["Pose: match the full-body pose reference; keep the whole figure in frame."]
        lines = compact
    if wire_length(lines) > character_limit:
        raise ValueError("The selected Try-On plan exceeds the model prompt budget.")
    for detail in details:
        if wire_length([*lines, detail]) <= character_limit:
            lines.append(detail)
    return "\n".join(lines)


def build_qwen_tryon_prompt(
    avatar_summary: str,
    selected_garments: list[dict[str, Any]],
    selected_accessories: list[dict[str, Any]],
    occasion: str = "smart_casual",
    custom_prompt: str | None = None,
    avatar_gender: str = "unknown",
    forensic_face_details: str = "",
    photography_style: str = "auto",
    pose_preference: str = "auto",
    pose_variant: int = 0,
    pose_direction: str | None = None,
    eyewear_on_face: bool | None = None,
    compact: bool = False,
) -> tuple[str, int]:
    """Build crisp, identity-anchored `<image1>`, `<image2>`, ... multi-image Qwen-2.1 prompt."""
    from ..stylist import (
        MAX_TRYON_CONDITION_IMAGES, _BAG_TERMS, _DRAPE_HINTS, _describe_model_gender,
        _has_bag_reference, plan_tryon_base_layers,
    )

    outerwear_entries = []
    inner_top_entries = []
    neckwear_entries = []
    for index, garment in enumerate(selected_garments, start=2):
        tag = f"<image{index}>"
        role = garment["role"]
        if role == "outerwear":
            outerwear_entries.append((tag, garment))
        elif role == "top":
            inner_top_entries.append((tag, garment))
        elif role == "neckwear":
            neckwear_entries.append((tag, garment))

    has_tie = bool(neckwear_entries)
    tie_tag, tie_g = neckwear_entries[0] if has_tie else (None, None)

    layering_directive = ""
    if outerwear_entries and inner_top_entries:
        outer_tag, outer_g = outerwear_entries[0]
        inner_tag, inner_g = inner_top_entries[0]
        layering_directive = (
            f"Layer the selected {outer_g['title']} from {outer_tag} over the selected {inner_g['title']} from {inner_tag}. "
            "Preserve each item's visible construction, neckline, original fastening and colors. "
            "Reproduce only the selected layers from their designated references."
        )
    elif outerwear_entries and not any(g["role"] == "full_outfit" for g in selected_garments):
        layering_directive = "Style the supplied outerwear as the only torso garment. Frame and pose it for modest coverage."

    if has_tie and inner_top_entries:
        inner_tag, inner_g = inner_top_entries[0]
        layering_directive += (
            f" Style the selected {tie_g['title']} from {tie_tag} with {inner_g['title']} from {inner_tag} "
            "using the existing neckline and closure."
        )

    garment_clauses: list[str] = []
    next_tag_idx = 2
    for g in selected_garments:
        tag = f"<image{next_tag_idx}>"
        next_tag_idx += 1

        # 1. Exact Fabric Texture & Weave Specification
        tex = g.get("fabric_texture") or g.get("fabric_type") or "authentic textile fabric"
        finish = g.get("surface_finish", "")
        finish_str = f", surface finish: {finish}" if finish else ""
        stitch = g.get("stitching_and_hardware", "")
        stitch_str = f"; construction & stitching: {stitch}" if stitch else ""

        # 2. Strict Logo / Brand Mark Rule (Preserve existing logo, forbid hallucinating absent logo)
        has_logo = g.get("has_logo", False)
        logo_details = (g.get("logo_and_graphics") or "").strip()
        if has_logo and logo_details and "strictly none" not in logo_details.lower():
            logo_instruction = (
                f"EXACT LOGO / GRAPHIC LOCK & EMBLEM INTEGRITY: Replicate the EXACT {logo_details} shown on {tag} "
                f"at its exact chest/sleeve position, scale, proportions, and authentic colors without altering, mutating, moving, or redesigning the logo/graphics. "
                f"Render sharp, crisp, vector-like precision on all badges, club crests, sponsor typography, and sleeve stripes — strictly avoid melted lettering, illegible gibberish, distorted crest crowns, or bleeding pigment."
            )
        else:
            logo_instruction = (
                f"STRICTLY ZERO LOGOS / UNBRANDED: Do NOT add, invent, or hallucinate any logo or brand text on {g['title']}. "
                "Unbranded does NOT mean plain fabric: preserve all observed embroidery, woven motifs, prints and decorative borders."
            )

        g_colors = g.get("colors") or "authentic original colors"
        g_patterns = g.get("patterns_and_design") or "authentic silhouette and cut"
        g_title = g.get("title") or f"Garment ({g.get('role', 'apparel')})"
        g_role = g.get("role", "apparel")

        if g_role == "headwear":
            garment_clauses.append(
                f"Wear the authentic {g_title} from {tag} correctly on the model's head as headwear, preserving its exact wrap, folds, color and silhouette: "
                f"colors {g_colors}; design: {g_patterns}. EXACT FABRIC TEXTURE LOCK: {tex}{finish_str}{stitch_str}. {logo_instruction}"
            )
        elif g_role == "drape":
            garment_clauses.append(
                f"Drape the authentic {g_title} from {tag} gracefully across the model's shoulder and cascading down over the arm and side: "
                f"colors {g_colors}; silhouette & drape: {g_patterns}. "
                f"EXACT FABRIC TEXTURE LOCK: Faithfully reproduce the authentic physical textile weave of {tag} — {tex}{finish_str}{stitch_str}. "
                f"Render authentic fluid folds, sheer luster, and embroidered border trims. Do NOT omit or drop this drape. {logo_instruction}"
            )
        elif g_role == "neckwear":
            garment_clauses.append(
                f"Style the authentic {g_title} from {tag} at the model's neck: "
                f"colors {g_colors}; tailored knot at the throat with the reference drape. "
                f"EXACT FABRIC TEXTURE LOCK: Faithfully reproduce the authentic textile weave of {tag} — {tex}{finish_str}{stitch_str}. "
                f"{logo_instruction}"
            )
        else:
            garment_clauses.append(
                f"Dress the model's {g_role} EXCLUSIVELY in the EXACT {g_title} shown in {tag}: "
                f"colors {g_colors}; silhouette & cut: {g_patterns}. "
                f"EXACT FABRIC TEXTURE LOCK: Faithfully reproduce the authentic physical textile weave of {tag} — {tex}{finish_str}{stitch_str}. "
                f"Render realistic fabric tension, natural folds, and authentic micro-texture on the material. "
                f"{logo_instruction}"
            )

    accessory_clauses: list[str] = []
    for a in selected_accessories:
        if next_tag_idx > MAX_TRYON_CONDITION_IMAGES:
            break
        tag = f"<image{next_tag_idx}>"
        next_tag_idx += 1
        at = f"{a.get('title', '')} {a.get('accessory_type', '')}".lower()
        if any(k in at for k in _DRAPE_HINTS):
            accessory_clauses.append(
                f"Drape the authentic {a['title']} from {tag} gracefully across the shoulder and cascading down over the arm and side: {a['design_details']}"
            )
        elif any(k in at for k in ("necktie", "bowtie", "bow tie", "tie")) and not any(k in at for k in ("shoe", "boot", "pant", "bottom")):
            accessory_clauses.append(
                f"Tie the authentic {a['title']} from {tag} neatly at the throat using the reference shape and knot: {a['design_details']}"
            )
        elif _BAG_TERMS.search(at):
            accessory_clauses.append(
                f"Carry the exact {a['title']} from {tag} at {a['body_placement']}, keeping its body and strap "
                f"visible: {a['design_details']}."
            )
        else:
            accessory_clauses.append(
                f"Wear the EXACT {a['title']} ({a['accessory_type']}) from {tag} {a['body_placement']}: {a['design_details']}"
            )

    base_layers = plan_tryon_base_layers(selected_garments, avatar_gender)
    base_layer_instruction = " ".join(
        f"Fill the missing {role} slot with this unbranded base layer: {label}."
        for role, label in base_layers.items()
    )
    has_shoes = any(
        any(k in f"{a.get('accessory_type', '')} {a.get('body_placement', '')}".lower()
            for k in ("shoe", "sneaker", "boot", "heel", "loafer", "sandal", "feet", "jutti", "jooti"))
        for a in selected_accessories
    )
    floor_length = _has_floor_length_garment(selected_garments)
    framing = "Fill the portrait from hair to the lowest outfit hem, keeping all selected garments visible."
    face_direction = (
        "PHOTOGRAPHIC FACE PRIORITY: Make a real camera portrait of the same person from <image1>. "
        "Keep the entire head and face in frame, with headroom above the hair and both sides of the face, "
        "eyes, nose, lips and chin clearly readable. Use the closest portrait framing that still shows the "
        "complete selected outfit and accessories. Keep the face in optical focus with true skin texture "
        "and natural proportions. Preserve the source expression, lip position and teeth visibility. "
        "Keep hands, props and fabric away from the face. Avoid cartoon contours, painted skin, CGI or beauty filters. "
    )

    if floor_length:
        footwear = "FLOOR-LENGTH HEM PRIORITY: Preserve the floor-length hem. Do not shorten clothing to expose shoes."
    elif has_shoes:
        footwear = "Show the selected footwear wherever it fits naturally in the garment framing."
    else:
        footwear = "Leave uncovered feet bare if they are in frame."
    if not floor_length and any(
        garment["role"] == "full_outfit" and garment.get("garment_length") in (None, "", "unknown")
        for garment in selected_garments
    ):
        framing += " HEM LENGTH UNCERTAIN: Follow the visible hem in the source and preserve its length."

    model_gender_phrase = _describe_model_gender(avatar_gender)
    gender_person_noun = "man" if avatar_gender == "male" else ("woman" if avatar_gender == "female" else "person")

    # Combine forensic face details into biometric reference block
    forensic_blob = (forensic_face_details or "").strip()
    avatar_desc_blob = (avatar_summary or "").strip()
    identity_details = f"{avatar_desc_blob}. {forensic_blob}".strip(". ") if forensic_blob else avatar_desc_blob

    # Strict eyeglasses directive: match avatar's exact eyewear state
    combined_face_text = f"{avatar_desc_blob} {forensic_blob}".lower()
    has_uploaded_eyewear = any(
        any(word in str(accessory.get("accessory_type", "")).lower()
            for word in ("eyewear", "glasses", "spectacle", "sunglass"))
        for accessory in selected_accessories
    )
    if eyewear_on_face is None and not has_uploaded_eyewear:
        # Older portrait inventories put eyewear in their facial description.
        eyewear_on_face = bool(
            re.search(r"\b(?:eye)?glasses\b|\bspectacles\b|\bsunglasses\b", combined_face_text)
            and not re.search(
                r"\b(?:no|without)\s+(?:eye)?glasses|no eyewear|not worn|not on (?:the )?face|"
                r"\b(?:shirt|collar|pocket|top of (?:the|their) head)\b",
                forensic_blob.lower() or combined_face_text,
            )
        )
    if has_uploaded_eyewear:
        glasses_directive = "Use one pair of eyewear from the selected accessory reference at its specified wearing position."
    elif eyewear_on_face:
        glasses_directive = (
            "MANDATORY EYEWEAR LOCK: Preserve the eyewear actually worn over the eyes in <image1>, "
            "including its exact shape, frame color and lens tint."
        )
    else:
        glasses_directive = (
            "Render unobstructed eyes and a bare nose bridge. "
            "Never invent frames, move an accessory onto the face or copy eyewear from clothing reference photos."
        )

    biometric_proportions_directive = (
        "SOURCE PROPORTIONS: Preserve the person's observed build and natural anatomy. "
        "Do not slim, elongate, muscularize, change age or impose a model height or head-to-body ratio. "
        "A portrait alone does not establish actual height or body measurements; use plausible proportions."
    )
    posture_hand_mandate = (
        "Natural relaxed joints, balanced weight and anatomically correct hands. "
        "Do not invent pockets or props to satisfy a pose. Keep face and garment details unobstructed."
    )

    style_label, photo_direction = _determine_photography_style(photography_style, occasion)
    if avatar_gender == "female":
        photo_direction += (
            " NATURAL PORTRAIT GLOW: Use a large diffused frontal key and gentle neutral fill "
            "to soften harsh facial shadows, with subtle eye catchlights and soft natural skin highlights. "
            "Achieve a fresh, polished portrait through lighting only, not facial redesign or beauty filters. "
            "Preserve the reference skin tone and undertone without whitening, bleaching or oversaturation; "
            "match face, neck and hands consistently. Keep pores, fine lines, freckles, moles and natural texture. "
            "Do not reshape eyes, nose, lips, cheeks or jaw, change age, add makeup, or smooth skin into plastic. "
            "Avoid oily shine, blown highlights, artificial glow halos and loss of facial detail."
        )
    dynamic_pose_desc = pose_direction or _determine_dynamic_pose(
        avatar_gender, occasion, selected_garments, selected_accessories, pose_preference, pose_variant
    )

    sections = [
        (
            "REFERENCE AUTHORITY: Image1 supplies only the person's identity. Follow the listed garments, accessories and any specified black base layers. "
            "Preserve recognizable facial identity, eye spacing, lip anatomy, visible tooth arrangement, "
            "natural asymmetry, skin undertone and source expression. Do not substitute a similar-looking model. "
            "PRODUCT LOCK: Preserve each garment's hem length, sleeve coverage, neckline, waist placement, "
            "skirt flare, border width and motif layout. A floor-length gown must not become a calf-length dress. "
            "A complete outfit reference includes every pictured garment and its drape even within one image. "
            "Do not convert that entire outfit into a standalone scarf. Fit fabric to the person without redesign. "
            "ACCESSORY INVENTORY LOCK: Use only the selected accessory references. Ignore incidental styling items "
            "worn or held by people in reference photos. "
            "When generic styling advice conflicts with visible product construction, the product reference wins."
        ),
        (
            "STRICT FACE & IDENTITY PRESERVATION (<image1> IDENTICAL PERSON / AVATAR LOCK): "
            f"The studio fashion model MUST be the EXACT SAME {gender_person_noun} shown in <image1>. "
            f"Biometric reference: {identity_details}. "
            "Copy and preserve the exact face directly from <image1> — keeping the identical eye shape, irises, eyebrows, "
            "nose shape and width, lips, cheek contours, smile lines, jawline, chin, facial hair/mustache/stubble, exact hairline and styled hair pattern, "
            "authentic real age, and exact skin complexion 100% faithfully matching <image1>. "
            "EXACT FACIAL COLOR COORDINATES & COMPLEXION LOCK: "
            "The facial skin tone, undertones (warm peach, golden wheatish, or fair ivory), and facial color coordinates of the model MUST 100% identically match <image1>. "
            "Zero color shift, zero artificial whitening, and zero skin hue distortion. Seamless, natural anatomical blending between face, neck, and collar. "
            "AVATAR REFERENCE SPECIFICATION (SEAMLESS STUDIO CYCLORAMA ONLY): "
            "If <image1> is an AI-generated stylized avatar profile card featuring a pastel circular halo badge, doodle accents (crown, heart, sparks), or graphic borders behind the head, "
            "extract 100% of the person's face identity, facial features, hair structure and skin tone from <image1>, "
            "but STRICTLY DISREGARD AND OMIT ANY CIRCULAR HALO BADGES, DOODLE ICONS, OR GRAPHIC CARD BORDERS in the final try-on output. "
            "The model must be seamlessly rendered in a pristine, continuous, photorealistic studio cyclorama backdrop wearing the requested garments. "
            f"{glasses_directive} "
            "NATURAL FACE CLEANUP: Give the same person a clear, well-lit, naturally polished face. Reduce temporary blemishes and harsh shine without erasing freckles, moles, fine lines, facial hair or pores. A very subtle slimmer appearance and gentle cheek/jaw definition are welcome; keep the recognizable bone structure and proportions. "
            "Never hollow the cheeks, create a sharp V-line jaw, elongate the chin, or apply a heavy beauty filter. The result must remain unmistakably the person in <image1>. "
            "Keep the model's face and eyes in crisp optical focus at full resolution, with natural skin microtexture and individual hair strands. "
            "Render perfectly sharp, glossy pupils with crisp specular catchlights, clearly defined individual eyelashes, sharp eyebrow hairs, "
            "clean mustache/stubble follicle texture, and natural smooth skin pores without blurriness, pixelation, noisy grain, or waxy smoothing. "
            "The face must be seamlessly integrated with the neck and shoulders with 100% natural anatomical blending and zero cutout lines or pasting artifacts. "
            "Keep the face sharp, unretouched, and evenly studio-lit so the person is unmistakably recognizable as the exact individual in <image1>."
        ),
        (
            f"PROFESSIONAL FASHION MODEL & NATURAL HUMAN POSTURE: "
            f"Studio fashion photography of {model_gender_phrase}. "
            f"{biometric_proportions_directive} "
            f"{dynamic_pose_desc} "
            f"{framing} "
            f"{posture_hand_mandate}"
        ),
        (
            "COMPLETE GARMENT DRESSING: Reproduce the referenced garments exactly. "
            + (f"{base_layer_instruction} " if base_layers else "")
            + (f"{layering_directive} " if layering_directive else "")
            + " ".join(garment_clauses)
            + " Preserve exact garment fabric textures, authentic denim twill weave, cotton knit, stitching, prints, and logo placements."
        ),
        (
            "FLAWLESS SEAMLESS STUDIO BACKDROP & ZERO ARTIFACT GUARANTEE: "
            "The background MUST be a pure, spotless, completely continuous and seamless infinity cyclorama studio backdrop in uniform soft warm alabaster (#F4F1EC). "
            "STRICT NEGATIVE ARTIFACT BAN: ABSOLUTELY ZERO vertical wall seams, ZERO vertical lines, ZERO wall panel slats, ZERO drywall grooves, ZERO pillar edges, ZERO curtain folds, and ZERO vertical stripes or banding anywhere in the background. "
            "Keep each garment's source colors, dye and trim confined to the correct fabric and placement. "
            "Keep the studio backdrop free of garment color spill."
        ),
    ]
    if accessory_clauses:
        sections.append(
            "JEWELRY & ACCESSORY ANATOMICAL FIT (NATURAL SCALE & PLACEMENT): "
            + "; ".join(accessory_clauses)
            + ". Fit each selected accessory at its specified position and realistic scale. Include only the selected accessories and preserve identity features from the portrait."
        )
    sections.append(
        f"PHOTOGRAPHY DIRECTION ({style_label}): "
        f"{photo_direction} "
        f"{footwear} Realistic grounding contact shadows beneath the person and garment hem. Natural skin texture, authentic individual hair strands, and realistic textile weave. Anatomically accurate hands with natural relaxed fingers."
    )
    if custom_prompt and custom_prompt.strip() and (
        _has_bag_reference(selected_accessories) or not _BAG_TERMS.search(custom_prompt)
    ):
        sections.append(f"Additional lighting, backdrop or pose direction only. The reference inventory and original garment cuts still apply: {custom_prompt.strip()}")

    inventory = []
    for reference_index, garment in enumerate(selected_garments, start=2):
        inventory.append(
            f"<image{reference_index}>: wear {garment.get('title', 'garment')}; "
            f"hem level={garment.get('garment_length', 'follow visible reference')}; "
            f"construction={garment.get('patterns_and_design', '')}; "
            f"included drape={garment.get('drape_details') or 'none specified'}."
        )
    for reference_index, accessory in enumerate(selected_accessories, start=2 + len(selected_garments)):
        if reference_index > MAX_TRYON_CONDITION_IMAGES:
            break
        is_footwear = any(word in str(accessory.get("accessory_type", "")).lower() for word in ("shoe", "heel", "sandal", "boot", "sneaker", "footwear"))
        if floor_length and is_footwear:
            inventory.append(f"<image{reference_index}>: wear {accessory.get('title', 'footwear')} beneath the floor-length hem; natural occlusion is required, visible shoes are not required.")
            continue
        inventory.append(
            f"<image{reference_index}>: MUST visibly wear/carry {accessory.get('title', 'accessory')} "
            f"{accessory.get('body_placement', '')}; do not omit or hide it behind the body."
        )
    accessory_scope = (
        "Include exactly the accessories listed above at their specified positions. Keep hands empty except when carrying a listed accessory."
        if selected_accessories else "Keep both hands empty and the scene free of accessories and props."
    )
    priority = (
        "REQUIRED SHOT: Same person as <image1>. Use exactly the wardrobe items listed here. "
        + face_direction
        + " ".join(inventory)
        + " " + base_layer_instruction
        + " " + accessory_scope + " "
        + framing + " " + footwear + " "
        + "BODY POSE: " + dynamic_pose_desc + " Preserve the source expression and keep the full face visible. "
    )
    final_scope = (
        " Keep the selected reference inventory and any specified black base layers exact. Leave all other wardrobe slots empty. "
        "Final check: the original expression and complete photographic face are visible with the full outfit."
    )
    if compact:
        garment_details = " ".join(
            f"From <image{index}> keep original colors ({garment.get('colors', '')}), "
            f"fabric ({garment.get('fabric_texture') or garment.get('fabric_type') or 'as pictured'}), "
            "embroidery, closures and visible logos in their original positions."
            for index, garment in enumerate(selected_garments, 2)
        )
        styling = (
            f"Additional lighting, backdrop or pose only: {custom_prompt.strip()[:500]}. "
            if custom_prompt and (_has_bag_reference(selected_accessories) or not _BAG_TERMS.search(custom_prompt))
            else ""
        )
        return (
            priority
            + "Keep the face, skin tone, hair, eyewear and body proportions of <image1> unchanged. "
            + (f"Identity details: {forensic_face_details[:500]}. " if forensic_face_details else "")
            + layering_directive + " " + garment_details + " "
            + "Use a clean seamless studio background and natural grounded shadows. "
            + photo_direction + " " + styling + final_scope,
            next_tag_idx - 1,
        )
    return priority + " ".join(sections) + final_scope, next_tag_idx - 1
