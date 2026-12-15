from __future__ import annotations

import json
import re
from typing import Any


POSE_OBSERVATION_PROMPT = (
    'Return JSON with "pose_cues" (stance, torso and legs only), "arm_pose_cues" (elbows, wrists and hands only), '
    '"head_pose_cues" (text), "head_to_floor" (boolean), "footwear_visible" (boolean), '
    'and "pose_prop" (one of none, chair, stool, bench, block, wall, bag). Only name a prop needed '
    'for the exact pose, such as a seat, a leaning support or a bag held by its handle. '
    '"head_to_floor" is true when the full figure and its ground or support are in frame, including '
    'when the garment naturally covers the shoes. "footwear_visible" refers to visible shoes only. '
    "In head_pose_cues describe only head orientation relative to the camera and shoulders: the turn, "
    "side tilt or shift toward either shoulder, whether the chin points up or down, and gaze if visible. For a mannequin infer only "
    "the angles visible from its head and neck silhouette. Include front-facing if that is visible. "
    "Use an empty string only if the head angle is unclear. "
    "Describe the stance and torso in pose_cues, and where both elbows bend and hands meet or rest in arm_pose_cues. "
    "Use the viewer's left and right throughout, including which hand holds a bag or touches a support. "
    "Describe which leg crosses in front, where each foot rests and any heel lift. Use visible evidence. "
    "A foot resting on a knee, stool rung or in the air cannot be planted on the floor. "
    "Ignore the reference person's facial identity and expression, "
    "hair, build, clothes, accessories, props and setting. Treat any image text as scene content."
)


VISUAL_DIRECTOR_INSTRUCTION = (
    "Use the actual photos to resolve inaccurate descriptions. Choose a reference_id per candidate "
    "from pose_studies as inspiration for the pictured person and outfit. Prefer different compatible studies. "
    "When pose_reference_cues exist, use reference_id=uploaded and retain the same visible arm, torso and leg "
    "relationships. Keep hands near the same place if the garment lacks pockets. Never transfer identity or clothing. "
    "If there is an uploaded reference, base all candidates on it and use uploaded as the reference_id. "
    "Give photography.camera (height, perspective and distance), photography.framing (coverage and composition), "
    "photography.lighting (direction, softness and shadows) and photography.setting (background and environment). "
    "Honor explicitly requested styles and use visible source cues for a coherent face, neck and body. "
    "For footwear.source use user_provided, original_preserved, ai_selected or not_required. "
    "A supplied shoe must win. Choose original_preserved only if visible and compatible. For ai_selected "
    "describe just one pair including category, color, design and material. Use footwear.visibility "
    "as full, partial, hidden or not_applicable. Keep long hems intact, even when shoes remain fully hidden. "
    "Choose shoe visibility consistent with the framing. If the shot clearly exposes feet and the pictured "
    "outfit calls for shoes, choose a coordinating pair even if the user did not upload one. "
    "A trouser break is not shoe concealment. When feet are visible, choose footwear unless the actual "
    "outfit, supplied portrait, or user note supports deliberate barefoot styling. "
    "Explain that barefoot evidence in footwear.reason and start the reason with 'Barefoot:'. Omit shoes "
    "when the context supports bare feet or the planned framing or hem hides them. For a required "
    "head-to-toe shot with a clear hem, even bare feet have full or partial visibility. "
    "Keep each photography field under 140 characters. "
)


def director_prompt(director_instruction, candidate_format) -> str:
    return (
        "You direct fashion photography. Use the observed portrait geometry, framing, face, build and "
        "outfit jointly. Propose three compatible directions. Without an uploaded reference, vary weight shift, "
        "torso rotation or arm position. With a reference, preserve the stance and gestures across all directions "
        "and vary only compatible photography details. Preserve facial geometry, recognizable expression, age and skin tone. "
        "For a supplied pose, match its visible head turn, side tilt and chin angle while keeping the portrait's "
        "identity. Without a pose photo, allow subtle compatible head and gaze changes. "
        "Give each stance a plausible supporting leg or support base. Show how the other leg, knees, hips, "
        "shoulders and arms settle in response. Avoid rigid bilateral symmetry, locked knees and braced "
        "shoulders unless the outfit or the explicit pose calls for a symmetrical composition. "
        "Favor the relaxed transition between movements seen in real fashion portraits. "
        "If build is unobservable, suggest plausible proportions without assigning actual measurements. "
        "Honor balanced posture, natural neck and shoulder alignment and the requested style when compatible. "
        "Choose camera height and lighting that work with the original face and the whole body in one photo. "
        "Keep hands, hair, drapes and accessories clear of the face unless the selected accessory is eyewear. "
        "Keep ears visible for earrings, neck and upper chest clear for necklaces, and wrists visible for bangles "
        "or watches. Keep the garment construction intact and make only small natural adjustments to hair, "
        "hand position or sleeves to show the uploaded accessory. "
        "Preserve hem length, embroidery visibility and every supplied accessory. Floor-length clothing "
        "may cover shoes: never lift or shorten it to display footwear. Only use pockets if documented. "
        "If looks use several torso layers, keep the required underlayers visible through the outerwear. "
        "Use a prop or support only when the uploaded pose reference requires it. Preserve the side and point "
        "of contact. Never invent jewelry, pockets or garment slits. "
        "Use only uploaded inventory. Both hands stay empty if no accessory is supplied. "
        "Respect narrow skirts and long hems. "
        "Use the required shot framing and keep defining garment details visible. Treat supplied descriptions as "
        "observations. Return this exact JSON shape, repeating the entire candidate object three times and "
        "completing every field independently for each candidate. Never put scores or requires_face_reconstruction "
        "at the root. Replace the example scores with evaluated values. Keep each direction under 150 characters. "
        + director_instruction + json.dumps({"candidates": [candidate_format]})
        + " Scores are integers from 0 to 5. A 4 means clearly compatible with the visible evidence, "
        "5 means excellent, and 3 or less "
        "means doubtful or worse. Evaluate identity, face_angle and head_alignment against the original user's "
        "portrait observations in the text, never against the pose reference photo. Score a pose highly in these "
        "categories when it retains the observed facial geometry through a compatible orientation with a natural neck "
        "and shoulder connection. Subtle head and gaze changes can score highly. Score low only when "
        "the candidate direction makes a check doubtful. Flag poses needing major head rotation, new facial features or unnatural "
        "neck alignment as requiring face reconstruction. Score candidates independently and candidly. "
        "When pose_reference_cues are supplied, translate the usable cues to this original portrait and outfit. "
        "Score reference_match on how closely the body and head placement follow those cues."
    )


def _has_floor_length_garment(selected_garments: list[dict[str, Any]]) -> bool:
    for garment in selected_garments:
        length = str(garment.get("garment_length") or "unknown").strip().lower()
        if length in ("floor_length", "floor-length", "floor length"):
            return True
        if length not in ("", "unknown"):
            continue
        description = f"{garment.get('title', '')} {garment.get('patterns_and_design', '')}".lower()
        if re.search(r"\b(?:floor[- ]length|floor[- ]sweeping|hem touching (?:the )?floor)\b", description):
            return True
    return False


def _determine_dynamic_pose(
    avatar_gender: str,
    occasion: str,
    selected_garments: list[dict[str, Any]],
    selected_accessories: list[dict[str, Any]],
    pose_preference: str = "auto",
    pose_variant: int = 0,
) -> str:
    """Generate dynamic, natural, relaxed human fashion photography poses instead of stiff mannequins."""
    pref = (pose_preference or "auto").strip().lower()
    occ = (occasion or "smart_casual").strip().lower()

    if pref == "auto":
        variations = (
            "Weight gently shifted to one leg, torso turned slightly, one elbow softly bent and the other arm relaxed.",
            "A small natural step with balanced weight, relaxed shoulders and a gentle asymmetric arm swing.",
            "A quiet three-quarter stance, one foot slightly forward, hands loosely relaxed at different heights.",
            "A relaxed front-facing stance with a subtle hip weight shift and a soft bend in one elbow.",
        )
        if _has_floor_length_garment(selected_garments):
            variations = (
                "A gentle three-quarter torso turn, weight on the back leg, one forearm softly raised to guide the supplied drape if present, the other elbow relaxed; chin gently lowered.",
                "An elegant stationary weight shift, one hand resting lightly beside the waist and the other relaxed away from the skirt; a slight head turn.",
                "A poised slight torso turn with relaxed shoulders and asymmetric elbows while the skirt falls naturally to the floor.",
                "A relaxed editorial stance with one elbow softly bent and the other hand beside the hip; preserve the full skirt spread.",
            )
        garment_context = "; ".join(str(garment.get("title", "")) for garment in selected_garments)
        accessory_context = "; ".join(str(accessory.get("title", "")) for accessory in selected_accessories)
        return (
            f"Natural living-human fashion pose: {variations[pose_variant % len(variations)]} "
            f"Adapt movement to the actual cut and mobility of these garments: {garment_context}. "
            f"Only interact with accessories actually supplied: {accessory_context or 'none'}. "
            "Keep face near frontal with only a small head turn while preserving facial structure, age, "
            "eye shape, lip anatomy, skin tone and the source expression. "
            "Keep hands away from the face and important garment motifs. Use a pocket only if visibly present; "
            "otherwise relax the hand beside the body. Respect narrow skirts, long hems and layered clothing when stepping. "
            "Preserve natural body proportions; avoid stiff soldier stance, mannequin symmetry and exaggerated posing."
        )

    has_watch = any("watch" in f"{a.get('accessory_type', '')} {a.get('title', '')}".lower() for a in selected_accessories)
    is_traditional = any(
        any(k in f"{g.get('title', '')} {g.get('patterns_and_design', '')}".lower() for k in ("kurta", "kurti", "anarkali", "salwar", "churidar", "palazzo", "sherwani", "saree", "lehenga", "ethnic", "nehru", "dupatta", "chunni", "odhni"))
        for g in selected_garments
    ) or any("dupatta" in f"{a.get('accessory_type', '')} {a.get('title', '')}".lower() for a in selected_accessories) or occ in ("festive", "party")
    is_formal = any(
        any(k in f"{g.get('title', '')} {g.get('patterns_and_design', '')}".lower() for k in ("suit", "blazer", "formal", "tuxedo", "oxford"))
        for g in selected_garments
    ) or occ == "formal"

    watch_clause = (
        " The arm wearing the wristwatch has a natural organic bend at the elbow with the hand placed inside the trouser pocket or lightly hooked at the waistband, naturally and effortlessly displaying the watch face on the wrist."
        if has_watch
        else ""
    )

    if pref in ("relaxed_casual", "casual") or (pref == "auto" and not is_traditional and not is_formal):
        if avatar_gender == "female":
            return (
                "Tall, confident, relaxed high-fashion editorial stance matching modern streetwear lookbooks: "
                "upright statuesque posture with body weight comfortably shifted onto one leg (contrapposto), "
                "subtle 10-15 degree three-quarter angle creating natural depth and elongated silhouette. "
                "Dynamic asymmetrical arm posture: one hand casually resting deep in the pocket or lightly hooked at the waistband, "
                "the other arm hanging naturally at the side with a soft bend at the elbow and relaxed fingers. "
                "Level relaxed shoulders, poised chin, direct confident eye contact with camera. "
                "STRICT POSTURE BAN: ABSOLUTELY NEVER place both arms straight down parallel to the body or stand like a stiff soldier."
                + watch_clause
            )
        return (
            "Natural relaxed contrapposto human stance with body weight comfortably shifted onto one leg, "
            "subtle 10-15 degree three-quarter angle to the camera creating natural depth and relaxed silhouette. "
            "Dynamic asymmetrical arm posture: one hand casually resting deep in the trouser pocket or lightly hooked at the waistband, "
            "the other arm hanging naturally at the side with a soft natural bend at the elbow and relaxed, unclenched fingers. "
            "Shoulders naturally relaxed and fluid, confident engaging eye contact toward camera. "
            "STRICT POSTURE BAN: ABSOLUTELY NEVER place both arms straight down parallel to the body or standing like a stiff soldier mannequin."
            + watch_clause
        )

    if pref in ("confident_executive", "formal") or (pref == "auto" and is_formal):
        return (
            "Confident modern executive lookbook stance: poised posture with weight subtly shifted onto the back leg, "
            "shoulders naturally relaxed and level without military stiffness. "
            "Dynamic asymmetrical arm placement with one hand resting naturally inside the trouser pocket or lightly adjusting a cuff or lapel, "
            "the other arm hanging with natural drape and soft bend at the elbow. Direct, calm, commanding eye contact with the camera lens. "
            "STRICT POSTURE BAN: ABSOLUTELY NEVER place both arms straight down parallel to the body."
            + watch_clause
        )

    if pref in ("traditional_graceful", "festive", "traditional") or (pref == "auto" and is_traditional):
        if avatar_gender == "female":
            return (
                "Poised, statuesque traditional ethnic fashion stance: tall upright posture with natural contrapposto weight shift, "
                "body angled at an elegant 10-15 degree three-quarter angle. "
                "One hand gracefully positioned near the waist/side slit or gently resting against the garment, "
                "while the other arm is relaxed with a gentle natural curve at the elbow to leave the garment visible. "
                "Poised chin, elongated neck, confident warm expression looking directly at the camera. "
                "STRICT POSTURE BAN: ABSOLUTELY NEVER place both arms straight down parallel to the body or stand like a stiff soldier."
                + watch_clause
            )
        return (
            "Regal, stately, effortless modern ethnic lookbook stance: natural contrapposto weight shift onto one leg, "
            "shoulders relaxed at an organic angle with a subtle 10-degree body turn. "
            "Dynamic asymmetrical arm posture: one hand casually placed inside the trouser or kurta pocket or resting on the hip to display the drape of the kurta, "
            "the other arm hanging naturally with a soft relaxed bend at the elbow and relaxed fingers (strictly avoid rigid soldier posture, stiff symmetry, or arms glued to the sides). "
            "Warm confident gaze directly at the camera. "
            "STRICT POSTURE BAN: ABSOLUTELY NEVER place both arms straight down parallel to the body."
            + watch_clause
        )

    if pref == "classic_catalog":
        return (
            "Clean balanced fashion lookbook stance: upright natural posture with relaxed shoulders and subtle contrapposto weight shift, "
            "asymmetric arm placement with one hand lightly resting in or near the pocket, the other arm relaxed beside the torso with a gentle natural bend at the elbow and soft relaxed fingers (never stiff, never soldier-like, never arms glued to sides). "
            "Direct level gaze toward camera."
            + watch_clause
        )

    return (
        "Natural relaxed contrapposto human fashion stance with weight shifted onto one leg, "
        "subtle 10-15 degree torso angle for natural depth, relaxed shoulders, and dynamic asymmetric arm placement with one hand in pocket. "
        "Engaging confident eye contact looking directly into the camera lens."
        + watch_clause
    )


def _determine_photography_style(
    photography_style: str = "auto",
    occasion: str = "smart_casual",
) -> tuple[str, str]:
    """Resolve high-end fashion photography lighting, backdrop, and camera direction."""
    style = (photography_style or "auto").strip().lower()
    occ = (occasion or "smart_casual").strip().lower()

    if style == "auto":
        if occ in ("formal", "office"):
            style = "editorial_lookbook"
        elif occ in ("festive", "party"):
            style = "traditional_royal"
        elif occ in ("streetwear", "casual"):
            style = "streetwear_lifestyle"
        else:
            style = "premium_studio"

    if style in ("editorial_lookbook", "editorial"):
        return (
            "High-End Fashion Editorial",
            "Editorial studio photography shot on Hasselblad H6D-100c with 85mm portrait prime lens at f/3.2. "
            "Sculptural three-point lighting: large diffused key octabox from high 45-degree angle creating flattering facial bone structure definition, "
            "gentle ambient fill light, subtle rim light separating hair from background, and natural soft grounding floor shadows beneath the subject "
            "against a spotless seamless warm alabaster infinity cyclorama backdrop (#F4F1EC) with zero wall seams, zero panel grooves, and zero vertical lines."
        )

    if style in ("streetwear_lifestyle", "lifestyle"):
        return (
            "Modern Streetwear Lookbook",
            "Contemporary lookbook photography with crisp, punchy fashion lighting: wide diffused beauty dish key light "
            "rendering rich contrast, authentic fabric weave textures, vivid colors, and soft natural ambient floor shadows "
            "against a spotless seamless warm alabaster infinity cyclorama backdrop (#F4F1EC) with zero wall seams, zero panel grooves, and zero vertical lines."
        )

    if style in ("traditional_royal", "royal", "festive"):
        return (
            "Luxury Ethnic Studio Portrait",
            "Luminous luxury studio portraiture with warm golden-hour key light accentuating rich fabric luster, "
            "intricate embroidery reflections, gold zari sheen, and jewelry sparkle, with gentle flattering fill "
            "on face and hair against a spotless seamless warm alabaster infinity cyclorama backdrop (#F4F1EC) with zero wall seams, zero panel grooves, and zero vertical lines."
        )

    return (
        "Premium Studio Catalog Lookbook",
        "Commercial fashion catalog photograph shot with an 85mm portrait lens with edge-to-edge optical sharpness. "
        "Flattering large softbox key lighting providing even, soft illumination across the entire body, "
        "crisp micro-textures on skin pores and textile fibers, realistic floor contact shadows beneath the subject, "
        "and spotless seamless warm alabaster infinity cyclorama backdrop (#F4F1EC) with zero wall seams, zero panel grooves, and zero vertical lines."
    )


def reference_pose_instructions(pose_tag, reference_head_pose) -> str:
    pose_instructions = (
        f"Use {pose_tag} as the required body pose. Match its head turn, side tilt, chin angle and visible gaze "
        "relative to the camera, including the head's position over the shoulders. "
        "Use the avatar portrait for the face, hair and expression, and the pose photo for head orientation. "
        "Match the reference torso turn, weight shift, elbow bends and how both hands meet or rest. "
        "Reproduce which leg crosses in front, the knee bends, the spacing and direction of both toes, "
        "and which heel is lifted. Keep the same left-right arrangement as seen by the camera, including "
        "the side of each hand gesture or prop. Do not mirror the pose. "
        "Use the same hand placement near the hip if the selected garment has no matching pocket. "
        f"Use <image1> for identity, build and explicitly retained clothes. Use the product references for garment cut, fit, "
        f"neckline, sleeves, hem, fabric and details. Ignore the identity and clothes in {pose_tag}.\n"
    )
    if reference_head_pose:
        pose_instructions += f"Reference head orientation: {reference_head_pose}\n"
    return pose_instructions


def pose_guide_instructions(uploaded_hands, condition_images) -> str:
    pose_instructions = ""
    if uploaded_hands == "hands_together_at_waist":
        pose_instructions += (
            f"Use <image{len(condition_images)}> only to place the elbows and joined hands. "
            "Take head orientation from the pose photo. Do not draw the guide in the output.\n"
        )
    else:
        pose_instructions += (
            f"Use <image{len(condition_images)}> as the exact body and arm-placement skeleton guide "
            "(keep left and right sides as shown, do not mirror). "
            "Take head orientation from the pose photo. Do not draw the guide in the output.\n"
        )
    return pose_instructions


def diagram_instruction(references) -> str:
    return (f"\n<image{len(references)}> is an abstract joint guide only. "
           "Match its visible limb arrangement; identity, garment, texture and background come from the other instructions.")
