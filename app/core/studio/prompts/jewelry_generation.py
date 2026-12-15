from __future__ import annotations

from typing import Any

from .jewelry import jewelry_design_evidence


def build_visible_jewelry_prompt(plan: dict[str, Any]) -> str:
    label = plan.get("recognized_label") or plan["category"]
    prompt = (
        f"Retouch the original photo as a 2D, source-angle product image of only this jewellery: {label}. "
        "Keep the exact visible geometry, relative placement, orientation, genuine lettering, and texture. "
        "Keep every exposed front edge, rear rim fragment, and inner surface at its original relative position, "
        "even when separate portions of the same piece are visible around an occluder. Replace the wearer, props, "
        "and background with pure white (#FFFFFF) in the exact locations where they appear. The area covered by the "
        "wearer or a prop in the source has no product pixels in this edit and must be white. Any source-visible "
        "partial contour is intentional. Leave the source-visible ends separated and preserve the open white gaps. "
        "Clean up the visible outline at its existing boundary. Center the whole arrangement with a small white "
        "margin. Keep the source angle. Show the jewellery alone on a featureless white background."
    )
    if position := plan.get("source_position"):
        prompt += f" The target appears at {position}."
    if companions := plan.get("companion_products"):
        prompt += f" Remove the other products: {', '.join(companions)}."
    return prompt


def build_jewelry_inputs(
    *, reference_images, jewelry_plan, source, label, expected_count, preserve_pose,
    independent_ornament, stand_type, is_necklace, stand_description, companions,
    reference_mode, bounds, box,
):
    """Pair the selected jewelry references with matching positive and negative instructions."""
    count_instruction = f"Keep exactly {expected_count} visible pieces. " if expected_count else ""
    viewpoint = (
        "Keep the exact visible source viewpoint and product tilt, including any diagonal orientation. "
        "Center the composition by moving or scaling the whole product in the frame. Keep the original "
        "projected opening, near and far rims, and original direction of every visible engraving. "
        "Place the support behind or below the product at a plain outer contact point. Keep it out of "
        "the projected opening and away from all visible engraved, inner, and outer surfaces. "
        if preserve_pose else
        "Center the complete stand in a square composition. Level the stand and gently straighten the jewelry "
        "as a whole only if its original visible face and component layout stay intact. "
    )
    staging = ""
    if independent_ornament:
        staging = (
            "Lay the selected ornament flat on the tray. Preserve the visible chain length, its open ends "
            "and their spacing. Show only this chain and its own drop if present. "
        )
    elif stand_type == "earring_t_bar":
        staging = (
            "Mount the visible earrings by their original top fittings. For a matching pair, hang one on each "
            "side of the center post at the same height, facing the camera with clear space between them. "
            "Let the domes and drops hang freely above the base. Keep the support behind the jewelry and "
            "clearly visible beneath it. Show the complete T-bar from both ends of the crossbar down to the base. "
        )
    elif is_necklace:
        staging = (
            "Photograph the necklace and bust straight on, with the camera centered at necklace height. "
            "Keep the bust vertical, its shoulders level and both attachment points at the same height. "
            "Center the necklace on the bust by adjusting how the whole piece sits on the shoulders. "
            "Align a central centerpiece with the vertical centerline of the bust and let any freely hanging drop "
            "hang straight down. Correct the camera angle or drape of the source photo while keeping the original "
            "motif, its attachment, and intentional off-center design details. "
            "Use a compact bust sized to the necklace, with minimal bare velvet below the lowest visible drop. "
            "Aim for the necklace to span roughly 50 to 55 percent of the image width if the source proportions "
            "allow. Scale the entire necklace uniformly so the chain, pendant, and fringe keep their original "
            "relative sizes. Keep any pendant clear of the base. Show the entire bust from the crown through the pedestal. "
        )
        viewpoint = "The reference is for the jewelry design. Use the straight-on, level mounting described above for placement. "
    target = f"Create one catalog image of only this requested jewelry product: {label}. "
    if position := jewelry_plan.get("source_position"):
        target += f"Its position in the original photo is {position}. "
    companion_exclusions = f" Exclude these other products entirely: {', '.join(companions)}." if companions else ""
    if reference_mode == "cutout":
        target += "Use the supplied cutout as the design reference. "
    else:
        target += "Select only the specified product from the full reference photo. "
        if bounds:
            target += (
                f"Use approximate original-image bounds {box} in top, left, bottom, right order to locate the target. "
                "Follow the complete visible product in the full photo wherever it extends beyond those bounds. "
            )
        if bounds and (companions or independent_ornament):
            left, top, right, bottom = bounds
            margin = round(0.08 * max(right - left, bottom - top))
            detail_bounds = (
                max(0, left - margin), max(0, top - margin),
                min(source.width, right + margin), min(source.height, bottom + margin),
            )
            if detail_bounds != (0, 0, *source.size):
                reference_images = [source, source.crop(detail_bounds)]
                target += (
                    "Reference image 2 is a close-up of the target area in reference image 1. "
                    "Use it to read the target's design. Ignore neighboring products that also appear in the crop. "
                )
        if independent_ornament and bounds:
            target += (
                "Trace the selected ornament to its own chain or attachment and preserve only that independent piece, including "
                "any visible ends outside the close-up. Keep the original visible chain length, open ends and "
                "path on the tray. Exclude the larger necklace and its attached centerpiece even when they "
                "surround the selected ornament. Use a flat lay. Never arrange the chain into a closed "
                "necklace loop or put it on a neck-shaped bust."
            )
        elif stand_type == "ring_display_block" and box:
            target += (
                f"The selected ring is in normalized source bounds {box} in top, left, bottom, right order "
                "on a 0–1000 scale. Remove the wearer or props while preserving the ring's visible band "
                "opening, setting, color and tilt. "
            )
        elif stand_type == "earring_t_bar" and box:
            target += (
                f"The selected earrings are within normalized source bounds {box} in top, left, bottom, right "
                "order on a 0-1000 scale. Keep every visible post, setting, link and drop within the selected "
                "product and preserve the differences between the visible pieces. "
            )
        elif stand_type == "head_jewelry_display" and box:
            target += (
                f"Use approximate normalized source bounds {box} in top, left, bottom, right order on a 0-1000 "
                "scale to locate the forehead ornament. Follow its own vertical chain between the earrings down "
                "to the dangling forehead pendant, even if the chain or pendant extends past those bounds. "
                "Preserve the visible upper attachment, chain and drop together as one ornament. "
            )
        if is_necklace:
            target += (
                "Remove the hand, fingers, and source props. Keep the visible chain, pendant and fringe as one "
                "necklace. Retain the original stone colors, placement, and visible patterns. "
            )
    target += (
        "Edit the surroundings and support while preserving the reference jewelry itself. Keep each visible "
        "color at its original position, including isolated colored accents. Retain the arrangement of details "
        "and original differences between sides. The reference photo takes priority over any inventory text. "
        "If any part is hidden or off-frame, leave it absent and retain the visible boundaries. "
        "Never bridge gaps created by occlusion or invent a rear band, clasp, links, or engraving. "
    )
    if evidence := jewelry_design_evidence(jewelry_plan):
        target += f"\nObserved details of this product to preserve:\n{evidence}\n"
    prompt = (
        target
        + companion_exclusions
        + f" Support the referenced jewelry on {stand_description}. "
        + staging
        + viewpoint
        + "Frame closely around the jewelry and complete stand, with a small white margin on all sides "
        "and below the base. Keep every visible chain end, edge, and drop within the frame. "
        "Place the jewelry on a solid pure white (#FFFFFF) background. Preserve the original "
        "silhouette, engravings, links, materials, stone layout, open spaces, proportions, and asymmetries. "
        + count_instruction
        + "Keep the stand secondary to the jewelry and clear of the stones, engravings, drops, and openings. "
        "Keep the visible relief, repeated motifs, filigree gaps, individual stone settings and bead groups "
        "faithful to the reference. Use even diffused studio light and keep the entire visible jewelry in "
        "sharp focus, with highlights that retain texture. Preserve the visible shapes where fine detail "
        "is unclear. Leave hidden areas out of view. Add a subtle contact shadow immediately below the base."
    )
    negative_prompt = (
        "empty stand, missing jewelry, extra jewelry, cropped stand, floating horizontal bar, "
        "missing upright post or base, unrelated props, hands, altered design, off-white background, "
        "blurred ornament details, blown metal highlights, recolored stones, neutralized colored accents, "
        "invented or repeated motifs, merged beads, oversized stand"
        + (", forced frontal view, rotated or mirrored engraving, covered inner rim, blocked band opening"
           if preserve_pose else "")
        + (", off-center necklace centerpiece, uneven shoulder attachment heights, tilted bust, three-quarter view"
           if is_necklace else "")
        + (", necklace bust, mannequin neck, extended chain, invented chain links" if independent_ornament else "")
        + companion_exclusions
    )
    return reference_images, prompt, negative_prompt
