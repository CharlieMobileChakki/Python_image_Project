"""Automatic Failure Diagnosis Engine for Arangtik Garment Reconstruction.

Inspects production pipeline traces, validation metrics, Vision JSON, prompts,
reference conditioning, routing decisions, and captured runtime logs to pinpoint
exact failure stages and cite responsible modules without weakening validation gates.
"""
from __future__ import annotations

from typing import Any

FAILURE_STAGES = (
    "Vision analysis",
    "Category mapping",
    "Preprocessing",
    "Segmentation",
    "Prompt builder",
    "Reference conditioning",
    "GPU inference",
    "Geometry preservation",
    "Pattern preservation",
    "Colour validation",
    "Outfit grouping",
)

_STAGE_CODE_REFS: dict[str, list[str]] = {
    "Vision analysis": [
        "app/core/ai_generation/prompt_generator.py::analyze_garment_and_build_prompts",
        "app/core/ai_generation/prompt_generator.py::SYSTEM_VISION_PROMPT",
    ],
    "Category mapping": [
        "app/schemas/fashion_taxonomy.py::resolve_fashion_taxonomy",
        "app/core/ai_generation/prompt_generator.py::_build_final_prompt",
    ],
    "Preprocessing": [
        "app/core/image_processing/smart_router.py::classify_image_processing_route",
        "app/core/image_processing/smart_router.py::is_garment_border_clipped",
    ],
    "Segmentation": [
        "app/core/image_processing/studio_composer.py::_extract_studio_foreground_mask",
        "app/core/image_processing/studio_composer.py::_extract_source_garment_mask",
    ],
    "Prompt builder": [
        "app/core/ai_generation/prompt_generator.py::_build_final_prompt",
        "app/core/pipeline/studio_pipeline.py::execute_studio_generation",
    ],
    "Reference conditioning": [
        "app/core/pipeline/studio_pipeline.py::get_optimal_item_reference_crop",
        "gpu_worker/engine.py::prepare_ref_image",
    ],
    "GPU inference": [
        "app/core/ai_generation/qwen_client.py::generate_garment_via_gpu",
        "gpu_worker/rp_handler.py::handler",
        "gpu_worker/engine.py",
    ],
    "Geometry preservation": [
        "app/core/image_processing/geometry_profiler.py::validate_trouser_geometry_fidelity",
        "app/core/image_processing/studio_composer.py::validate_product_output",
    ],
    "Pattern preservation": [
        "app/core/image_processing/studio_composer.py::_interior_lap_var",
        "app/core/ai_generation/prompt_generator.py::_build_final_prompt",
    ],
    "Colour validation": [
        "app/core/image_processing/studio_composer.py::_ciede2000",
        "app/core/image_processing/studio_composer.py::_robust_cie_lab_representative",
        "app/core/image_processing/studio_composer.py::validate_product_output",
    ],
    "Outfit grouping": [
        "app/schemas/outfit_grouping.py::create_parent_outfit_from_items",
        "app/core/pipeline/studio_pipeline.py::_build_outfit_generation_plan",
    ],
}


def diagnose_failure(
    result_entry: dict[str, Any],
    error_text: str | None = None,
    captured_logs: list[str] | None = None,
) -> dict[str, Any]:
    """Classify the primary failure stage, secondary contributing stages, root cause, and code links."""
    logs = list(captured_logs or [])
    val = result_entry.get("validation") or {}
    detailed = val.get("detailed_metrics") or {}
    errors = list(val.get("errors") or [])
    trace = result_entry.get("trace") or {}
    vision_json = result_entry.get("vision_json") or trace.get("vision_plan") or {}
    final_prompt = str(result_entry.get("final_prompt") or trace.get("prompt") or "").lower()
    route = str(result_entry.get("processing_route") or "").lower()
    gpu_invoked = bool(result_entry.get("gpu_invoked", False))
    runpod_id = result_entry.get("runpod_job_id") or result_entry.get("gpu_job_id")
    expected_cat = str(result_entry.get("expected_category_hint") or result_entry.get("category") or "").lower()
    detected_cat = str(
        result_entry.get("detected_category")
        or (vision_json.get("category") if isinstance(vision_json, dict) else "")
        or ""
    ).lower()

    stages: list[str] = []
    reasons: list[str] = []

    err_joined = " | ".join([str(error_text or "")] + errors).lower()

    # 1. Runtime / GPU / Preprocessing Errors
    if error_text:
        if any(k in err_joined for k in ("runpod", "gpu", "timeout", "503", "inference", "connection")):
            stages.append("GPU inference")
            reasons.append(f"GPU worker execution failed: {error_text}")
        elif any(k in err_joined for k in ("openai", "vision", "json", "api_key")):
            stages.append("Vision analysis")
            reasons.append(f"Vision analysis call failed: {error_text}")
        else:
            stages.append("Preprocessing")
            reasons.append(f"Pipeline execution error before validation: {error_text}")

    # 2. Vision & Fallback Detection
    prompt_source = str(
        (vision_json.get("prompt_source") if isinstance(vision_json, dict) else None)
        or trace.get("prompt_source")
        or ""
    ).lower()
    if "fallback" in prompt_source:
        stages.append("Vision analysis")
        reasons.append("ChatGPT Vision fell back to deterministic default template instead of structured garment extraction.")

    # 3. Category Mapping Mismatch
    if expected_cat and detected_cat:
        is_dress_expected = any(k in expected_cat for k in ("dress", "gown", "maxi", "bodycon"))
        is_kurta_detected = any(k in detected_cat for k in ("kurta", "kurti", "salwar"))
        if is_dress_expected and is_kurta_detected:
            stages.append("Category mapping")
            reasons.append(f"Dress/gown category ('{expected_cat}') was hijacked/mapped as ethnic '{detected_cat}'.")
        elif "saree" in expected_cat and "saree" not in detected_cat and "sari" not in detected_cat:
            stages.append("Category mapping")
            reasons.append(f"Expected saree category but classifier emitted '{detected_cat}'.")

    # 4. Reference Conditioning
    ref_cond = result_entry.get("reference_conditioning") or {}
    crop_dims = ref_cond.get("crop_dimensions") or trace.get("crop_dimensions")
    box_2d = ref_cond.get("box_2d") or trace.get("box_2d")
    if isinstance(crop_dims, (list, tuple)) and len(crop_dims) == 2 and min(crop_dims) < 180:
        stages.append("Reference conditioning")
        reasons.append(f"Reference crop resolution is too low ({crop_dims[0]}x{crop_dims[1]}), risking fine-detail loss.")
    if gpu_invoked and not box_2d and "multi" in route:
        stages.append("Reference conditioning")
        reasons.append("Multi-piece route executed without per-item box_2d localization.")

    # 5. GPU Identity Missing When Expected
    if gpu_invoked and (not runpod_id or str(runpod_id) in ("N/A", "gpu_direct")):
        stages.append("GPU inference")
        reasons.append("GPU execution flagged active but valid RunPod/GPU job ID was not recorded.")

    # 6. Segmentation & Count Mismatch
    det_cnt = int(val.get("detected_count") or 0)
    exp_cnt = int(val.get("expected_count") or 1)
    if det_cnt == 0:
        stages.append("Segmentation")
        reasons.append("Zero foreground garment contours detected on studio output canvas (blank or over-thresholded output).")
    elif det_cnt != exp_cnt or "item count" in err_joined or "missing outfit" in err_joined:
        if "multi" in route or "outfit" in expected_cat or "suit" in expected_cat or "saree" in expected_cat or "kurta" in expected_cat:
            stages.append("Outfit grouping" if det_cnt < exp_cnt else "Segmentation")
        else:
            stages.append("Segmentation")
        reasons.append(f"Item count mismatch: detected {det_cnt} foreground contour(s) vs expected {exp_cnt}.")

    # 7. Geometry / Neckline / Silhouette
    geom_ok = val.get("geometry_verified", True)
    neck_ok = val.get("neckline_verified", True)
    sil_fid = detailed.get("silhouette_fidelity")
    if not geom_ok or not neck_ok or (isinstance(sil_fid, (int, float)) and sil_fid < 0.72):
        stages.append("Geometry preservation")
        if not neck_ok:
            reasons.append("Neckline or collar geometry diverged (possible collar inversion or missing V-neck/slit).")
        elif not geom_ok:
            gm = val.get("geometry_metrics") or {}
            reasons.append(f"Trouser/garment silhouette geometry failed check ({', '.join(gm.get('errors') or ['profile drift'])}).")
        else:
            reasons.append(f"Low silhouette structural fidelity ({sil_fid:.0%}).")

    # 8. Pattern / Embroidery / Border
    pat_fid = detailed.get("pattern_fidelity")
    emb_fid = detailed.get("embroidery_fidelity")
    brd_fid = detailed.get("border_fidelity")
    if (
        (isinstance(pat_fid, (int, float)) and pat_fid < 0.45)
        or (isinstance(emb_fid, (int, float)) and emb_fid < 0.45)
        or (isinstance(brd_fid, (int, float)) and brd_fid < 0.45)
        or "border" in err_joined
        or "embroid" in err_joined
        or "pattern" in err_joined
    ):
        stages.append("Pattern preservation")
        reasons.append(
            f"Surface pattern/embroidery/border fidelity dropped (pattern={pat_fid}, embroidery={emb_fid}, border={brd_fid})."
        )

    # 9. Prompt Builder Checks
    if "checked" in expected_cat or "check" in (result_entry.get("title") or "").lower():
        if final_prompt and "check" not in final_prompt and "plaid" not in final_prompt:
            stages.append("Prompt builder")
            reasons.append("Checked/plaid prompt lock instructions were missing from final generation prompt.")

    # 10. Colour Validation
    delta_e = val.get("delta_e")
    if (isinstance(delta_e, (int, float)) and delta_e > 10.0) or "color shift" in err_joined or "delta" in err_joined:
        stages.append("Colour validation")
        chrom = val.get("chromatic_delta")
        light = val.get("lightness_delta")
        reasons.append(
            f"CIEDE2000 colour delta exceeded gate (ΔE₀₀={delta_e}, chromatic={chrom}, lightness={light})."
        )

    # 11. Outfit Grouping Specific Check
    garments = result_entry.get("garments") or []
    outfit_grp = result_entry.get("outfit_group")
    if len(garments) > 1 and "unrelated" in (result_entry.get("title") or "").lower() and outfit_grp is not None:
        stages.append("Outfit grouping")
        reasons.append("Unrelated garments were incorrectly grouped into an outfit ensemble.")
    elif any(k in expected_cat for k in ("saree", "salwar", "kurta_pajama")) and len(garments) < 2 and exp_cnt > 1:
        stages.append("Outfit grouping")
        reasons.append("Multi-piece ethnic ensemble was not separated into linked constituent garments.")

    if not stages:
        stages.append("Colour validation" if isinstance(delta_e, (int, float)) and delta_e > 4.0 else "Geometry preservation")
    if not reasons:
        reasons.append(val.get("count_status") or "Overall weighted fidelity score fell below silver/gold threshold.")

    # Deduplicate preserving order
    ordered_stages: list[str] = []
    for st in stages:
        if st not in ordered_stages:
            ordered_stages.append(st)

    primary = ordered_stages[0]
    secondary = ordered_stages[1:]
    code_refs: list[str] = []
    for st in ordered_stages[:3]:
        for ref in _STAGE_CODE_REFS.get(st, []):
            if ref not in code_refs:
                code_refs.append(ref)

    return {
        "primary_stage": primary,
        "secondary_stages": secondary,
        "root_cause_summary": " | ".join(reasons[:4]),
        "code_references": code_refs,
        "captured_logs": logs[-25:],
    }
