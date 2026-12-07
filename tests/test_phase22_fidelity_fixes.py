"""Phase 2.2 Verification & Regression Suite: Colour Calibration, Checked Patterns,
Multi-Piece Ensembles, Unrelated Separates Guard, and Production Web UI/API Parity.
"""
from __future__ import annotations

import io
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw
import pytest

from app.core.ai_generation.prompt_generator import _build_final_prompt
from app.core.image_processing.smart_router import (
    ProcessingRoute,
    classify_image_processing_route,
    detect_multi_piece_studio_ensemble,
)
from app.core.image_processing.studio_composer import validate_product_output
from app.schemas.outfit_grouping import create_parent_outfit_from_items


def _make_check_shirt_img(base_rgb: tuple[int, int, int], line_rgb: tuple[int, int, int]) -> Image.Image:
    """Create a synthetic studio gingham/plaid shirt silhouette on pure white background."""
    img = Image.new("RGB", (512, 512), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    # Shirt torso + sleeves
    draw.rectangle([150, 90, 362, 420], fill=base_rgb)
    draw.polygon([(150, 90), (70, 175), (95, 215), (150, 155)], fill=base_rgb)
    draw.polygon([(362, 90), (442, 175), (417, 215), (362, 155)], fill=base_rgb)

    arr = np.array(img)
    fg = (arr[:, :, 0] < 250) | (arr[:, :, 1] < 250) | (arr[:, :, 2] < 250)
    # Add crisp high-contrast check lines (some white grid lines too, which previously broke component counting)
    for y in range(90, 421, 16):
        arr[y : y + 3, :, :] = np.where(fg[y : y + 3, :, None], line_rgb, arr[y : y + 3, :, :])
    for x in range(70, 443, 16):
        arr[:, x : x + 3, :] = np.where(fg[:, x : x + 3, None], line_rgb, arr[:, x : x + 3, :])
    return Image.fromarray(arr)


def _make_burgundy_gown(base_rgb: tuple[int, int, int], with_specular: bool = True) -> Image.Image:
    """Create a synthetic burgundy satin evening gown with optional studio specular sheen."""
    img = Image.new("RGB", (512, 512), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    # Bodice + flared A-line skirt
    draw.polygon([(205, 75), (307, 75), (290, 195), (222, 195)], fill=base_rgb)
    draw.polygon([(222, 195), (290, 195), (415, 475), (97, 475)], fill=base_rgb)
    if with_specular:
        # Soft satin highlight folds along skirt
        sheen = tuple(min(255, c + 48) for c in base_rgb)
        draw.polygon([(245, 200), (262, 200), (285, 470), (242, 470)], fill=sheen)
        draw.polygon([(275, 210), (288, 210), (345, 470), (318, 470)], fill=sheen)
    return img


class TestCheckedGarmentAndColorValidation:
    """Covers Cases 6 (Checked Shirt) & 14 (Burgundy Evening Gown)."""

    def test_checked_shirt_keeps_single_silhouette_and_validates_color(self):
        # Light checks with near-white cross-lines used to fracture output into 9+ components
        src = _make_check_shirt_img((55, 85, 145), (249, 249, 249))
        out = _make_check_shirt_img((58, 88, 148), (249, 249, 249))

        res = validate_product_output(
            src,
            out,
            expected_count=1,
            plan={
                "category": "upper_clothes",
                "recognized_label": "Navy Checked Formal Shirt",
                "pattern_and_embroidery": "navy and white gingham check pattern",
            },
        )
        assert res["detected_count"] == 1
        assert res["count_status"] == "1/1 Items Verified"
        assert res["delta_e"] <= 10.0
        assert res["verified"] is True

    def test_checked_shirt_rejects_genuine_color_shift(self):
        src = _make_check_shirt_img((45, 80, 150), (235, 235, 235))
        out = _make_check_shirt_img((175, 45, 45), (235, 235, 235))

        res = validate_product_output(
            src,
            out,
            expected_count=1,
            plan={"category": "upper_clothes", "recognized_label": "Checked Formal Shirt"},
        )
        assert res["verified"] is False
        assert res["quality_tier"] == "rejected"
        assert res["delta_e"] > 10.0

    def test_letterbox_padded_gray_wall_stripped_without_lightness_inflation(self):
        # Reproduce a dark forest-green jacket photographed against a light-gray studio wall (~208),
        # padded symmetrically left/right with pure white #FFFFFF as _fit_square_white_canvas does.
        src = Image.new("RGB", (512, 512), (255, 255, 255))
        draw = ImageDraw.Draw(src)
        draw.rectangle([100, 20, 412, 492], fill=(208, 206, 209))  # Gray photo wall
        draw.rectangle([155, 110, 357, 390], fill=(42, 62, 45))   # Dark green jacket

        out = Image.new("RGB", (512, 512), (255, 255, 255))
        ImageDraw.Draw(out).rectangle([155, 110, 357, 390], fill=(44, 64, 46))

        res = validate_product_output(
            src,
            out,
            expected_count=1,
            plan={"category": "jacket", "recognized_label": "Dark Green Work Jacket"},
        )
        assert res["verified"] is True
        assert res["delta_e"] <= 4.0

    def test_unavailable_embroidery_blocks_auto_approval_and_reports_coverage(self):
        # Source image has smooth flat fabric (border/embroidery unmeasurable), yet plan explicitly expects embroidery
        src = Image.new("RGB", (512, 512), (255, 255, 255))
        ImageDraw.Draw(src).rectangle([140, 60, 372, 460], fill=(35, 95, 140))
        out = Image.new("RGB", (512, 512), (255, 255, 255))
        ImageDraw.Draw(out).rectangle([140, 60, 372, 460], fill=(36, 97, 142))

        res = validate_product_output(
            src,
            out,
            expected_count=1,
            plan={"category": "kurta", "recognized_label": "Blue Embroidered Kurta", "has_embroidery": True},
        )
        assert res["verified"] is False
        assert res["quality_tier"] == "needs_review"
        assert res["metric_states"]["embroidery"] == "unavailable"
        assert res["validation_coverage"] < 1.0

    def test_burgundy_satin_sheen_passes_while_real_dye_shift_rejects(self):
        src_dark = _make_burgundy_gown((98, 22, 38), with_specular=False)
        out_lit_satin = _make_burgundy_gown((112, 28, 46), with_specular=True)
        out_navy_wrong = _make_burgundy_gown((28, 46, 120), with_specular=True)

        pass_res = validate_product_output(
            src_dark,
            out_lit_satin,
            expected_count=1,
            plan={"category": "dress", "recognized_label": "Burgundy Evening Ball Gown"},
        )
        assert pass_res["verified"] is True
        assert pass_res["delta_e"] <= 10.0
        assert pass_res["chromatic_delta"] is not None

        reject_res = validate_product_output(
            src_dark,
            out_navy_wrong,
            expected_count=1,
            plan={"category": "dress", "recognized_label": "Burgundy Evening Ball Gown"},
        )
        assert reject_res["verified"] is False
        assert reject_res["quality_tier"] == "rejected"
        assert reject_res["delta_e"] > 10.0


class TestMultiPieceEnsemblesAndSmartRouting:
    """Covers Cases 3, 4, 5 (Saree, Salwar Suit, Kurta Pajama), Case 12 (Unrelated), and Studio Ensemble Routing."""

    def test_stacked_studio_kurta_pajama_detects_multi_piece_route_d(self):
        # Vertical 512x800 studio image: wide kurta sleeves top, narrower trousers below
        img = Image.new("RGB", (512, 800), (255, 255, 255))
        draw = ImageDraw.Draw(img)
        draw.rectangle([30, 60, 482, 470], fill=(215, 200, 175))   # wide sleeves + kurta body
        draw.rectangle([175, 470, 337, 760], fill=(225, 215, 195)) # narrower pajama legs

        is_multi, cnt, _ = detect_multi_piece_studio_ensemble(img)
        assert is_multi is True
        assert cnt == 2

        route_info = classify_image_processing_route(img, target_garment="all")
        assert route_info.route == ProcessingRoute.ROUTE_D_MULTI_PIECE_OUTFIT

    def test_single_studio_flare_dress_does_not_false_trigger_route_d(self):
        # Continuous flared A-line dress must stay Route A (single isolated garment)
        img = Image.new("RGB", (512, 800), (255, 255, 255))
        draw = ImageDraw.Draw(img)
        draw.polygon([(190, 70), (322, 70), (455, 760), (57, 760)], fill=(120, 28, 45))

        is_multi, cnt, _ = detect_multi_piece_studio_ensemble(img)
        assert is_multi is False
        assert cnt == 1

    def test_outfit_grouping_separates_ethnic_sets_and_rejects_unrelated_items(self):
        # 1. Saree + Blouse
        saree_outfit = create_parent_outfit_from_items(
            job_id="test_saree",
            garment_items=[
                {"id": "g1", "category": "saree", "recognized_label": "Kanjivaram Silk Saree", "is_part_of_ensemble": True},
                {"id": "g2", "category": "upper_clothes", "recognized_label": "Matching Zari Blouse", "is_part_of_ensemble": True},
            ],
            complete_outfit_preview_url="/api/outputs/test_saree_outfit_preview.png",
        )
        assert saree_outfit is not None
        assert saree_outfit.outfit_category == "saree_set"
        assert saree_outfit.physical_garment_count == 2
        assert saree_outfit.complete_outfit_preview == "/api/outputs/test_saree_outfit_preview.png"

        # 2. Male Kurta + Pajama
        kurta_outfit = create_parent_outfit_from_items(
            job_id="test_kp",
            garment_items=[
                {"id": "g1", "category": "kurta", "recognized_label": "Cream Embroidered Men's Kurta", "gender_category": "male", "is_part_of_ensemble": True},
                {"id": "g2", "category": "pants", "recognized_label": "White Cotton Pajama", "gender_category": "male", "is_part_of_ensemble": True},
            ],
        )
        assert kurta_outfit is not None
        assert kurta_outfit.outfit_category == "kurta_pajama"
        assert kurta_outfit.gender_category == "male"

        # 3. Unrelated Casual Work Jacket + Carpenter Jeans MUST NOT group into an outfit
        unrelated = create_parent_outfit_from_items(
            job_id="test_unrelated",
            garment_items=[
                {"id": "g1", "category": "upper_clothes", "recognized_label": "Forest Green Work Jacket", "is_part_of_ensemble": False},
                {"id": "g2", "category": "pants", "recognized_label": "Baggy Indigo Carpenter Jeans", "is_part_of_ensemble": False},
            ],
        )
        assert unrelated is None

    def test_prompt_builder_locks_checks_and_saree_drape(self):
        checked_prompt = _build_final_prompt(
            garment_description="Brown and navy plaid long-sleeve button-down checked shirt",
            category="upper_clothes",
            recognized_label="Checked Formal Shirt",
            pattern_and_embroidery="multi-color woven tartan plaid check pattern",
            collar_style="spread",
            closure_type="button-down",
        )
        assert "CRITICAL CHECKED / PLAID PATTERN GEOMETRY FIDELITY" in checked_prompt

        saree_prompt = _build_final_prompt(
            garment_description="Crimson silk saree with golden zari pallu and wide temple border",
            category="saree",
            recognized_label="Crimson Zari Silk Saree",
            has_logo=False,
        )
        assert "CRITICAL SAREE PRESERVATION" in saree_prompt
        assert "STRICTLY ZERO ADDED LOGOS / UNBRANDED" in saree_prompt

    def test_dynamic_ethnic_bottom_palazzo_vs_sharara_vs_churidar(self):
        palazzo_prompt = _build_final_prompt(
            garment_description="Black wide-leg palazzo pants with heavy gold floral embroidery border along ankle hems",
            category="palazzo",
            recognized_label="Black Embroidered Palazzo Pants",
            trouser_fit="wide_leg_palazzo",
            pattern_and_embroidery={
                "has_embroidery": True,
                "regions": {"bottom_border": "heavy gold floral border along wide ankle hems"},
            },
        )
        assert "wide-leg palazzo pants" in palazzo_prompt.lower()
        assert "heavy gold floral border along wide ankle hems" in palazzo_prompt.lower()
        assert "churidar ankle gathers" in palazzo_prompt.lower()  # In STRICT NEGATIVE CONSTRAINTS!
        assert "CRITICAL LOWER-HEM EMBROIDERY & BORDER PRESERVATION" in palazzo_prompt

        churidar_prompt = _build_final_prompt(
            garment_description="Maroon fitted churidar pants with ankle churis",
            category="churidar",
            recognized_label="Maroon Fitted Churidar",
            trouser_fit="skinny_churidar_gathers",
        )
        assert "soft ankle gathers / churis" in churidar_prompt.lower()
        assert "wide flared palazzo legs" in churidar_prompt.lower()  # In negative constraints!

    def test_real_studio_kurta_image_routing_if_present(self):
        kp_path = Path("input/wwwwwwwwwww.jpg")
        if kp_path.exists():
            img = Image.open(kp_path).convert("RGB")
            route_info = classify_image_processing_route(img, target_garment="all")
            assert route_info.route == ProcessingRoute.ROUTE_D_MULTI_PIECE_OUTFIT


class TestProductionWebUIApiIntegration:
    """Verifies FastAPI route formatting, schema serialization, and /ui without stale stubs."""

    def test_cloth_generates_one_complete_outfit_for_kurta_pants_and_dupatta(self):
        from app.api.studio_routes import _format_garment_items
        from app.core.pipeline.pipeline_config import OUTPUT_DIR
        from app.core.pipeline.studio_pipeline import process_garment_pipeline
        from app.main import STATIC_DIR, app
        from app.schemas import ProcessGarmentResponse

        src_shirt = _make_check_shirt_img((45, 85, 145), (249, 249, 249))
        # Non-white scene photo so Smart Router invokes Vision + GPU reconstruction rather than Route A bypass
        scene_photo = src_shirt.copy()
        arr = np.array(scene_photo)
        is_bg = (arr[:, :, 0] > 250) & (arr[:, :, 1] > 250) & (arr[:, :, 2] > 250)
        arr[is_bg] = (195, 188, 178)
        scene_photo = Image.fromarray(arr)
        buf = io.BytesIO()
        scene_photo.save(buf, format="PNG")
        img_bytes = buf.getvalue()

        mock_plans = [
            {
                "category": "kurta",
                "recognized_label": "White Embroidered Kurta",
                "garment_description": "White kurta with pink floral embroidery",
                "item_count": 1,
                "gender_category": "female",
                "is_part_of_ensemble": True,
                "ensemble_role": "upper_kurta",
                "box_2d": [50, 80, 620, 920],
                "wearer_exclusion_boxes": [[60, 450, 130, 550]],
                "prompt": "Navy checked kurta studio prompt",
                "negative_constraints": "human skin",
                "prompt_source": "test_vision",
                "vision_reasoning": "Detected kurta, matching pants and draped dupatta",
            },
            {
                "category": "pants",
                "recognized_label": "White Straight-Cut Pants",
                "garment_description": "Straight-cut white cotton pants",
                "item_count": 1,
                "gender_category": "female",
                "is_part_of_ensemble": True,
                "ensemble_role": "lower_pajama",
                "box_2d": [520, 250, 960, 750],
                "prompt": "Cream pajama studio prompt",
                "negative_constraints": "human skin",
                "prompt_source": "test_vision",
                "vision_reasoning": "Lower garment component",
            },
            {
                "category": "dupatta",
                "recognized_label": "White Dupatta",
                "garment_description": "Ivory dupatta with a pink embroidered border",
                "item_count": 1,
                "gender_category": "female",
                "is_part_of_ensemble": True,
                "ensemble_role": "dupatta",
                "box_2d": [160, 80, 900, 720],
                "prompt": "Isolated dupatta prompt",
            },
        ]

        def fake_gpu(**kwargs):
            return src_shirt.resize((kwargs["width"], kwargs["height"])), {
                "runpod_job_id": "rp-live-test-1",
                "model": "Qwen/Qwen-Image-2.1-Turbo",
                "gpu_name": "NVIDIA A40",
                "seed": 42,
                "inference_time_sec": 3.5,
            }

        with (
            patch("app.core.pipeline.studio_pipeline.analyze_garment_and_build_prompts", return_value=mock_plans),
            patch("app.core.pipeline.studio_pipeline.generate_image_via_flux1", side_effect=fake_gpu) as gpu,
        ):
            raw_res = process_garment_pipeline(image_bytes=img_bytes, target_garment="all")

        gpu.assert_called_once()
        call = gpu.call_args.kwargs
        full_reference, drape_reference = call["reference_image"]
        assert drape_reference.size == (328, 379)
        assert full_reference.size == (430, 466)
        assert full_reference.getpixel((215, 25)) == (255, 255, 255)  # Wearer exclusion
        assert full_reference.getpixel((20, 450)) == (255, 255, 255)  # Outside the garment boxes
        assert full_reference.getpixel((210, 150)) == scene_photo.getpixel((251, 176))
        assert full_reference.getpixel((60, 400)) == scene_photo.getpixel((101, 426))  # Drape
        assert call["prompt"].startswith("Create one front-facing apparel catalog photograph")
        assert "empty garment openings" in call["prompt"]
        assert "one assembled outfit" in call["prompt"]
        assert call["negative_prompt"] is None
        assert "pink floral embroidery" in call["prompt"]
        assert "Straight-cut white cotton pants" in call["prompt"]
        assert "Ivory dupatta with a pink embroidered border" in call["prompt"]

        # Validate exact FastAPI response_model=ProcessGarmentResponse serialization
        formatted = _format_garment_items(raw_res, "http://127.0.0.1:8000", include_base64=False)
        response_model = ProcessGarmentResponse(
            success=True,
            status=raw_res["status"],
            message=raw_res["message"],
            job_id=raw_res["job_id"],
            mode=raw_res["mode"],
            processing_route=raw_res.get("processing_route"),
            outfit_group=raw_res.get("outfit_group"),
            scene_type=raw_res["scene_type"],
            processing_time_sec=round(raw_res.get("execution_time_ms", 0) / 1000.0, 2),
            execution_time_ms=raw_res["execution_time_ms"],
            total_garments=len(formatted),
            garments=formatted,
            total_detected=raw_res["total_detected"],
            total_extracted=raw_res["total_extracted"],
            garments_found=raw_res["garments_found"],
            diagnostics=raw_res["diagnostics"],
        )
        payload = response_model.model_dump()
        assert len(payload["garments"]) == 1
        g0 = payload["garments"][0]
        assert g0["runpod_job_id"] == "rp-live-test-1"
        assert g0["gpu_job_id"] == "rp-live-test-1"
        assert g0["trace"]["vision_plan"]["outfit_component_count"] == 3
        assert g0["detected_item_count"] == 3
        metrics = g0["validation_metrics"]
        assert metrics["quality_tier"] == "needs_review"
        assert metrics["validation_scope"] == "assembled_outfit"
        assert metrics["verified"] is False
        assert metrics["source_component_count"] == 3
        assert "delta_e" not in metrics
        assert "border_preservation_score" not in metrics
        assert "crop_dimensions" in g0["trace"]
        assert payload["outfit_group"]["outfit_category"] == "salwar_suit"
        assert payload["outfit_group"]["component_count"] == 3
        assert all(not component["output_png_url"] for component in payload["outfit_group"]["components"])
        preview_url = payload["outfit_group"]["complete_outfit_preview"]
        assert preview_url == "/api/outputs/" + Path(g0["output_png_url"]).name
        preview_file = OUTPUT_DIR / Path(preview_url).name
        assert preview_file.exists()

        # Cleanup generated test files in OUTPUT_DIR
        for g in payload["garments"]:
            (OUTPUT_DIR / Path(g["output_png_url"]).name).unlink(missing_ok=True)

        assert "/api/generate-cloth" in app.openapi()["paths"]
        assert "/api/generate-jewelry" in app.openapi()["paths"]
        assert "/api/background-removal" not in app.openapi()["paths"]
        html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
        assert "Complete Outfit Preview" in html
        assert "GARMENT NEEDS REVIEW" in html
        assert "OUTFIT NEEDS REVIEW" in html
        assert "Reconstruction Prompt:" in html


def test_outfit_reference_keeps_full_source_when_a_piece_has_no_usable_box():
    from app.core.pipeline.studio_pipeline import _prepare_outfit_reference

    source = Image.new("RGB", (300, 600), "navy")
    boxes = [[0.2, 0.1, 0.7, 0.9], None]
    assert _prepare_outfit_reference(source, boxes, None).tobytes() == source.tobytes()
    too_large = [[0, 0, 900, 900]]
    assert _prepare_outfit_reference(source, boxes, too_large).tobytes() == source.tobytes()


@pytest.mark.parametrize("has_wearer", [False, True])
def test_outfit_submits_once_even_if_a_wearer_remains(tmp_path, has_wearer):
    from app.core.pipeline import studio_pipeline as pipeline

    source = Image.new("RGB", (300, 600), "navy")
    catalog = Image.new("RGB", (2048, 2048), "white")
    plan = {
        "category": "salwar_suit",
        "recognized_label": "Salwar Suit",
        "prompt": "Ghost mannequin product photo",
        "outfit_component_count": 3,
        "outfit_component_boxes": [],
    }
    with (
        patch.object(pipeline, "OUTPUT_DIR", tmp_path),
        patch.object(pipeline, "generate_image_via_flux1", return_value=(catalog, {})) as gpu,
        patch.object(pipeline, "detect_human_presence", return_value=has_wearer),
    ):
        if has_wearer:
            with pytest.raises(RuntimeError, match="could not remove the wearer"):
                pipeline._process_single_planned_garment(0, plan, 1, source, "outfit", False, None)
            assert not list(tmp_path.iterdir())
        else:
            result, _, _ = pipeline._process_single_planned_garment(0, plan, 1, source, "outfit", False, None)
            assert result["trace"]["wearer_removal_retry"] is False
            assert (tmp_path / result["image"]).read_bytes().startswith(b"\x89PNG")

    gpu.assert_called_once()
    assert "empty garment openings" in gpu.call_args.kwargs["prompt"]


def test_cloth_rejects_worker_output_with_unexpected_resolution():
    from app.core.pipeline.studio_pipeline import prepare_cloth_canvas

    with pytest.raises(RuntimeError, match="requested 2048x2048 cloth image"):
        prepare_cloth_canvas(Image.new("RGB", (1024, 1024), "white"))


def test_two_separate_clothing_outputs_submit_exactly_two_generations(tmp_path):
    from app.core.pipeline import studio_pipeline as pipeline

    source = Image.new("RGB", (256, 320), "navy")
    rendered = Image.new("RGB", (2048, 2048), "white")
    plans = [
        {"category": "upper_clothes", "recognized_label": label, "garment_description": label, "prompt": label}
        for label in ("Blue shirt", "Green blouse")
    ]
    with (
        patch.object(pipeline, "OUTPUT_DIR", tmp_path),
        patch.object(pipeline, "analyze_garment_and_build_prompts", return_value=plans),
        patch.object(pipeline, "validate_product_output", return_value={"verified": True}),
        patch.object(pipeline, "generate_image_via_flux1", return_value=(rendered, {"credits": 3})) as generate,
    ):
        result = pipeline.execute_studio_generation(source, "two-items", target_garment="upper_clothes")

    assert generate.call_count == result["total_garments"] == 2
    assert {photo.name for photo in tmp_path.iterdir()} == {
        "two-items_garment_001.png", "two-items_garment_002.png",
    }
    assert all(call.kwargs["require_native_size"] for call in generate.call_args_list)


@pytest.mark.parametrize("top_label", ["Red dress shirt", "Red suit jacket"])
def test_matching_top_and_trousers_generate_separate_catalogue_images(tmp_path, top_label):
    from app.core.pipeline import studio_pipeline as pipeline

    source = Image.new("RGB", (600, 600), "white")
    source.paste("red", (48, 55, 287, 405))
    source.paste("black", (320, 85, 531, 565))
    assert classify_image_processing_route(source, target_garment="pants").route == ProcessingRoute.ROUTE_D_MULTI_PIECE_OUTFIT

    plans = [
        {"category": "upper_clothes", "recognized_label": top_label, "box_2d": [92, 80, 675, 478]},
        {"category": "pants", "recognized_label": "Black trousers", "box_2d": [142, 533, 942, 885]},
    ]
    for plan in plans:
        plan.update(garment_description=plan["recognized_label"], is_part_of_ensemble=True, matching_set_id="set-1")
    assert create_parent_outfit_from_items("separates", plans) is not None

    output = Image.new("RGB", (2048, 2048), "white")
    with (
        patch.object(pipeline, "OUTPUT_DIR", tmp_path),
        patch.object(pipeline, "analyze_garment_and_build_prompts", return_value=plans),
        patch.object(pipeline, "validate_product_output", return_value={"verified": True}),
        patch.object(pipeline, "generate_image_via_flux1", return_value=(output, {})) as generate,
    ):
        result = pipeline.execute_studio_generation(source, "separates")

    assert result["outfit_group"] is None
    assert [item["category"] for item in result["garments"]] == ["upper_clothes", "pants"]
    assert generate.call_count == 2
    requests = [call.kwargs for call in generate.call_args_list]
    top = next(request for request in requests if f"Product: {top_label}" in request["prompt"])
    pants = next(request for request in requests if "Product: Black trousers" in request["prompt"])
    assert "Remove separate trousers" in top["prompt"]
    assert "waistband is the highest edge" in pants["prompt"]
    top_pixels = np.asarray(top["reference_image"])
    pants_pixels = np.asarray(pants["reference_image"])
    assert np.any(np.all(top_pixels == (255, 0, 0), axis=2))
    assert not np.any(np.all(top_pixels == (0, 0, 0), axis=2))
    assert np.any(np.all(pants_pixels == (0, 0, 0), axis=2))
    assert not np.any(np.all(pants_pixels == (255, 0, 0), axis=2))
    assert all(request["require_native_size"] for request in requests)


def test_single_outfit_anarkali_with_dupatta_consolidates_without_collapse():
    """Single-piece dress/Anarkali + dupatta (with no separate bottom wear) consolidates into 1 image
    rendering BOTH the full gown and draped dupatta together, while 3-piece suits stay separate."""
    from app.core.ai_generation.prompt_generator import _build_final_prompt, _consolidate_single_outfit_with_dupatta

    # 1. Single-piece Black Anarkali Gown + Dupatta -> must consolidate into ONE unified 'dress' entry
    raw_single = [
        {
            "category": "dress",
            "recognized_label": "Black Anarkali Dress with Embroidery and Dupatta",
            "garment_description": "Floor-length black flared Anarkali gown with gold floral booti embroidery, round slit neckline, and embroidered hem border.",
            "silhouette": {"silhouette_type": "flared_anarkali_gown", "garment_length": "floor_length"},
            "sleeves": {"length": "three_quarter"},
            "box_2d": [160, 260, 960, 740],
        },
        {
            "category": "dupatta",
            "recognized_label": "Black Dupatta with Gold Trim",
            "garment_description": "Sheer black dupatta with double gold gota trim and delicate tassel",
            "box_2d": [170, 140, 940, 320],
        },
    ]
    consolidated = _consolidate_single_outfit_with_dupatta(raw_single, target_norm="all")
    assert len(consolidated) == 1
    c = consolidated[0]
    assert c["category"] == "dress"
    assert c["includes_dupatta"] is True
    assert c["box_2d"] == [160, 140, 960, 740]

    # Must NEVER hijack into standalone dupatta cone!
    prompt_single = _build_final_prompt(
        garment_description=c["garment_description"],
        category=c["category"],
        recognized_label=c["recognized_label"],
        silhouette="flared_anarkali_gown",
        sleeve_length="three_quarter",
        has_collar=False,
        neckline_shape="round_neck",
        includes_dupatta=c["includes_dupatta"],
        dupatta_description=c["dupatta_description"],
    )
    assert "EXCLUSIVELY the standalone traditional dupatta" not in prompt_single
    assert "ONE COMPLETE SINGLE-OUTFIT STUDIO SET" in prompt_single
    assert "ABSOLUTELY DO NOT generate only a narrow standalone folded dupatta cone" in prompt_single
    assert "THREE-QUARTER" in prompt_single.upper() or "3/4 SLEEVE LOCK" in prompt_single.upper()
    assert "standalone folded dupatta without dress" in prompt_single

    # 2. Multi-piece 3-piece suit (Kurta + Palazzo + Dupatta) must STAY 3 separate pieces!
    raw_three_piece = [
        {"category": "upper_clothes", "recognized_label": "Black Embroidered Kurta", "garment_description": "Kurta"},
        {"category": "palazzo", "recognized_label": "Black Wide Palazzo", "garment_description": "Palazzo"},
        {"category": "dupatta", "recognized_label": "Black Dupatta", "garment_description": "Dupatta"},
    ]
    kept_separate = _consolidate_single_outfit_with_dupatta(raw_three_piece, target_norm="all")
    assert len(kept_separate) == 3

    # 3. Standalone dress WITHOUT dupatta must keep dupatta excluded
    prompt_no_dup = _build_final_prompt(
        garment_description="Burgundy satin off-shoulder ball gown with pleated full-length skirt.",
        category="dress",
        recognized_label="Burgundy Evening Ball Gown",
        silhouette="ball_gown",
        neckline_shape="off_shoulder",
        sleeve_length="sleeveless",
        includes_dupatta=False,
    )
    assert "ONE COMPLETE SINGLE-OUTFIT STUDIO SET" not in prompt_no_dup
    assert "dupatta," in prompt_no_dup
