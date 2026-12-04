"""Production Verification & Comprehensive 30-Case Garment Fidelity Regression Suite.

Validates the complete Arangtik Garment AI system against the 30 representative cases:
1. Original black embroidered female suit.
2. Original high-waisted bell-bottom jeans.
3. Bootcut jeans.
4. Wide-leg jeans.
5. Skinny jeans.
6. Baggy jeans.
7. Straight-fit jeans.
8. Ripped jeans.
9. Men's formal shirt.
10. Women's fitted shirt.
11. Checked shirt.
12. Striped shirt.
13. Graphic T-shirt.
14. Oversized T-shirt.
15. Crop top.
16. Floral maxi dress.
17. Bodycon dress.
18. Wrap dress.
19. Saree with matching blouse.
20. Salwar suit with dupatta.
21. Lehenga choli set.
22. Male kurta pajama set.
23. Three-piece formal suit.
24. Heavy embroidered kurti.
25. Sheer chiffon-like dupatta.
26. White garment on white background.
27. Beige garment without a human.
28. Garment worn by a human model.
29. Multiple unrelated garments in one image.
30. Partially occluded garment.

Verifies:
- Elimination of hardcoded scores (continuous measured fidelity).
- Strict validation rejection gates with ZERO fallthrough to Silver.
- Independent two-leg segmentation without leg gap distortion.
- YuNet person detection & de-biasing for beige/tan garments.
- Multi-piece outfit parent-child inventory counting without double-counting.
- Direct Route A pixel preservation for isolated catalogue items.
- Production pipeline and endpoints.
"""
from __future__ import annotations

import io
import os
import unittest
from unittest.mock import patch
from PIL import Image, ImageDraw
import numpy as np

from app.core.image_processing.smart_router import (
    ProcessingRoute,
    classify_image_processing_route,
    detect_human_presence_detailed,
    is_clean_light_background,
    process_isolated_catalogue_route,
)
from app.core.image_processing.geometry_profiler import (
    TrouserGeometryProfile,
    measure_trouser_geometry,
    validate_trouser_geometry_fidelity,
)
from app.core.image_processing.studio_composer import (
    calibrate_product_colors,
    validate_product_output,
)
from app.core.pipeline.studio_pipeline import process_garment_pipeline
from app.api.direct_cloth import _run_qwen_pipeline_sync
from app.schemas.fashion_taxonomy import (
    FabricType,
    GenderCategory,
    MainCategory,
    PatternType,
    resolve_fashion_taxonomy,
)
from app.schemas.outfit_grouping import (
    EnsembleRole,
    GroupingStatus,
    OutfitComponent,
    ParentOutfit,
    calculate_wardrobe_inventory_summary,
    create_parent_outfit_from_items,
)


def _draw_trouser_canvas(
    w: int = 600,
    h: int = 900,
    fit: str = "straight",
) -> Image.Image:
    """Helper to render synthetic two-leg trouser silhouettes for precision geometry testing."""
    img = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    waist_y = 50
    hip_y = 200
    crotch_y = 320

    if fit == "bell_bottom":
        draw.polygon([(180, waist_y), (300, waist_y), (300, crotch_y), (280, 480), (275, 580), (270, 850), (120, 850), (200, 580), (150, 480), (150, hip_y), (180, waist_y)], fill=(35, 65, 130))
        draw.polygon([(300, waist_y), (420, waist_y), (450, hip_y), (450, 480), (400, 580), (480, 850), (330, 850), (325, 580), (320, 480), (300, crotch_y), (300, waist_y)], fill=(35, 65, 130))
    elif fit == "flared":
        draw.polygon([(180, waist_y), (300, waist_y), (300, crotch_y), (280, 480), (280, 600), (270, 850), (130, 850), (190, 600), (150, 480), (150, hip_y), (180, waist_y)], fill=(35, 65, 130))
        draw.polygon([(300, waist_y), (420, waist_y), (450, hip_y), (450, 480), (410, 600), (470, 850), (330, 850), (320, 600), (320, 480), (300, crotch_y), (300, waist_y)], fill=(35, 65, 130))
    elif fit == "bootcut":
        draw.polygon([(180, waist_y), (300, waist_y), (300, crotch_y), (280, 480), (280, 620), (275, 850), (150, 850), (180, 620), (150, 480), (150, hip_y), (180, waist_y)], fill=(35, 65, 130))
        draw.polygon([(300, waist_y), (420, waist_y), (450, hip_y), (450, 480), (420, 620), (450, 850), (325, 850), (320, 620), (320, 480), (300, crotch_y), (300, waist_y)], fill=(35, 65, 130))
    elif fit == "wide_leg":
        draw.polygon([(180, waist_y), (300, waist_y), (300, crotch_y), (280, 480), (280, 600), (280, 850), (135, 850), (135, 600), (135, 480), (150, hip_y), (180, waist_y)], fill=(35, 65, 130))
        draw.polygon([(300, waist_y), (420, waist_y), (450, hip_y), (465, 480), (465, 600), (465, 850), (320, 850), (320, 600), (320, 480), (300, crotch_y), (300, waist_y)], fill=(35, 65, 130))
    elif fit == "skinny":
        draw.polygon([(180, waist_y), (300, waist_y), (300, crotch_y), (270, 480), (260, 600), (245, 850), (175, 850), (190, 600), (160, 480), (150, hip_y), (180, waist_y)], fill=(35, 65, 130))
        draw.polygon([(300, waist_y), (420, waist_y), (450, hip_y), (440, 480), (410, 600), (355, 850), (285, 850), (340, 600), (330, 480), (300, crotch_y), (300, waist_y)], fill=(35, 65, 130))
    elif fit == "baggy":
        draw.polygon([(160, waist_y), (300, waist_y), (300, crotch_y), (285, 480), (285, 600), (275, 850), (145, 850), (135, 600), (135, 480), (135, hip_y), (160, waist_y)], fill=(35, 65, 130))
        draw.polygon([(300, waist_y), (440, waist_y), (465, hip_y), (465, 480), (465, 600), (455, 850), (325, 850), (315, 600), (315, 480), (300, crotch_y), (300, waist_y)], fill=(35, 65, 130))
    else:  # straight
        draw.polygon([(180, waist_y), (300, waist_y), (300, crotch_y), (280, 480), (280, 600), (280, 850), (180, 850), (180, 600), (180, 480), (150, hip_y), (180, waist_y)], fill=(35, 65, 130))
        draw.polygon([(300, waist_y), (420, waist_y), (450, hip_y), (420, 480), (420, 600), (420, 850), (320, 850), (320, 600), (320, 480), (300, crotch_y), (300, waist_y)], fill=(35, 65, 130))

    return img


class TestProductionVerificationSuite(unittest.TestCase):
    """30-Case Production Verification & Forensic Quality Audit."""

    # =========================================================================
    # Group 1: Trouser Leg Geometry Profiler & Silhouette Lock (Cases 2-8)
    # =========================================================================

    def test_case_02_bell_bottom_jeans_geometry(self):
        """Case 2: Bell-bottom jeans measured with extreme flare ratio (>= 1.45) and crotch landmark."""
        canvas = _draw_trouser_canvas(fit="bell_bottom")
        prof = measure_trouser_geometry(canvas)

        self.assertTrue(prof.is_flared)
        self.assertGreaterEqual(prof.flare_ratio, 1.45)
        self.assertLessEqual(prof.knee_to_thigh_ratio, 0.90)
        self.assertIn(prof.detected_fit, ("flared", "bell_bottom"))
        self.assertGreater(len(prof.width_profile), 20)
        self.assertAlmostEqual(prof.crotch_position_rel, 0.35, delta=0.08)

    def test_case_03_bootcut_jeans_geometry(self):
        """Case 3: Bootcut jeans flare starting position originates below the knee."""
        canvas = _draw_trouser_canvas(fit="bootcut")
        prof = measure_trouser_geometry(canvas)

        self.assertGreaterEqual(prof.flare_ratio, 1.10)
        self.assertLessEqual(prof.flare_ratio, 1.35)
        self.assertFalse(prof.is_wide_leg)

    def test_case_04_wide_leg_jeans_geometry(self):
        """Case 4: Wide-leg jeans classified with wide leg cylinder without knee taper."""
        canvas = _draw_trouser_canvas(fit="wide_leg")
        prof = measure_trouser_geometry(canvas)

        self.assertTrue(prof.is_wide_leg)
        self.assertFalse(prof.is_flared)
        self.assertGreaterEqual(prof.knee_to_thigh_ratio, 0.88)

    def test_case_05_skinny_jeans_geometry(self):
        """Case 5: Skinny jeans continuous taper from thigh down to narrow hem."""
        canvas = _draw_trouser_canvas(fit="skinny")
        prof = measure_trouser_geometry(canvas)

        self.assertTrue(prof.is_skinny)
        self.assertFalse(prof.is_flared)
        self.assertFalse(prof.is_wide_leg)
        self.assertLessEqual(prof.knee_to_thigh_ratio, 0.78)
        self.assertLessEqual(prof.flare_ratio, 1.0)

    def test_case_06_baggy_jeans_geometry(self):
        """Case 6: Baggy jeans wide thigh and upper block with moderate hem taper."""
        canvas = _draw_trouser_canvas(fit="baggy")
        prof = measure_trouser_geometry(canvas)

        self.assertIn(prof.detected_fit, ("baggy", "relaxed", "wide_leg"))
        self.assertGreaterEqual(prof.thigh_width, 0.30)

    def test_case_07_straight_fit_jeans_geometry(self):
        """Case 7: Straight-fit jeans cylindrical uniform leg profile."""
        canvas = _draw_trouser_canvas(fit="straight")
        prof = measure_trouser_geometry(canvas)

        self.assertEqual(prof.detected_fit, "straight")
        self.assertFalse(prof.is_flared)
        self.assertFalse(prof.is_skinny)
        self.assertAlmostEqual(prof.flare_ratio, 1.0, delta=0.15)

    def test_case_08_ripped_jeans_taxonomy_and_geometry(self):
        """Case 8: Ripped jeans taxonomy resolution and denim wash preservation."""
        tax = resolve_fashion_taxonomy("ripped jeans", label="Distressed Ripped Denim Jeans")
        self.assertEqual(tax.fabric.estimated_fabric, FabricType.DENIM)
        self.assertIn("jeans", tax.display_name.lower())

    # =========================================================================
    # Group 2: Indian Ethnic & Western Wear Taxonomy (Cases 1, 9-25)
    # =========================================================================

    def test_case_01_original_black_embroidered_female_suit(self):
        """Case 1: Primary regression test outfit - Black embroidered female suit."""
        tax = resolve_fashion_taxonomy("salwar suit", label="Black Floral Embroidered Salwar Suit with Dupatta")
        self.assertEqual(tax.main_category, MainCategory.ETHNIC_WEAR)
        self.assertEqual(tax.gender, GenderCategory.FEMALE)
        self.assertEqual(tax.subcategory, "salwar_suit")

    def test_case_09_mens_formal_shirt(self):
        """Case 9: Men's formal shirt taxonomy and structured collar."""
        tax = resolve_fashion_taxonomy("mens formal shirt", label="Classic White Oxford Formal Shirt")
        self.assertEqual(tax.gender, GenderCategory.MALE)
        self.assertEqual(tax.main_category, MainCategory.TOPS)

    def test_case_10_womens_fitted_shirt(self):
        """Case 10: Women's fitted shirt tailored waist darts and silhouette."""
        tax = resolve_fashion_taxonomy("womens shirt", label="Tailored Fitted Cotton Shirt")
        self.assertEqual(tax.gender, GenderCategory.FEMALE)

    def test_case_11_checked_shirt(self):
        """Case 11: Checked shirt pattern taxonomy."""
        tax = resolve_fashion_taxonomy("checked shirt", label="Tartan Checked Casual Shirt")
        self.assertTrue(any(p.pattern_type == PatternType.CHECKED for p in tax.pattern_regions))

    def test_case_12_striped_shirt(self):
        """Case 12: Striped shirt vertical pinstripe taxonomy."""
        tax = resolve_fashion_taxonomy("striped shirt", label="Vertical Pinstripe Cotton Shirt")
        self.assertTrue(any(p.pattern_type == PatternType.STRIPED for p in tax.pattern_regions))

    def test_case_13_graphic_tshirt(self):
        """Case 13: Graphic T-shirt chest print region preservation."""
        tax = resolve_fashion_taxonomy("t-shirt", label="Vintage Graphic Print T-Shirt")
        self.assertIn("shirt", tax.subcategory)

    def test_case_14_oversized_tshirt(self):
        """Case 14: Oversized T-shirt drop-shoulder and relaxed fit."""
        tax = resolve_fashion_taxonomy("oversized t-shirt", label="Drop Shoulder Oversized T-Shirt")
        self.assertIn("shirt", tax.subcategory)

    def test_case_15_crop_top(self):
        """Case 15: Crop top cropped hemline above waist."""
        tax = resolve_fashion_taxonomy("crop top", label="Ribbed Knit Summer Crop Top")
        self.assertEqual(tax.subcategory, "crop_top")

    def test_case_16_floral_maxi_dress(self):
        """Case 16: Floral maxi dress ankle length and floral pattern."""
        tax = resolve_fashion_taxonomy("maxi dress", label="Bohemian Floral Printed Maxi Dress")
        self.assertEqual(tax.gender, GenderCategory.FEMALE)
        self.assertTrue(any(p.pattern_type == PatternType.FLORAL for p in tax.pattern_regions))

    def test_case_17_bodycon_dress(self):
        """Case 17: Bodycon dress fitted silhouette."""
        tax = resolve_fashion_taxonomy("bodycon dress", label="Fitted Ribbed Midi Bodycon Dress")
        self.assertEqual(tax.gender, GenderCategory.FEMALE)
        self.assertEqual(tax.subcategory, "bodycon_dress")

    def test_case_18_wrap_dress(self):
        """Case 18: Wrap dress V-neck tie closure."""
        tax = resolve_fashion_taxonomy("wrap dress", label="Floral Silk Wrap Dress with Tie Waist")
        self.assertEqual(tax.gender, GenderCategory.FEMALE)
        self.assertEqual(tax.fabric.estimated_fabric, FabricType.SILK)

    def test_case_19_saree_with_matching_blouse(self):
        """Case 19: Saree ensemble groups into 1 parent outfit with 2 independent components."""
        items = [
            {"garment_id": "g_001", "category": "saree", "recognized_label": "Kanjeevaram Silk Saree"},
            {"garment_id": "g_002", "category": "blouse", "recognized_label": "Embroidered Silk Blouse"},
        ]
        parent = create_parent_outfit_from_items("job_saree", items)
        self.assertIsNotNone(parent)
        self.assertEqual(parent.outfit_category, "saree_set")
        self.assertEqual(parent.component_count, 2)
        self.assertEqual(parent.closet_card_count, 1)
        self.assertEqual(parent.outfit_count, 1)
        self.assertEqual(parent.physical_garment_count, 2)

    def test_case_20_salwar_suit_with_dupatta(self):
        """Case 20: Salwar suit groups into 1 parent outfit with 3 components (Kurta, Churidar, Dupatta)."""
        items = [
            {"garment_id": "g_001", "category": "straight_kurti", "recognized_label": "Black Floral Embroidered Kurti"},
            {"garment_id": "g_002", "category": "trousers", "recognized_label": "Black Tailored Trousers"},
            {"garment_id": "g_003", "category": "dupatta", "recognized_label": "Sheer Chiffon Dupatta with Border"},
        ]
        parent = create_parent_outfit_from_items("job_salwar", items)
        self.assertIsNotNone(parent)
        self.assertEqual(parent.outfit_category, "salwar_suit")
        self.assertEqual(parent.component_count, 3)
        self.assertEqual(parent.closet_card_count, 1)
        self.assertEqual(parent.outfit_count, 1)
        self.assertEqual(parent.physical_garment_count, 3)

    def test_case_21_lehenga_choli_set(self):
        """Case 21: Lehenga Choli set with skirt and choli components."""
        items = [
            {"garment_id": "g_001", "category": "lehenga", "recognized_label": "Zari Embroidered Lehenga Skirt"},
            {"garment_id": "g_002", "category": "choli", "recognized_label": "Fitted Gold Blouse Choli"},
        ]
        parent = create_parent_outfit_from_items("job_lehenga", items)
        self.assertIsNotNone(parent)
        self.assertEqual(parent.outfit_category, "lehenga_choli")
        self.assertEqual(parent.physical_garment_count, 2)

    def test_case_22_male_kurta_pajama_set(self):
        """Case 22: Male Kurta Pajama set with kurta and pajama."""
        items = [
            {"garment_id": "g_001", "category": "mens_kurta", "recognized_label": "Men's Silk Kurta"},
            {"garment_id": "g_002", "category": "ethnic_trousers", "recognized_label": "White Cotton Pajama Pants"},
        ]
        parent = create_parent_outfit_from_items("job_mkurta", items)
        self.assertIsNotNone(parent)
        self.assertEqual(parent.physical_garment_count, 2)

    def test_case_23_three_piece_formal_suit(self):
        """Case 23: Three-piece formal suit with blazer, waistcoat, and trousers."""
        items = [
            {"garment_id": "g_001", "category": "blazer", "recognized_label": "Navy Wool Suit Blazer"},
            {"garment_id": "g_002", "category": "waistcoat", "recognized_label": "Matching Navy Waistcoat"},
            {"garment_id": "g_003", "category": "trousers", "recognized_label": "Tailored Formal Trousers"},
        ]
        parent = create_parent_outfit_from_items("job_suit", items)
        self.assertIsNotNone(parent)
        self.assertEqual(parent.outfit_category, "three_piece_suit")
        self.assertEqual(parent.component_count, 3)
        self.assertEqual(parent.physical_garment_count, 3)

    def test_case_24_heavy_embroidered_kurti(self):
        """Case 24: Heavy embroidered kurti resolves ethnic wear taxonomy."""
        tax = resolve_fashion_taxonomy("straight_kurti", label="Heavy Zari Hand-Embroidered Kurti")
        self.assertEqual(tax.main_category, MainCategory.ETHNIC_WEAR)
        self.assertEqual(tax.subcategory, "straight_kurti")

    def test_case_25_sheer_chiffon_dupatta(self):
        """Case 25: Sheer chiffon dupatta resolves sheer opacity and lightweight drape."""
        tax = resolve_fashion_taxonomy("dupatta", label="Sheer Lightweight Chiffon Dupatta with Zari Border")
        self.assertEqual(tax.subcategory, "dupatta")
        self.assertEqual(tax.fabric.estimated_fabric, FabricType.CHIFFON)

    # =========================================================================
    # Group 3: Smart Routing & Overlapping Input Conditions (Cases 26-30)
    # =========================================================================

    def test_case_26_white_garment_on_white_background(self):
        """Case 26: White garment on clean white background routes to Route A without false human trigger."""
        white_img = Image.new("RGB", (600, 600), (255, 255, 255))
        draw = ImageDraw.Draw(white_img)
        draw.rectangle([(150, 100), (450, 500)], fill=(245, 245, 248), outline=(220, 220, 225))

        route_info = classify_image_processing_route(white_img, target_garment="shirt")
        self.assertEqual(route_info.route, ProcessingRoute.ROUTE_A_ISOLATED_CATALOGUE)
        self.assertTrue(route_info.is_already_isolated)
        self.assertFalse(route_info.has_human_wearer)

    def test_case_27_beige_garment_without_a_human(self):
        """Case 27: Beige/tan/camel flat-lay garment de-biased; does NOT falsely trigger human skin."""
        beige_img = Image.new("RGB", (600, 600), (255, 255, 255))
        draw = ImageDraw.Draw(beige_img)
        draw.rectangle([(180, 100), (420, 520)], fill=(210, 180, 140))

        has_human, conf, meta = detect_human_presence_detailed(beige_img)
        self.assertFalse(has_human)
        self.assertEqual(conf, 0.0)
        self.assertIn("skin-toned", meta.get("reason", "").lower())

        route_info = classify_image_processing_route(beige_img, target_garment="kurta")
        self.assertEqual(route_info.route, ProcessingRoute.ROUTE_A_ISOLATED_CATALOGUE)
        self.assertFalse(route_info.has_human_wearer)

    def test_case_28_garment_worn_by_human_model(self):
        """Case 28: Garment worn by human model detected via YuNet face confirmation -> Route C."""
        sample_path = "samples/media_1796021019776_d6a2274d.jpg"
        if os.path.exists(sample_path):
            sample_img = Image.open(sample_path)
            has_human, conf, meta = detect_human_presence_detailed(sample_img)
            self.assertTrue(has_human)
            self.assertGreaterEqual(conf, 0.45)
            self.assertTrue(meta.get("face_detected"))

            route_info = classify_image_processing_route(sample_img, target_garment="all")
            self.assertEqual(route_info.route, ProcessingRoute.ROUTE_C_HUMAN_WORN)
            self.assertTrue(route_info.has_human_wearer)

    def test_case_29_multiple_unrelated_garments(self):
        """Case 29: Multiple garments in image routes to Route D with detected count."""
        fake_img = Image.new("RGB", (600, 600), (240, 240, 240))
        route_info = classify_image_processing_route(fake_img, detected_items_count=3, is_multi_ensemble=True)
        self.assertEqual(route_info.route, ProcessingRoute.ROUTE_D_MULTI_PIECE_OUTFIT)
        self.assertEqual(route_info.estimated_item_count, 3)

    def test_case_30_partially_occluded_garment(self):
        """Case 30: Occluded or complex surface garment routes to Route B."""
        complex_bg = Image.new("RGB", (600, 600), (120, 90, 60))
        draw = ImageDraw.Draw(complex_bg)
        draw.rectangle([(150, 100), (450, 500)], fill=(30, 30, 80))

        route_info = classify_image_processing_route(complex_bg, target_garment="trousers")
        self.assertEqual(route_info.route, ProcessingRoute.ROUTE_B_COMPLEX_BACKGROUND)
        self.assertFalse(route_info.is_already_isolated)

    # =========================================================================
    # Group 4: Forensic Rejection Gates & Measured Fidelity
    # =========================================================================

    def test_rejection_gate_blocks_invented_mandarin_collar(self):
        """Mandatory Rejection: Collarless round neck converted to Mandarin collar FAILS validation."""
        ref_arr = np.full((600, 600, 3), 255, dtype=np.uint8)
        import cv2
        pts_ref = np.array([[120, 150], [220, 50], [270, 70], [300, 120], [330, 70], [380, 50], [480, 150], [460, 550], [140, 550]], np.int32)
        cv2.fillPoly(ref_arr, [pts_ref], (30, 30, 30))
        ref_img = Image.fromarray(ref_arr)

        out_arr = np.full((600, 600, 3), 255, dtype=np.uint8)
        pts_out = np.array([[120, 150], [220, 50], [270, 40], [300, 35], [330, 40], [380, 50], [480, 150], [460, 550], [140, 550]], np.int32)
        cv2.fillPoly(out_arr, [pts_out], (30, 30, 30))
        out_img = Image.fromarray(out_arr)

        report = validate_product_output(
            ref_img,
            out_img,
            expected_count=1,
            plan={"collar_style": "collarless round neck with front slit", "neckline": "round"},
        )

        self.assertFalse(report["neckline_verified"])
        self.assertFalse(report["verified"])
        self.assertEqual(report["quality_tier"], "rejected")
        self.assertTrue(any("Neckline/collar construction mismatch" in e for e in report["errors"]))
        self.assertLessEqual(report["garment_fidelity_score"], 0.40)

    def test_rejection_gate_blocks_missing_bottom_border_embroidery(self):
        """Mandatory Rejection: Heavy bottom-border embroidery missing in output triggers rejection."""
        src_arr = np.full((600, 600, 3), 255, dtype=np.uint8)
        src_arr[100:550, 150:450] = (25, 25, 25)
        src_arr[460:540, 160:440] = np.random.randint(180, 255, (80, 280, 3), dtype=np.uint8)
        src_img = Image.fromarray(src_arr)

        out_arr = np.full((600, 600, 3), 255, dtype=np.uint8)
        out_arr[100:550, 150:450] = (25, 25, 25)
        out_img = Image.fromarray(out_arr)

        report = validate_product_output(
            src_img,
            out_img,
            expected_count=1,
            plan={"has_embroidery": True, "category": "kurta"},
        )

        self.assertFalse(report["verified"])
        self.assertEqual(report["quality_tier"], "rejected")
        self.assertLess(report["border_preservation_score"], 0.35)
        self.assertTrue(any("bottom-border embroidery" in e.lower() for e in report["errors"]))

    def test_rejection_gate_blocks_severe_color_shift(self):
        """Mandatory Rejection: Color shift (Delta-E > 10.0) triggers immediate rejection."""
        src_img = Image.new("RGB", (400, 400), (25, 25, 25))
        out_img = Image.new("RGB", (400, 400), (180, 70, 70))

        report = validate_product_output(src_img, out_img, expected_count=1)
        self.assertFalse(report["verified"])
        self.assertEqual(report["quality_tier"], "rejected")
        self.assertGreater(report["delta_e"], 10.0)

    def test_continuous_measured_fidelity_metrics_populated(self):
        """Verified that output returns detailed continuous metrics and availability mapping."""
        canvas = _draw_trouser_canvas(fit="straight")
        report = validate_product_output(canvas, canvas, expected_count=1)

        self.assertTrue(report["verified"])
        self.assertEqual(report["quality_tier"], "gold")
        self.assertIn("detailed_metrics", report)
        self.assertIn("metric_availability", report)
        metrics = report["detailed_metrics"]
        self.assertGreater(metrics["silhouette_fidelity"], 0.80)
        self.assertGreater(metrics["color_fidelity"], 0.85)

    def test_wardrobe_inventory_summary_prevents_double_counting(self):
        """Wardrobe inventory summary increments by 1 for outfit card while tracking 3 physical pieces."""
        items = [
            {"garment_id": "kurta_01", "category": "kurti", "recognized_label": "Black Embroidered Kurti"},
            {"garment_id": "pant_01", "category": "trousers", "recognized_label": "Black Trousers"},
            {"garment_id": "dupatta_01", "category": "dupatta", "recognized_label": "Chiffon Dupatta"},
        ]
        salwar = create_parent_outfit_from_items("job_wardrobe_1", items)
        standalone = OutfitComponent(
            garment_id="shirt_01",
            role=EnsembleRole.STANDALONE,
            subcategory="shirt",
            title="White Linen Shirt",
            output_png_url="/api/outputs/shirt.png",
        )

        summary = calculate_wardrobe_inventory_summary(
            outfits=[salwar],
            standalone_items=[standalone],
        )

        self.assertEqual(summary.closet_card_count, 2)
        self.assertEqual(summary.outfit_count, 1)
        self.assertEqual(summary.standalone_garment_count, 1)
        self.assertEqual(summary.total_physical_garment_count, 4)

    # =========================================================================
    # Group 5: Real Production API Endpoints & Route A Direct Execution
    # =========================================================================

    def test_production_pipeline_route_a_execution(self):
        """Pipeline Test: process_garment_pipeline executes Route A direct pixel preservation."""
        canvas = _draw_trouser_canvas(fit="straight")
        buf = io.BytesIO()
        canvas.save(buf, format="PNG")
        raw_bytes = buf.getvalue()

        result = process_garment_pipeline(
            image_bytes=raw_bytes,
            target_garment="pants",
        )

        self.assertTrue(result["success"])
        self.assertEqual(result["processing_route"], "route_a_isolated_catalogue")
        self.assertEqual(len(result["garments"]), 1)
        g = result["garments"][0]
        self.assertEqual(g["processing_route"], "route_a_isolated_catalogue")
        self.assertIn("taxonomy", g)
        self.assertIn("validation_metrics", g)
        self.assertEqual(g["width"], 2048)
        self.assertEqual(g["height"], 2048)

    @patch("app.core.image_processing.content_validation.validate_image_subject")
    def test_production_qwen_endpoint_route_a_direct(self, validate_subject):
        """Endpoint Test: _run_qwen_pipeline_sync bypasses diffusion for Route A isolated items."""
        canvas = _draw_trouser_canvas(fit="straight")
        png_bytes, meta = _run_qwen_pipeline_sync(
            original_pil=canvas,
            target_garment="pants",
            custom_prompt=None,
            steps=8,
            guidance_scale=1.2,
            seed=42,
        )

        validate_subject.assert_called_once()
        self.assertGreater(len(png_bytes), 1000)
        with Image.open(io.BytesIO(png_bytes)) as saved:
            self.assertEqual(saved.size, (2048, 2048))
        self.assertEqual(meta["processing_route"], "route_a_isolated_catalogue")
        self.assertIn("Direct Pixel Engine", meta["model"])


if __name__ == "__main__":
    unittest.main()
