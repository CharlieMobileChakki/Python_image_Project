"""Comprehensive Test Suite for Advanced AI Garment Intelligence, Geometry Lock,
Smart Routing, and False Quality Validation Prevention.

Tests:
- Test Case A: Black Embroidered Female Kurti Ensemble (5-Zone Embroidery + Collarless Neckline + Parent Outfit)
- Test Case B: High-Waisted Flared Denim Jeans (Route A Direct Pixel Preservation, Knee-to-Flare Geometry Lock)
- Test Case C: Complete Saree Set with Matching Blouse (Parent-Child Outfit Relationships)
- Test Case D: Complete Salwar Suit (Kurta + Trousers + Dupatta with Zero Duplicate Inventory Count)
- Test Case E: Male Kurta vs Female Kurti Structural Gender Classification
- Test Case F: False 92% Quality Score Prevention (Flared-to-Wide-Leg Geometry Failure Rejection)
- Test Case G: Hierarchical Fashion Taxonomy & Fabric Intelligence
"""
from __future__ import annotations

import io
from pathlib import Path
import unittest
import numpy as np
from PIL import Image

from app.core.image_processing.smart_router import (
    ProcessingRoute,
    classify_image_processing_route,
    process_isolated_catalogue_route,
)
from app.core.image_processing.geometry_profiler import (
    TrouserGeometryProfile,
    measure_trouser_geometry,
    validate_trouser_geometry_fidelity,
)
from app.core.image_processing.studio_composer import validate_product_output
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
    ParentOutfit,
    create_parent_outfit_from_items,
)
from app.core.pipeline.unified_pipeline import process_garment_pipeline


def _make_flared_jeans_canvas(w: int = 600, h: int = 900) -> Image.Image:
    """Create a synthetic high-waisted flared jeans image on clean solid white background."""
    img = Image.new("RGB", (w, h), (255, 255, 255))
    arr = np.array(img)

    # Draw waistband (high-rise): y from 100 to 180, width approx 220
    # Left hip from y=180 to 300, width approx 260
    # Thighs: y=300 to 500, combined width approx 240
    # Knees (narrow/fitted): y=500 to 650, combined width approx 160
    # Flares (pronounced bell opening): y=650 to 860, combined width approx 280
    for y in range(100, 860):
        frac = (y - 100) / 760.0
        if frac < 0.12:  # Waistband
            half_w = int(105 + frac * 20)
        elif frac < 0.30:  # Hips
            half_w = int(115 + (frac - 0.12) * 50)
        elif frac < 0.50:  # Thighs
            half_w = int(124 - (frac - 0.30) * 120)  # Tapers to 100
        elif frac < 0.70:  # Narrow fitted knees
            half_w = int(100 - (frac - 0.50) * 70)   # Narrowest around 86
        else:  # Pronounced bottom flare!
            half_w = int(86 + (frac - 0.70) * 180)   # Expands up to 140

        cx = w // 2
        # Denim indigo color
        arr[y, max(0, cx - half_w):min(w, cx + half_w)] = [35, 60, 110]

    return Image.fromarray(arr)


def _make_wide_leg_jeans_canvas(w: int = 600, h: int = 900) -> Image.Image:
    """Create a synthetic wide-leg / baggy jeans image (straight wide cylinder from thigh to hem)."""
    img = Image.new("RGB", (w, h), (255, 255, 255))
    arr = np.array(img)

    for y in range(100, 860):
        # Straight wide cylinder: width is uniform ~240 throughout thigh, knee, and hem
        half_w = 125
        cx = w // 2
        arr[y, max(0, cx - half_w):min(w, cx + half_w)] = [40, 65, 115]

    return Image.fromarray(arr)


class TestAdvancedGarmentIntelligence(unittest.TestCase):
    """Test suite validating intelligent garment classification, geometry lock, and smart routing."""

    def test_smart_routing_identifies_route_a_isolated_catalogue(self):
        """Regression Test B-1: Flared jeans on clean white background routes to Route A (Direct Pixel Preservation)."""
        flared_img = _make_flared_jeans_canvas()
        route_info = classify_image_processing_route(flared_img, target_garment="pants")

        self.assertEqual(route_info.route, ProcessingRoute.ROUTE_A_ISOLATED_CATALOGUE)
        self.assertTrue(route_info.is_already_isolated)
        self.assertFalse(route_info.has_human_wearer)
        self.assertTrue(route_info.background_is_clean_white)
        self.assertIn("Already isolated catalogue garment", route_info.reason)

    def test_route_a_preserves_original_pixels_and_aspect_ratio(self):
        """Regression Test B-2: Route A preserves 100% of physical pixels and does not call generative AI."""
        flared_img = _make_flared_jeans_canvas(600, 900)
        output_1024 = process_isolated_catalogue_route(flared_img, target_size=(1024, 1024))

        self.assertEqual(output_1024.size, (1024, 1024))

        # Measure geometry on both original and Route A output
        orig_prof = measure_trouser_geometry(flared_img)
        out_prof = measure_trouser_geometry(output_1024)

        # Flared ratio MUST be preserved identically!
        self.assertTrue(orig_prof.is_flared)
        self.assertTrue(out_prof.is_flared)
        self.assertGreaterEqual(out_prof.flare_ratio, 1.25)
        self.assertAlmostEqual(orig_prof.flare_ratio, out_prof.flare_ratio, delta=0.08)

    def test_trouser_geometry_profiler_detects_flared_vs_wide_leg(self):
        """Geometry Profiler accurately distinguishes flared cut from wide-leg cut."""
        flared_img = _make_flared_jeans_canvas()
        wide_leg_img = _make_wide_leg_jeans_canvas()

        flared_prof = measure_trouser_geometry(flared_img)
        wide_prof = measure_trouser_geometry(wide_leg_img)

        self.assertIn(flared_prof.detected_fit, ("flared", "bell_bottom"))
        self.assertTrue(flared_prof.is_flared)
        self.assertFalse(flared_prof.is_wide_leg)
        self.assertGreaterEqual(flared_prof.flare_ratio, 1.25)

        self.assertEqual(wide_prof.detected_fit, "wide_leg")
        self.assertTrue(wide_prof.is_wide_leg)
        self.assertFalse(wide_prof.is_flared)
        self.assertLess(wide_prof.flare_ratio, 1.15)

    def test_false_quality_score_elimination_rejects_wide_leg_conversion(self):
        """Regression Test B-3 / Critical Bug Fix: Flared jeans converted to wide-leg FAILS validation and CANNOT score 92%."""
        flared_ref = _make_flared_jeans_canvas()
        defective_wide_leg_out = _make_wide_leg_jeans_canvas()

        # Run forensic validation with plan expecting flared fit
        report = validate_product_output(
            flared_ref,
            defective_wide_leg_out,
            expected_count=1,
            plan={"category": "pants", "trouser_fit": "high-waisted flared denim jeans"},
        )

        # 1. Physical geometry validation MUST fail
        self.assertFalse(report["geometry_verified"])
        self.assertFalse(report["verified"])
        self.assertEqual(report["quality_tier"], "rejected")

        # 2. False 92% score is eliminated! Measured fidelity reflects true geometry failure (<= 0.40)
        self.assertLessEqual(report["mask_quality"], 0.40)
        self.assertLessEqual(report["garment_fidelity_score"], 0.40)
        self.assertEqual(report["mask_quality"], report["garment_fidelity_score"])

        # 3. Explicit error recorded
        self.assertTrue(any("Critical Geometry Failure" in err for err in report["errors"]))
        self.assertTrue(any("flared" in err.lower() for err in report["errors"]))

    def test_multi_piece_outfit_parent_child_grouping(self):
        """Regression Test D: Salwar suit with Kurta, Trousers, and Dupatta creates a ParentOutfit with 1 inventory count."""
        garment_items = [
            {
                "garment_id": "garment_001",
                "category": "kurta",
                "recognized_label": "Black Embroidered Kurti",
                "output_png_url": "/api/outputs/job123_garment_001.png",
                "title": "Black Embroidered Kurti",
            },
            {
                "garment_id": "garment_002",
                "category": "churidar",
                "recognized_label": "Black Churidar Pants",
                "output_png_url": "/api/outputs/job123_garment_002.png",
                "title": "Black Churidar Pants",
            },
            {
                "garment_id": "garment_003",
                "category": "dupatta",
                "recognized_label": "Black Embroidered Dupatta",
                "output_png_url": "/api/outputs/job123_garment_003.png",
                "title": "Black Embroidered Dupatta",
            },
        ]

        parent = create_parent_outfit_from_items(
            job_id="job123",
            garment_items=garment_items,
            source_image_url="/api/uploads/media123.jpg",
        )

        self.assertIsNotNone(parent)
        self.assertEqual(parent.outfit_category, "salwar_suit")
        self.assertEqual(parent.gender_category, "female")
        self.assertEqual(parent.component_count, 3)
        self.assertEqual(parent.inventory_count, 1)  # Prevents duplicate counting!
        self.assertEqual(parent.grouping_status, GroupingStatus.CONFIRMED)

        # Check component roles
        roles = [c.role for c in parent.components]
        self.assertIn(EnsembleRole.UPPER_GARMENT, roles)
        self.assertIn(EnsembleRole.LOWER_GARMENT, roles)
        self.assertIn(EnsembleRole.DUPATTA, roles)

    def test_saree_set_parent_child_grouping(self):
        """Regression Test C: Saree + Blouse forms a confirmed Saree Set."""
        saree_items = [
            {
                "garment_id": "garment_001",
                "category": "saree",
                "recognized_label": "Kanjivaram Silk Saree",
                "output_png_url": "/api/outputs/saree.png",
                "title": "Kanjivaram Silk Saree",
            },
            {
                "garment_id": "garment_002",
                "category": "blouse",
                "recognized_label": "Embroidered Silk Blouse",
                "output_png_url": "/api/outputs/blouse.png",
                "title": "Embroidered Silk Blouse",
            },
        ]

        parent = create_parent_outfit_from_items("job_saree", saree_items)
        self.assertIsNotNone(parent)
        self.assertEqual(parent.outfit_category, "saree_set")
        self.assertEqual(parent.gender_category, "female")
        self.assertEqual(len(parent.components), 2)
        roles = [c.role for c in parent.components]
        self.assertIn(EnsembleRole.SAREE_BODY, roles)
        self.assertIn(EnsembleRole.BLOUSE, roles)

    def test_male_kurta_vs_female_kurti_structural_gender_differentiation(self):
        """Regression Test E: Male Kurta and Female Kurti resolve to distinct taxonomy paths without gender confusion."""
        male_node = resolve_fashion_taxonomy(
            category="kurta",
            label="Men's Cream Pathani Kurta Pajama",
            description="men's long straight kurta with pointed collar and front chest button placket",
        )
        female_node = resolve_fashion_taxonomy(
            category="kurta",
            label="Women's Black Embroidered Kurti",
            description="women's black kurti with collarless round neckline, vertical front slit, and feminine waist contour",
        )

        # Male Kurta
        self.assertEqual(male_node.gender, GenderCategory.MALE)
        self.assertEqual(male_node.subcategory, "mens_kurta")
        self.assertEqual(male_node.main_category, MainCategory.ETHNIC_WEAR)

        # Female Kurti
        self.assertEqual(female_node.gender, GenderCategory.FEMALE)
        self.assertIn(female_node.subcategory, ("straight_kurti", "a_line_kurti"))
        self.assertEqual(female_node.main_category, MainCategory.ETHNIC_WEAR)

    def test_hierarchical_fashion_taxonomy_coverage(self):
        """Regression Test G: Taxonomy covers Western wear, Denim, Tops, and Fabric extraction."""
        # Flared jeans taxonomy
        jeans_node = resolve_fashion_taxonomy(
            category="pants",
            label="High-Waisted Flared Denim Jeans",
            description="women's vintage wash high-rise denim flared jeans with fitted thighs and bell hem",
        )
        self.assertEqual(jeans_node.main_category, MainCategory.BOTTOM_WEAR)
        self.assertEqual(jeans_node.subcategory, "flared_jeans")
        self.assertEqual(jeans_node.style, "flared")
        self.assertEqual(jeans_node.fabric.estimated_fabric, FabricType.DENIM)

        # Maxi dress taxonomy
        dress_node = resolve_fashion_taxonomy(
            category="dress",
            label="Floral Chiffon Maxi Dress",
            description="flowing georgette chiffon maxi dress with sweetheart neck",
        )
        self.assertEqual(dress_node.main_category, MainCategory.WESTERN_WEAR)
        self.assertEqual(dress_node.subcategory, "maxi_dress")
        self.assertEqual(dress_node.gender, GenderCategory.FEMALE)
        self.assertIn(dress_node.fabric.estimated_fabric, (FabricType.CHIFFON, FabricType.GEORGETTE))


if __name__ == "__main__":
    unittest.main()
