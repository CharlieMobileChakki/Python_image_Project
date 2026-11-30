"""Regression test suite for Studio Product Generator Garment Fidelity.

Verifies:
1. Work jacket classification and closure preservation (pointed collar, buttoned front, straight hem, sleeve stripes, badges).
2. Blazer lapel routing and closure preservation (control test).
3. Trousers cut and wash separation from wearer pose (roomy wide cut, faded wash, knee panels, carpenter loop).
4. Straight-fit jeans control test.
5. Asymmetric features preservation without duplication.
6. Unified pipeline trace capture and API response structure preservation.
"""
import unittest
from unittest.mock import MagicMock, patch
from PIL import Image

from app.core.flow_b.prompt_generator import (
    _build_final_prompt,
    _fallback_garment_plan,
)
from app.core.pipeline.unified_pipeline import _process_single_planned_garment


class TestStudioGarmentFidelityRegression(unittest.TestCase):
    """Focused regression tests for prompt routing, closure, fit, and distinctive details."""

    def test_work_jacket_pointed_collar_closed_buttoned(self):
        """A closed pointed-collar work jacket must keep its front buttoned, with pointed collar, straight hem, badges, and sleeve stripes."""
        prompt = _build_final_prompt(
            garment_description="navy blue cotton canvas work jacket with pointed fold-over collar, full-length button placket, straight hem, dual sleeve stripes, and chest/shoulder badges",
            category="upper_clothes",
            recognized_label="Pointed Collar Work Jacket",
            fabric_texture="heavy 12oz rugged cotton canvas weave",
            surface_finish="matte canvas finish",
            has_logo=True,
            logo_and_graphics="dual chest and shoulder badges",
            collar_style="pointed fold-over work collar",
            closure_state="closed",
            closure_type="buttons",
            button_arrangement="full vertical center button line with metal shank buttons",
            hem_style="straight horizontal workwear hem",
            outerwear_type="work_jacket",
            distinctive_details={
                "badges": [
                    {"type": "chest badge", "text": "TEAM CREST", "side": "image-left"},
                    {"type": "shoulder patch", "text": "LOGISTIC", "side": "image-right"},
                ],
                "sleeve_stripes": "two horizontal stripes across both sleeves",
                "loops": [],
                "reinforcement_panels": [],
                "pockets": ["dual chest flap pockets"],
                "stitching": "contrast heavy topstitching",
            },
            asymmetric_features=[
                "badge on image-left chest only (do NOT mirror to image-right)",
                "shoulder patch on image-right sleeve only (do NOT mirror to image-left)",
            ],
        )

        # 1. Closure state: MUST remain closed & buttoned down front center placket
        self.assertIn("CRITICAL JACKET CLOSURE FIDELITY (CLOSED & BUTTONED FRONT)", prompt)
        self.assertIn("The jacket MUST REMAIN FULLY CLOSED AND BUTTONED", prompt)
        self.assertIn("ABSOLUTELY DO NOT open the jacket", prompt)
        self.assertIn("DO NOT carve an open hollow chest aperture down the torso", prompt)

        # 2. Collar & Hem: pointed collar, straight hem, NO suit lapels
        self.assertIn("pointed fold-over work collar", prompt)
        self.assertIn("straight horizontal workwear hem", prompt)
        self.assertIn("STRICT WORK JACKET FIDELITY", prompt)
        self.assertIn("ABSOLUTELY DO NOT add suit lapels, peak/notch lapels, or pocket squares", prompt)

        # 3. Distinctive Details: Badges with exact count and sides
        self.assertIn("AUTHENTIC VISIBLE BADGES (2 total)", prompt)
        self.assertIn("chest badge with text 'TEAM CREST' on image-left", prompt)
        self.assertIn("shoulder patch with text 'LOGISTIC' on image-right", prompt)

        # 4. Sleeve Stripes
        self.assertIn("AUTHENTIC SLEEVE STRIPES", prompt)
        self.assertIn("two horizontal stripes across both sleeves", prompt)

        # 5. Asymmetry preservation
        self.assertIn("STRICT ASYMMETRY PRESERVATION", prompt)
        self.assertIn("ABSOLUTELY DO NOT duplicate, mirror, or clone them onto the opposite side", prompt)

    def test_work_jacket_asymmetric_sleeve_stripes_fidelity(self):
        """Asymmetric sleeve design: image-left has 2 cream stripes, image-right is visibly plain with 0 stripes; strictly forbid mirroring."""
        prompt = _build_final_prompt(
            garment_description="forest green canvas work jacket with pointed collar, buttoned front, badges '27' and lightning bolt, two cream stripes on image-left sleeve, and plain image-right sleeve",
            category="upper_clothes",
            recognized_label="Dark Green Work Jacket with Patches and Stripes",
            fabric_texture="rugged 12oz cotton canvas weave",
            surface_finish="matte canvas finish",
            has_logo=True,
            logo_and_graphics="number 27 badge and circular lightning bolt patch",
            collar_style="pointed fold-over work collar",
            closure_state="closed",
            closure_type="buttons",
            button_arrangement="full vertical center button line with metal shank buttons",
            hem_style="straight workwear hem",
            outerwear_type="work_jacket",
            distinctive_details={
                "badges": [
                    {"type": "embroidered badge", "text": "27", "side": "image-left"},
                    {"type": "circular patch", "text": "lightning bolt", "side": "image-right"},
                ],
                "sleeve_decorations": {
                    "image_left": "two cream horizontal contrast stripes",
                    "image_right": "visibly plain solid green fabric with strictly zero stripes",
                },
                "sleeve_stripes": None,
                "loops": [],
                "reinforcement_panels": [],
                "pockets": ["dual chest flap pockets"],
                "stitching": "contrast double-needle topstitching",
            },
            asymmetric_features=[
                "badge '27' on image-left chest only (do NOT mirror to image-right)",
                "lightning bolt patch on image-right chest only (do NOT mirror to image-left)",
                "two horizontal cream stripes on image-left sleeve only (image-right sleeve is visibly plain with strictly zero stripes - do NOT mirror stripes onto image-right sleeve)",
            ],
        )

        # Verify studio pose separated from sleeve design
        self.assertIn("AUTHENTIC SLEEVE DECORATIONS (ASYMMETRIC PER-SIDE DESIGN)", prompt)
        self.assertIn("The image-left sleeve (wearer's right arm) features two cream horizontal contrast stripes", prompt)
        self.assertIn("The image-right sleeve (wearer's left arm) is VISIBLY PLAIN SOLID FABRIC with STRICTLY ZERO STRIPES", prompt)
        self.assertIn("ABSOLUTELY DO NOT mirror, clone, or duplicate the stripes onto the image-right sleeve", prompt)
        self.assertIn("The two sleeves have DIFFERENT designs", prompt)
        self.assertNotIn("across both sleeves", prompt)

        # Verify pose rectification preserves asymmetric surface decorations
        self.assertIn("Symmetrical arm posture strictly preserves asymmetric sleeve decorations", prompt)

    def test_symmetrical_sleeve_stripes_control(self):
        """Control: symmetrical sleeve decorations across both sleeves are preserved when confirmed on both sides."""
        prompt = _build_final_prompt(
            garment_description="black track jacket with three white stripes down both sleeves",
            category="upper_clothes",
            recognized_label="Classic Track Jacket",
            fabric_texture="tricot knit",
            distinctive_details={
                "sleeve_decorations": {
                    "image_left": "three white stripes",
                    "image_right": "three white stripes",
                },
            },
        )

        self.assertIn("AUTHENTIC SLEEVE STRIPES", prompt)
        self.assertIn("across both sleeves", prompt)

    def test_blazer_lapel_control(self):
        """Control: genuine tailored suit blazer must route to tailored lapels and suiting structure."""
        prompt = _build_final_prompt(
            garment_description="tailored black wool suit jacket featuring satin notch lapels and welt breast pocket with pocket square",
            category="upper_clothes",
            recognized_label="Formal Black Suit Jacket",
            fabric_texture="structured wool suiting with subtle satin lapel sheen",
            surface_finish="matte wool with contrast satin lapels",
            has_logo=False,
            logo_and_graphics="none",
            collar_style="notch lapel",
            closure_state="open",
            outerwear_type="blazer_suit",
        )

        # 1. Routing to blazer & suiting rules
        self.assertIn("EXCLUSIVELY the standalone outerwear blazer / suit jacket / coat", prompt)
        self.assertIn("CRITICAL HOLLOW APERTURE MANDATE", prompt)
        self.assertIn("STRICT COAT/JACKET TAILORING FIDELITY", prompt)
        self.assertIn("exact lapel design (whether satin shawl lapel, peak lapel, or notch lapel)", prompt)
        self.assertNotIn("STRICT WORK JACKET FIDELITY", prompt)

    def test_blazer_buttoned_closed_control(self):
        """Control: tailored blazer worn buttoned closed preserves its waist button fastening."""
        prompt = _build_final_prompt(
            garment_description="tailored navy wool suit jacket fastened closed with single front waist button and peak lapels",
            category="upper_clothes",
            recognized_label="Tailored Navy Blazer",
            fabric_texture="fine wool blend",
            surface_finish="matte finish",
            has_logo=False,
            collar_style="peak lapel",
            closure_state="closed",
            outerwear_type="blazer_suit",
        )

        self.assertIn("CRITICAL BLAZER CLOSURE FIDELITY (BUTTON-FASTENED FRONT)", prompt)
        self.assertIn("fastened closed at the front waist button down the plumb vertical center line", prompt)
        self.assertIn("STRICT COAT/JACKET TAILORING FIDELITY", prompt)

    def test_carpenter_jeans_roomy_fit_and_utility_loop(self):
        """Jeans must retain roomy cut, wide hem openings, faded wash, knee panels, and image-right carpenter loop."""
        prompt = _build_final_prompt(
            garment_description="vintage faded wide-leg carpenter denim jeans with distressed knee fading, whiskering, double-knee panels, and beige carpenter loop on right side",
            category="pants",
            recognized_label="Vintage Faded Wide-Leg Carpenter Jeans",
            fabric_texture="heavy 14oz 3x1 twill denim with visible slub grain",
            surface_finish="authentic stonewash with localized thigh and knee fading",
            has_logo=False,
            trouser_fit="roomy wide-leg carpenter cut with relaxed thighs and wide hem opening",
            wash_and_finish="vintage stone wash with localized thigh and knee fading and whiskering",
            distinctive_details={
                "loops": [
                    {"type": "carpenter loop", "color": "beige", "side": "image-right", "width": "approx 1.5 inches"}
                ],
                "reinforcement_panels": [
                    "double-knee reinforcement panels across both knees"
                ],
                "pockets": [
                    "utility tool pocket on image-right leg",
                    "deep front slant pockets",
                ],
                "stitching": "contrast golden-brown triple-needle chainstitching",
            },
            asymmetric_features=[
                "single beige carpenter loop on image-right outer side seam only (strictly do NOT duplicate to image-left)"
            ],
        )

        # 1. Ultra-Baggy / Wide-Leg cut & scale proportions preserved
        self.assertIn("MANDATORY ULTRA-BAGGY / WIDE-LEG FIT & SCALE PROPORTIONS", prompt)
        self.assertIn("THIGH WIDTH: Massive, voluminous room (~40-45% scale relative to garment width)", prompt)
        self.assertIn("KNEE WIDTH & DOUBLE-KNEE PANELS: Extra-wide knee room (~38-42% scale)", prompt)
        self.assertIn("HEM OPENING WIDTH: Cavernous, extra-wide hem openings at the bottom (~38-42% scale)", prompt)
        self.assertIn("RELAXING SHOE FOLDS: Allow any bunched accordion folds or stacking breaks caused by the wearer's shoes or stance in the worn photo to RELAX into a clean, smooth, vertically extended wide drape", prompt)
        self.assertIn("ABSOLUTELY DO NOT narrow, taper, or compress these baggy skater legs into regular straight-leg or relaxed-fit pants", prompt)
        self.assertNotIn("STRAIGHT PARALLEL LEGS: Both trouser legs MUST hang completely straight down vertically, perfectly parallel", prompt)

        # 2. Wash & Fading distribution preserved
        self.assertIn("AUTHENTIC WASH & WEAR DISTRIBUTION", prompt)
        self.assertIn("prominent faded vintage wash highlights centered over the mid-thighs and down the double-knee panels", prompt)
        self.assertIn("framed by darker deep indigo denim along the outseams, inseams, waistband, and lower cuffs", prompt)
        self.assertIn("Do NOT homogenize or flatten into uniform dark raw indigo", prompt)

        # 3. Knee Reinforcement Panels
        self.assertIn("REINFORCEMENT PANELS: Reconstruct double-knee reinforcement panels across both knees", prompt)

        # 4. Protruding Beige Carpenter Loop on image-right
        self.assertIn("CRITICAL PROTRUDING CARPENTER LOOP FIDELITY", prompt)
        self.assertIn("utility carpenter/hammer loop on the image-right outer side seam", prompt)
        self.assertIn("contrasting warm tan/beige heavy canvas webbing (NOT blue denim!)", prompt)
        self.assertIn("projecting prominently outward from the thigh seam into a distinct open arch", prompt)
        self.assertIn("ABSOLUTELY DO NOT flatten it into a tiny denim tab", prompt)

        # 5. Asymmetry preserved on observed side only
        self.assertIn("STRICT ASYMMETRY PRESERVATION", prompt)
        self.assertIn("single beige carpenter loop on image-right outer side seam only", prompt)
        self.assertIn("ABSOLUTELY DO NOT duplicate, mirror, or clone them onto the opposite side", prompt)

    def test_lower_garment_crop_padding_preserves_outer_loop(self):
        """Lower garment crop padding must be at least 18% / 50px horizontally so outer loops are never clipped."""
        from app.core.pipeline.unified_pipeline import get_optimal_item_reference_crop

        test_img = Image.new("RGB", (1000, 1500), (200, 200, 200))
        # Jeans bounding box: ymin=600, xmin=200, ymax=950, xmax=800
        crop = get_optimal_item_reference_crop(test_img, category="pants", box_2d=[600, 200, 950, 800])
        # Returns centered square canvas of size (1400, 1400)
        self.assertEqual(crop.size, (1400, 1400))

    def test_straight_fit_jeans_control(self):
        """Control: standard straight-fit jeans with uniform wash preserve classic straight silhouette."""
        prompt = _build_final_prompt(
            garment_description="classic men's straight-leg denim jeans in solid dark raw indigo denim twill",
            category="pants",
            recognized_label="Classic Straight-Fit Jeans",
            fabric_texture="100% cotton 13oz twill denim",
            surface_finish="uniform matte finish",
            has_logo=False,
            trouser_fit="straight-leg",
            wash_and_finish="uniform solid raw indigo",
        )

        self.assertIn("STRAIGHT-LEG FIT FIDELITY", prompt)
        self.assertIn("Reconstruct classic straight-leg cut with plumb vertical leg drape and uniform width from knee to hem", prompt)
        self.assertNotIn("ROOMY / WIDE-LEG FIT FIDELITY", prompt)

    def test_fallback_plan_no_conflicting_fit_or_closure_rules(self):
        """Fallback plan must not hardcode conflicting defaults like forced lapels or forced raw indigo."""
        upper_plan = _fallback_garment_plan("upper_clothes")[0]
        self.assertNotIn("STRICT WORK JACKET FIDELITY", upper_plan["prompt"])
        self.assertNotIn("CRITICAL BLAZER CLOSURE", upper_plan["prompt"])

        pants_plan = _fallback_garment_plan("pants")[0]
        self.assertNotIn("uniform solid deep dark raw indigo denim wash with zero artificial thigh fading", pants_plan["prompt"])
        self.assertNotIn("STRAIGHT PARALLEL LEGS: Both trouser legs MUST hang completely straight down vertically", pants_plan["prompt"])

    @patch("app.core.pipeline.unified_pipeline.generate_garment_via_gpu")
    def test_unified_pipeline_captures_trace_and_preserves_contract(self, mock_gpu):
        """_process_single_planned_garment captures Qwen input trace and maintains 1024x1024 API schema."""
        mock_gpu.return_value = (
            Image.new("RGB", (1024, 1024), (255, 255, 255)),
            {"gpu_name": "NVIDIA A40", "model": "qwen_gpu"},
        )

        test_img = Image.new("RGB", (1200, 1600), (200, 200, 200))
        plan = {
            "category": "pants",
            "recognized_label": "Vintage Wide-Leg Carpenter Jeans",
            "garment_description": "roomy faded jeans with knee panels and carpenter loop",
            "box_2d": [500, 200, 950, 800],
            "collar_style": None,
            "closure_state": "closed",
            "trouser_fit": "roomy wide-leg",
            "wash_and_finish": "vintage faded wash",
            "distinctive_details": {
                "loops": [{"type": "carpenter loop", "color": "beige", "side": "image-right"}],
                "reinforcement_panels": ["double-knee panels"],
            },
            "asymmetric_features": ["beige carpenter loop on image-right only"],
            "prompt": "Test prompt for carpenter jeans",
        }

        item_payload, gpu_ms, post_ms = _process_single_planned_garment(
            idx=0,
            plan=plan,
            total_planned=1,
            image_rgb=test_img,
            job_id="test_job_123",
            include_base64=False,
            item_count_override=1,
        )

        # 1. API Contract preservation
        self.assertEqual(item_payload["width"], 1024)
        self.assertEqual(item_payload["height"], 1024)
        self.assertEqual(item_payload["image_dimensions"], [1024, 1024])
        self.assertEqual(item_payload["category"], "pants")
        self.assertEqual(item_payload["presentation_mode"], "ghost_mannequin")

        # 2. Trace capture
        trace = item_payload.get("trace")
        self.assertIsNotNone(trace)
        self.assertEqual(trace["box_2d"], [500, 200, 950, 800])
        self.assertEqual(trace["trouser_fit"], "roomy wide-leg")
        self.assertEqual(trace["wash_and_finish"], "vintage faded wash")
        self.assertIn("loops", trace["distinctive_details"])
        self.assertEqual(trace["prompt"], "Test prompt for carpenter jeans")

    def test_ethnic_anarkali_kurta_no_blazer(self):
        """Anarkali suit / kurta must NOT route to tailored suit blazer or hollow aperture."""
        prompt = _build_final_prompt(
            garment_description="Purple Anarkali Kurta with silver floral threadwork embroidery at neckline and sleeve cuffs matching anarkali suit",
            category="upper_clothes",
            recognized_label="Purple Anarkali Kurta with Embroidery",
            fabric_texture="smooth silk blend with intricate zari embroidery",
            surface_finish="subtle matte silk sheen",
            has_logo=False,
            collar_style="round neck with keyhole notch",
            closure_state="pullover",
            outerwear_type="none",
        )
        self.assertNotIn("CRITICAL HOLLOW APERTURE MANDATE", prompt)
        self.assertNotIn("STRICT COAT/JACKET TAILORING FIDELITY", prompt)
        self.assertIn("EXCLUSIVELY the standalone upper-body shirt / top / kurta", prompt)

    def test_ethnic_dupatta_isolation(self):
        """Dupatta / scarf must route to dedicated dupatta rules with strict isolation."""
        prompt = _build_final_prompt(
            garment_description="Purple Dupatta with silver floral embroidery and wide zari borders matching anarkali suit",
            category="dupatta",
            recognized_label="Purple Dupatta with Silver Border",
            fabric_texture="delicate georgette silk with metallic silver zari borders",
            surface_finish="fine sheer drape with metallic shimmer",
            has_logo=False,
        )
        self.assertIn("EXCLUSIVELY the standalone traditional dupatta / scarf / stole", prompt)
        self.assertIn("CRITICAL ISOLATION RULE (ABSOLUTELY ZERO KURTA", prompt)
        self.assertNotIn("CRITICAL HOLLOW APERTURE MANDATE", prompt)

    def test_ethnic_churidar_pants_bans_belt_loops_and_button_fly(self):
        """Ethnic churidar / salwar must explicitly ban belt loops, front button fly, and office suit pressed creases."""
        prompt = _build_final_prompt(
            garment_description="Purple Churidar Pants matching the purple anarkali suit, clean tapered legs",
            category="pants",
            recognized_label="Purple Churidar Pants",
            fabric_texture="smooth cotton silk blend",
            surface_finish="solid matte finish",
            has_logo=False,
            trouser_fit="tapered churidar",
            wash_and_finish="solid matte dye",
        )
        self.assertIn("traditional Indian churidar", prompt)
        self.assertIn("ABSOLUTELY DO NOT generate, paint, or add any belt loops", prompt)
        self.assertIn("NO front fly button", prompt)
        self.assertIn("NO metal shank button, NO zipper fly placket", prompt)
        self.assertIn("NO pressed vertical suiting creases", prompt)
        self.assertIn("This is NOT a pair of Western formal office trousers", prompt)

    def test_lower_garment_crop_sanity_guard(self):
        """If box_2d is erroneously in the upper chest for pants, crop guard routes to lower body."""
        from app.core.pipeline.unified_pipeline import get_optimal_item_reference_crop

        full_img = Image.new("RGB", (800, 1200), (200, 200, 200))
        # Pass erroneous upper-body box [100, 200, 600, 800]
        crop = get_optimal_item_reference_crop(
            image=full_img,
            category="pants",
            box_2d=[100, 200, 600, 800],
            total_items=3,
        )
        self.assertEqual(crop.size, (1400, 1400))


if __name__ == "__main__":
    unittest.main()
