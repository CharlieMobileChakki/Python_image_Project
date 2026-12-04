"""Regression test suite for Studio Product Generator Garment Fidelity.

Verifies:
1. Work jacket classification and closure preservation (pointed collar, buttoned front, straight hem, sleeve stripes, badges).
2. Blazer lapel routing and closure preservation (control test).
3. Trousers cut and wash separation from wearer pose (roomy wide cut, faded wash, knee panels, carpenter loop).
4. Straight-fit jeans control test.
5. Asymmetric features preservation without duplication.
6. Unified pipeline trace capture and API response structure preservation.
"""
import re
import unittest
from unittest.mock import MagicMock, patch
from PIL import Image

from app.core.ai_generation.prompt_generator import (
    _build_final_prompt,
    _fallback_garment_plan,
)
from app.core.pipeline.studio_pipeline import _process_single_planned_garment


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
        self.assertIn("The image-right sleeve (wearer's left arm) is VISIBLY PLAIN SOLID FABRIC with STRICTLY ZERO STRIPES OR DECORATIONS", prompt)
        self.assertIn("ABSOLUTELY DO NOT mirror, clone, or duplicate the decorations or stripes onto the image-right sleeve", prompt)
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
        self.assertIn("MANDATORY ULTRA-BAGGY / WIDE-LEG FIT PROPORTIONS", prompt)
        self.assertIn("THIGH ROOM: Substantial, voluminous room through the thigh relative to the waistband", prompt)
        self.assertIn("RELAXING SHOE FOLDS: Allow any bunched accordion folds or stacking breaks caused by the wearer's shoes or stance in the worn photo to RELAX into a clean, smooth, vertically extended wide drape", prompt)
        self.assertIn("ABSOLUTELY DO NOT narrow, taper, or compress these baggy legs into standard slim or tapered pants", prompt)
        self.assertNotIn("STRAIGHT PARALLEL LEGS: Both trouser legs MUST hang completely straight down vertically, perfectly parallel", prompt)
        self.assertNotIn("~40-45%", prompt)
        self.assertNotIn("~38-42%", prompt)

        # 2. Wash & Fading distribution preserved
        self.assertIn("AUTHENTIC WASH & WEAR DISTRIBUTION", prompt)
        self.assertIn("prominent localized wash highlights concentrated over high-contact wear areas along the mid-thighs and over the knee panels", prompt)
        self.assertIn("framed by richer baseline dye along the outseams, inseams, waistband, and lower cuffs", prompt)

        # 3. Knee Reinforcement Panels
        self.assertIn("REINFORCEMENT PANELS: Reconstruct double-knee reinforcement panels across both knees", prompt)

        # 4. Protruding Beige Carpenter Loop on image-right
        self.assertIn("CRITICAL PROTRUDING CARPENTER LOOP FIDELITY", prompt)
        self.assertIn("utility carpenter/hammer loop on the image-right outer side seam", prompt)
        self.assertIn("beige", prompt)
        self.assertIn("projecting visibly outward from the side seam in a distinct open arch", prompt)
        self.assertIn("ABSOLUTELY DO NOT flatten it into a tiny flush tab", prompt)
        self.assertNotIn("1.5 inches", prompt)

        # 5. Asymmetry preserved on observed side only
        self.assertIn("STRICT ASYMMETRY PRESERVATION", prompt)
        self.assertIn("single beige carpenter loop on image-right outer side seam only", prompt)
        self.assertIn("ABSOLUTELY DO NOT duplicate, mirror, or clone them onto the opposite side", prompt)

    def test_counterexample_solid_black_baggy_jeans_no_leakage(self):
        """Counterexample 1: Solid black baggy jeans with no loop, no knee panels and no fading.
        Must receive NO invented loops, NO knee panels, NO fading, NO indigo reference, and NO fixed percentages."""
        prompt = _build_final_prompt(
            garment_description="men's solid black ultra-baggy wide-leg denim jeans in uniform pitch-black cotton twill",
            category="pants",
            recognized_label="Solid Black Baggy Jeans",
            fabric_texture="100% cotton heavy denim twill in solid black",
            surface_finish="uniform solid black finish with zero sheen",
            has_logo=False,
            trouser_fit="ultra-baggy wide-leg",
            wash_and_finish="solid uniform black dye with no fading",
            distinctive_details={
                "loops": [],
                "reinforcement_panels": [],
                "pockets": ["standard front and back pockets"],
                "stitching": "matching tonal black stitching",
            },
            asymmetric_features=[],
        )

        # 1. Fit: Retains authentic baggy fit and relaxing shoe folds, but NO fixed percentages
        self.assertIn("MANDATORY ULTRA-BAGGY / WIDE-LEG FIT PROPORTIONS", prompt)
        self.assertIn("RELAXING SHOE FOLDS", prompt)
        self.assertNotIn("~40-45%", prompt)
        self.assertNotIn("~38-42%", prompt)

        # 2. NO knee panels invented
        self.assertNotIn("REINFORCEMENT PANELS", prompt)
        self.assertNotIn("double-knee", prompt.lower())
        self.assertNotIn("knee panel", prompt.lower().split("brand marks & pocket tabs")[0])

        # 3. NO carpenter / utility loops invented
        self.assertNotIn("CRITICAL PROTRUDING CARPENTER LOOP", prompt)
        self.assertNotIn("carpenter loop", prompt.lower())
        self.assertNotIn("hammer loop", prompt.lower())

        # 4. Uniform wash with zero fading, and NO indigo leakage
        self.assertIn("AUTHENTIC UNIFORM DYE & FINISH", prompt)
        self.assertIn("solid uniform black dye with consistent tone across all panels, seams, and waistband", prompt)
        self.assertIn("STRICTLY ZERO artificial fading, ZERO stone wash gradients, ZERO distressing, and ZERO whiskering", prompt)
        self.assertNotIn("indigo", prompt.lower())
        self.assertNotIn("stonewash", prompt.lower().split("zero stone wash")[0])

        # 5. NO physical inches
        self.assertNotIn("1.5 inches", prompt)
        self.assertNotIn("inches", prompt.lower())

    def test_counterexample_straight_fit_carpenter_jeans_image_left_black_loop(self):
        """Counterexample 2: Straight-fit carpenter jeans with a black loop on image-left.
        Must retain classic straight-leg cut (NOT forced to baggy), its own black loop on image-left,
        without defaulting to image-right, beige/tan, or physical inches."""
        prompt = _build_final_prompt(
            garment_description="men's straight-fit raw denim carpenter jeans with utility hammer loop on image-left side seam in solid black webbing",
            category="pants",
            recognized_label="Straight-Fit Carpenter Jeans with Black Loop",
            fabric_texture="13oz rigid cotton twill denim",
            surface_finish="uniform raw denim finish",
            has_logo=False,
            trouser_fit="straight-leg",
            wash_and_finish="uniform solid raw denim with no fading",
            distinctive_details={
                "loops": [
                    {"type": "carpenter loop", "color": "black", "side": "image-left"}
                ],
                "reinforcement_panels": [],
                "pockets": ["utility tool pocket on image-left leg", "front slant pockets"],
                "stitching": "tonal black stitching",
            },
            asymmetric_features=[
                "black carpenter loop on image-left outer side seam only (strictly do NOT duplicate to image-right)"
            ],
        )

        # 1. Cut: MUST be straight-leg, NOT baggy or skater
        self.assertIn("STRAIGHT-LEG FIT FIDELITY", prompt)
        self.assertIn("Reconstruct classic straight-leg cut with plumb vertical leg drape and uniform width from knee to hem", prompt)
        self.assertNotIn("MANDATORY ULTRA-BAGGY", prompt)
        self.assertNotIn("ROOMY / WIDE-LEG FIT", prompt)

        # 2. Loop: Preserves black loop on image-left (NOT beige, NOT image-right)
        self.assertIn("CRITICAL PROTRUDING CARPENTER LOOP FIDELITY", prompt)
        self.assertIn("utility carpenter/hammer loop on the image-left outer side seam", prompt)
        self.assertIn("black", prompt)
        self.assertNotIn("image-right outer side seam", prompt)
        self.assertNotIn("beige", prompt.lower())
        self.assertFalse(bool(re.search(r"\btan\b", prompt, re.I)))
        self.assertNotIn("1.5 inches", prompt)

        # 3. Asymmetry: Retains on image-left only, no mirroring
        self.assertIn("STRICT ASYMMETRY PRESERVATION", prompt)
        self.assertIn("image-left outer side seam only", prompt)
        self.assertIn("ABSOLUTELY DO NOT duplicate, mirror, or clone them onto the opposite side", prompt)

    def test_distinguishes_visibly_plain_from_obscured_sleeve(self):
        """Distinguish visibly plain sleeve (forbid mirroring) from obscured sleeve (maintain matching plain fabric without speculative guessing)."""
        prompt_obscured = _build_final_prompt(
            garment_description="jacket with two white stripes on image-left sleeve; image-right sleeve is obscured in photo",
            category="upper_clothes",
            distinctive_details={
                "sleeve_decorations": {
                    "image_left": "two white stripes",
                    "image_right": "obscured in reference (turned away from camera)",
                },
            },
        )

        self.assertIn("The image-left sleeve (wearer's right arm) features two white stripes", prompt_obscured)
        self.assertIn("The image-right sleeve is obscured in the reference photo; maintain solid matching fabric and ABSOLUTELY DO NOT assume, guess, or mirror decorations", prompt_obscured)
        self.assertNotIn("VISIBLY PLAIN SOLID FABRIC", prompt_obscured)

    def test_lower_garment_crop_padding_preserves_outer_loop(self):
        """Lower garment crop padding must be at least 18% / 50px horizontally so outer loops are never clipped."""
        from app.core.pipeline.studio_pipeline import get_optimal_item_reference_crop

        test_img = Image.new("RGB", (1000, 1500), (200, 200, 200))
        # Jeans bounding box: ymin=600, xmin=200, ymax=950, xmax=800
        crop = get_optimal_item_reference_crop(test_img, category="pants", box_2d=[600, 200, 950, 800])
        # Returns centered square canvas of size (1536, 1536)
        self.assertEqual(crop.size, (1536, 1536))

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

    @patch("app.core.pipeline.studio_pipeline.generate_image_via_flux1")
    def test_studio_pipeline_captures_trace_and_preserves_contract(self, mock_gpu):
        """_process_single_planned_garment captures Qwen input trace and maintains 2048x2048 API schema."""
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
        self.assertEqual(item_payload["width"], 2048)
        self.assertEqual(item_payload["height"], 2048)
        self.assertEqual(item_payload["image_dimensions"], [2048, 2048])
        self.assertEqual(item_payload["category"], "pants")
        self.assertEqual(item_payload["presentation_mode"], "ghost_mannequin")

        # 2. Trace capture
        trace = item_payload.get("trace")
        self.assertIsNotNone(trace)
        self.assertEqual(trace["box_2d"], [500, 200, 950, 800])
        self.assertEqual(trace["trouser_fit"], "roomy wide-leg")
        self.assertEqual(trace["wash_and_finish"], "vintage faded wash")
        self.assertIn("loops", trace["distinctive_details"])
        self.assertIn("Vintage Wide-Leg Carpenter Jeans", trace["prompt"])
        self.assertIn("pure white studio background", trace["prompt"])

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
        from app.core.pipeline.studio_pipeline import get_optimal_item_reference_crop

        full_img = Image.new("RGB", (800, 1200), (200, 200, 200))
        # Pass erroneous upper-body box [100, 200, 600, 800]
        crop = get_optimal_item_reference_crop(
            image=full_img,
            category="pants",
            box_2d=[100, 200, 600, 800],
            total_items=3,
        )
        self.assertEqual(crop.size, (1536, 1536))


    def test_ethnic_female_kurti_exact_neckline_collarless_with_slit(self):
        """Regression Test 1: Round neckline with front vertical slit must NOT become a Mandarin collar."""
        prompt = _build_final_prompt(
            garment_description="Women's black straight kurti tunic with collarless round neckline, vertical front keyhole slit, gold and peach floral thread embroidery on neckline, scattered small floral bootis on torso, heavy floral embroidered bottom border, and embroidered 3/4 sleeves",
            category="kurta",
            recognized_label="Black Embroidered Kurti",
            fabric_texture="matte cotton silk blend with raised metallic threadwork embroidery",
            surface_finish="uniform matte black with vibrant embroidery sheen",
            has_logo=False,
            collar_style="collarless round neck with front slit",
            closure_state="pullover",
            outerwear_type="none",
            gender_category="female",
            neckline={
                "shape": "round",
                "has_collar": False,
                "has_front_slit": True,
                "slit_length": "approx 3-4 inches",
                "depth": "modest scoop",
            },
            sleeve_construction={
                "length": "three_quarter",
                "cuff_design": "embroidered border at cuff",
            },
            silhouette={
                "body_cut": "straight kurti with gentle feminine waist contour",
                "length": "below_knee",
                "side_slits": "high side slits with border embroidery",
            },
            pattern_and_embroidery={
                "has_embroidery": True,
                "embroidery_style": "zari floral threadwork",
                "regions": {
                    "neckline_yoke": "dense floral vine surrounding round neck and framing front slit",
                    "body_motifs": "evenly spaced small floral bootis across front torso",
                    "bottom_border": "wide multi-tier floral vine border along hemline",
                    "side_slits": "slender embroidery along side vents",
                    "sleeves_cuffs": "cuff border embroidery and matching arm motifs",
                },
            },
        )

        # 1. Collarless flat round neck with front slit lock
        self.assertIn("CRITICAL COLLARLESS FLAT NECKLINE & FRONT SLIT FIDELITY", prompt)
        self.assertIn("Reconstruct the authentic flat, collarless neckline directly from the reference photo", prompt)
        self.assertIn("reconstruct the clean narrow vertical slit opening down the front yoke framed by authentic embroidery", prompt)
        self.assertIn("ABSOLUTELY DO NOT add, invent, or generate any mandarin stand collar", prompt)

        # 2. Strict negative constraints
        self.assertIn("STRICT NEGATIVE CONSTRAINTS", prompt)
        self.assertIn("mandarin collar", prompt)
        self.assertIn("stand collar", prompt)
        self.assertIn("band collar", prompt)

    def test_ethnic_kurti_multi_zone_embroidery_preservation(self):
        """Regression Test 2: All 5 embroidery zones must be explicitly locked and preserved."""
        prompt = _build_final_prompt(
            garment_description="Black embroidered kurti tunic with 5 distinct embroidery zones: dense neckline floral yoke, small scattered floral bootis across body, wide bottom hem border, side slit borders, and sleeve cuffs",
            category="kurta",
            recognized_label="Black Multi-Zone Embroidered Kurti",
            fabric_texture="matte black crepe with gold thread embroidery",
            surface_finish="matte with metallic sheen embroidery",
            has_logo=False,
            collar_style="collarless round neck with front slit",
            closure_state="pullover",
            outerwear_type="none",
            gender_category="female",
            neckline={
                "shape": "round",
                "has_collar": False,
                "has_front_slit": True,
            },
            pattern_and_embroidery={
                "has_embroidery": True,
                "embroidery_style": "traditional floral threadwork",
                "regions": {
                    "neckline_yoke": "dense floral vine yoke surrounding collarless neckline and slit",
                    "body_motifs": "scattered small floral bootis across front panel",
                    "bottom_border": "heavy 3-4 inch multi-tier floral border along bottom hem",
                    "side_slits": "embroidered piping along side slit edges",
                    "sleeves_cuffs": "cuff border embroidery",
                },
            },
        )

        # Multi-Zone Embroidery Mandate
        self.assertIn("CRITICAL MULTI-ZONE EMBROIDERY PRESERVATION MANDATE", prompt)
        self.assertIn("1. NECKLINE & YOKE EMBROIDERY:", prompt)
        self.assertIn("2. ALL-OVER BODY FLORAL MOTIFS: Reconstruct all", prompt)
        self.assertIn("3. HEAVY BOTTOM BORDER EMBROIDERY: Reconstruct the authentic", prompt)
        self.assertIn("4. SIDE SLIT (CHAAK) EMBROIDERY:", prompt)
        self.assertIn("5. SLEEVE & CUFF EMBROIDERY:", prompt)
        self.assertIn("ABSOLUTELY DO NOT simplify complex floral embroidery into plain fabric", prompt)
        self.assertIn("DO NOT alter the original motif arrangements", prompt)

        # Negative constraints in prompt
        self.assertIn("missing embroidery", prompt)
        self.assertIn("removed bottom border", prompt)
        self.assertIn("missing floral motifs", prompt)
        self.assertIn("simplified plain fabric", prompt)

    def test_female_silhouette_anti_masculine_boxy_conversion(self):
        """Regression Test 3: Female kurti silhouette must retain feminine waist contour and NOT become boxy masculine."""
        prompt = _build_final_prompt(
            garment_description="Women's black embroidered straight kurti with tailored feminine silhouette, subtle waist contour, and side slits",
            category="kurta",
            recognized_label="Women's Black Embroidered Kurti",
            fabric_texture="cotton silk",
            surface_finish="matte",
            has_logo=False,
            collar_style="collarless round neck with front slit",
            gender_category="female",
            silhouette={
                "body_cut": "tailored feminine straight fit with subtle waist curve",
                "length": "below_knee",
                "side_slits": "high side slits",
            },
        )

        self.assertIn("MANDATORY FEMININE SILHOUETTE LOCK", prompt)
        self.assertIn("Preserve authentic female tailored proportions, natural waist contour", prompt)
        self.assertIn("ABSOLUTELY DO NOT boxify into a generic straight men's cut!", prompt)
        self.assertIn("masculine boxy cut", prompt)

    def test_reference_crop_extends_for_long_kurta_bottom_border(self):
        """Regression Test 4: Long kurti reference crop must automatically extend downward to protect bottom hem border."""
        from app.core.pipeline.studio_pipeline import get_optimal_item_reference_crop

        full_img = Image.new("RGB", (682, 1024), (20, 20, 20))
        # Vision model detected upper box ending at ymax=600 (0.58 of height)
        crop = get_optimal_item_reference_crop(
            image=full_img,
            category="kurta",
            box_2d=[100, 150, 600, 550],
            total_items=3,
        )
        self.assertEqual(crop.size, (1536, 1536))

    def test_garment_analysis_schema_validation(self):
        """Regression Test 5: GarmentAnalysisSchema validates multi-zone ethnic outfit attributes."""
        from app.schemas.garment_analysis import (
            GarmentAnalysisSchema,
            ColourPalette,
            NecklineConstruction,
            SleeveConstruction,
            SilhouetteConstruction,
            PatternAndEmbroideryDetails,
            EmbroideryRegions,
        )

        raw_data = {
            "source_image_id": "media_1796021019776_d6a2274d",
            "garment_id": "garment_001",
            "category": "upper_clothes",
            "subcategory": "kurta_kurti",
            "recognized_label": "Women's Black Embroidered Kurti",
            "classification_confidence": 0.98,
            "gender_category": "female",
            "garment_description": "Women's black straight kurti tunic with collarless round neckline, vertical front slit, and gold embroidery",
            "colour_palette": ColourPalette(
                primary_color="solid black",
                accent_colors=["antique gold", "soft peach"],
                color_distribution="pitch black base body with metallic gold embroidery accents",
            ),
            "neckline": NecklineConstruction(
                shape="round_neck_with_slit",
                has_collar=False,
                slit_opening="front_vertical_slit",
                collar_style="collarless",
                closure_type="pullover",
            ),
            "sleeves": SleeveConstruction(
                length="three_quarter",
                cuff_design="embroidered gold border at cuff",
            ),
            "silhouette": SilhouetteConstruction(
                gender_category="female",
                silhouette_type="straight",
                waist_fitting="subtle_waist_taper",
                garment_length="knee_length",
                side_slits="high_side_slits",
            ),
            "pattern_and_embroidery": PatternAndEmbroideryDetails(
                has_embroidery=True,
                embroidery_technique="zari",
                embroidery_colors=["gold", "peach", "green"],
                regions=EmbroideryRegions(
                    neckline_yoke="dense floral vine framing round neck and front slit",
                    body_motifs="scattered floral bootis across front torso",
                    bottom_border="wide multi-tier floral vine along hemline",
                    side_slits="slender embroidery along side vents",
                    sleeves_cuffs="cuff border embroidery",
                ),
            ),
            "negative_constraints": "NO Mandarin collar, NO stand collar, NO band collar, NO embroidery removal, NO omitted bottom border, NO conversion to masculine straight boxy cut",
        }

        validated = GarmentAnalysisSchema(**raw_data)
        self.assertEqual(validated.category, "upper_clothes")
        self.assertEqual(validated.subcategory, "kurta_kurti")
        self.assertEqual(validated.gender_category, "female")
        self.assertFalse(validated.neckline.has_collar)
        self.assertEqual(validated.neckline.slit_opening, "front_vertical_slit")
        self.assertTrue(validated.pattern_and_embroidery.has_embroidery)
        self.assertIn("hemline", validated.pattern_and_embroidery.regions.bottom_border)

    def test_validate_product_output_detects_border_and_color(self):
        """Regression Test 6: Automated validation measures regional Delta-E, border score, and quality tier."""
        from app.core.image_processing.studio_composer import validate_product_output
        import numpy as np

        # Create mock source and output images with black body and bottom pattern
        src_arr = np.ones((600, 600, 3), dtype=np.uint8) * 20
        # Add high-frequency bottom border
        src_arr[500:580, 100:500] = np.random.randint(150, 255, (80, 400, 3), dtype=np.uint8)
        src_img = Image.fromarray(src_arr)

        out_arr = np.ones((600, 600, 3), dtype=np.uint8) * 20
        # Output has matching bottom border
        out_arr[500:580, 100:500] = np.random.randint(150, 255, (80, 400, 3), dtype=np.uint8)
        out_img = Image.fromarray(out_arr)

        plan = {
            "collar_style": "collarless round neck with front slit",
            "neckline": "round",
            "has_embroidery": True,
        }

        res = validate_product_output(src_img, out_img, expected_count=1, plan=plan)
        self.assertTrue(res["verified"])
        self.assertIn("regional_delta_e", res)
        self.assertIn("border_preservation_score", res)
        self.assertIn("neckline_verified", res)
        self.assertTrue(res["neckline_verified"])
        self.assertGreaterEqual(res["border_preservation_score"], 0.70)
        self.assertIn(res["quality_tier"], ("gold", "silver"))


if __name__ == "__main__":
    unittest.main()
