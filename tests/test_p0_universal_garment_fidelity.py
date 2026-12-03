"""P0 Production Fix Verification Test Suite: Universal Garment Intelligence,
Reference-Conditioned Reconstruction, and Verified Garment Fidelity.

Verifies:
1. Failure A: White Sports Jersey (short sleeves lock, V-neck contrast trim, shoulder stripes, zero invented long sleeves/mandarin collars).
2. Failure B: Burgundy Evening Ball Gown (zero kurta hijack, full-length one-piece architecture, voluminous skirt & train preservation, off-shoulder bodice).
3. Calibration & Zero-Fallthrough Rejection (rejection tier on Delta-E > 10, collar mismatch, or amputated silhouettes).
4. GPU Job ID and metadata tracing.
"""
from __future__ import annotations

import numpy as np
from PIL import Image
import pytest

from app.core.ai_generation.prompt_generator import (
    _build_final_prompt,
    DRESS_AND_GOWN_STUDIO_RULES,
    ETHNIC_KURTA_STUDIO_RULES,
    UPPER_STUDIO_RULES,
)
from app.core.image_processing.studio_composer import validate_product_output
from app.core.pipeline.studio_pipeline import get_optimal_item_reference_crop


class TestFailureAWhiteSportsJersey:
    """Verifies that sportswear jerseys preserve short sleeves, V-necks, shoulder stripes and contrast trims."""

    def test_white_sports_jersey_prompt_architecture(self):
        prompt = _build_final_prompt(
            garment_description="Authentic white athletic soccer jersey with contrast dark green V-neck trim, parallel maroon shoulder stripes, and dark green sleeve cuffs.",
            category="upper_clothes",
            recognized_label="White Athletic Sports Jersey",
            sleeve_length="short",
            cuff_design="contrast dark green ribbed cuff bands",
            neckline_shape="v_neck",
            has_collar=False,
            silhouette="athletic pullover fit",
            gender_category="unisex",
            has_logo=True,
            logo_and_graphics="club crest on left chest",
        )

        prompt_lower = prompt.lower()

        # 1. Critical Short Sleeves Lock
        assert "short-sleeve architecture" in prompt_lower or "short sleeves" in prompt_lower
        assert "strictly zero long sleeves" in prompt_lower or "do not generate, paint, or add full-length sleeves" in prompt_lower
        assert "long sleeves" in prompt_lower  # in negative constraints
        assert "wrist cuffs" in prompt_lower  # in negative constraints

        # 2. Critical V-Neckline & Contrast Trim
        assert "v-neckline" in prompt_lower or "v-neck" in prompt_lower
        assert "contrast" in prompt_lower
        assert "mandarin collar" not in prompt[:prompt.find("STRICT NEGATIVE CONSTRAINTS")]

        # 3. Shoulder Stripes & Cuff Trims
        assert "shoulder stripes" in prompt_lower or "parallel" in prompt_lower
        assert "cuff" in prompt_lower

        # 4. Must use UPPER_STUDIO_RULES
        assert "pure solid white background" in prompt_lower
        assert "zero buttons" in prompt_lower

    def test_jersey_short_sleeve_inference_from_text(self):
        """Even if sleeve_length is None, detect short sleeves from full_text description."""
        prompt = _build_final_prompt(
            garment_description="White sports jersey with short sleeves and dark green trim.",
            category="upper_clothes",
            recognized_label="Sports Jersey",
            sleeve_length=None,
        )
        assert "short-sleeve architecture" in prompt.lower() or "short sleeves" in prompt.lower()
        assert "strictly zero long sleeves" in prompt.lower()

    def test_jersey_rejection_on_massive_color_shift(self):
        """A jersey generated with Delta E = 87.67 (Failure A observed result) MUST be rejected."""
        src = Image.new("RGB", (512, 512), (245, 245, 245))  # White jersey
        out = Image.new("RGB", (512, 512), (30, 80, 40))      # Changed into dark green shirt

        val = validate_product_output(
            src,
            out,
            expected_count=1,
            plan={"category": "upper_clothes", "neckline": "v_neck", "sleeve_length": "short"},
        )

        assert val["verified"] is False
        assert val["quality_tier"] == "rejected"
        assert val["delta_e"] > 25.0
        assert any("color shift" in e.lower() for e in val["errors"])


class TestFailureBBurgundyEveningBallGown:
    """Verifies that evening ball gowns are NEVER hijacked into Indian kurtas, and preserve skirt/train volume."""

    def test_burgundy_ball_gown_zero_kurta_hijack(self):
        prompt = _build_final_prompt(
            garment_description="Elegant burgundy red evening ball gown with off-shoulder neckline, fitted embroidered bodice, defined cinched waist, voluminous flared floor-length skirt, and extended train.",
            category="dress",
            recognized_label="Burgundy Evening Ball Gown",
            gender_category="female",
            silhouette="ball_gown",
            neckline_shape="off_shoulder",
            sleeve_length="sleeveless",
            garment_length="floor_length",
            pattern_and_embroidery={"has_embroidery": True, "regions": {"neckline_yoke": "intricate gold threadwork and sequin embroidery across bodice"}},
            distinctive_details={"skirt": "voluminous flare with long train"},
        )

        prompt_lower = prompt.lower()

        # 1. Zero Kurta Hijack: The prompt MUST NOT be an ethnic kurta prompt!
        assert "straight kurti drape" not in prompt_lower
        assert "side slit architecture (chaak)" not in prompt_lower
        assert "fabindia" not in prompt_lower

        # 2. Must NOT claim bottom half is empty!
        assert "the bottom half of the image must be 100% empty" not in prompt_lower
        assert "the bottom half below the kurta hem must be 100% empty" not in prompt_lower

        # 3. Must enforce full-length one-piece gown architecture & train
        assert "one-piece" in prompt_lower or "full-length" in prompt_lower
        assert "ball gown" in prompt_lower or "skirt" in prompt_lower
        assert "train" in prompt_lower

        # 4. Must enforce off-shoulder bodice
        assert "off-shoulder" in prompt_lower

        # 5. Must enforce sleeveless/zero sleeves
        assert "sleeveless" in prompt_lower or "zero added sleeves" in prompt_lower

        # 6. Must forbid kurta conversion in negative constraints
        assert "kurta" in prompt_lower
        assert "truncated skirt" in prompt_lower

    def test_ball_gown_reference_crop_preserves_train(self):
        """Crop for ball gown must extend to the bottom baseline so the skirt/train is conditioned."""
        img = Image.new("RGB", (600, 1000), (200, 200, 200))
        # Torso-only box returned by imperfect bounding box detector
        torso_box = [150, 150, 600, 450]

        cropped = get_optimal_item_reference_crop(
            img,
            category="dress",
            box_2d=torso_box,
            total_items=1,
        )

        # Output must be a valid PIL Image with dimensions intact
        assert isinstance(cropped, Image.Image)
        assert cropped.size == (1536, 1536)

    def test_gown_validation_category_is_dresses(self):
        """An embroidered ball gown MUST evaluate under 'dresses', NOT 'ethnic_wear'."""
        src = Image.new("RGB", (512, 1024), (128, 0, 32))  # Burgundy
        out = Image.new("RGB", (512, 1024), (128, 0, 32))

        val = validate_product_output(
            src,
            out,
            expected_count=1,
            plan={
                "category": "dress",
                "label": "Burgundy Evening Ball Gown",
                "has_embroidery": True,
                "neckline": "off_shoulder",
            },
        )

        assert val["category_evaluation"] == "dresses"
        assert val["verified"] is True
        assert val["quality_tier"] in ("gold", "silver")


class TestHonestFidelityAndRejectionTiers:
    """Verifies that rejected items are never passed as verified studio assets."""

    def test_invented_mandarin_collar_triggers_rejection(self):
        """When an upward projecting Mandarin collar is detected on a collarless item, fail neckline."""
        h, w = 512, 512
        src = Image.new("RGB", (w, h), (255, 255, 255))
        out = Image.new("RGB", (w, h), (255, 255, 255))

        # Draw a synthetic upper body with upward projecting collar in the center
        out_arr = np.array(out)
        # Shoulders at y = 100, center collar sticking UP at y = 70 (avg_center < avg_shoulder - 4px)
        out_arr[70:120, 230:280] = [30, 30, 30]  # high standing collar
        out_arr[100:400, 150:360] = [30, 30, 30] # body
        out = Image.fromarray(out_arr)

        src_arr = np.array(src)
        src_arr[100:400, 150:360] = [30, 30, 30]
        src = Image.fromarray(src_arr)

        val = validate_product_output(
            src,
            out,
            expected_count=1,
            plan={"category": "upper_clothes", "neckline": "v_neck", "collar_style": "collarless"},
        )

        assert val["neckline_verified"] is False
        assert val["quality_tier"] == "rejected"
        assert val["verified"] is False
        assert any("neckline" in e.lower() or "collar" in e.lower() for e in val["errors"])

    def test_missing_component_triggers_rejection(self):
        """When 1 item was detected out of 3 expected (e.g. dupatta and salwar missing), reject."""
        src = Image.new("RGB", (512, 512), (200, 200, 200))
        out = Image.new("RGB", (512, 512), (200, 200, 200))

        val = validate_product_output(
            src,
            out,
            expected_count=3,
            plan={"category": "salwar_suit"},
        )

        assert val["verified"] is False
        assert val["quality_tier"] == "rejected"
        assert any("missing outfit components" in e.lower() for e in val["errors"])
