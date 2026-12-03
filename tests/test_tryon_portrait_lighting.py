import pytest

from app.core.ai_generation.tryon_stylist import build_qwen_tryon_prompt


@pytest.mark.parametrize("gender,expected", [("female", True), ("male", False), ("unknown", False)])
def test_natural_glow_is_scoped_and_preserves_identity(gender, expected):
    garment = {"title": "Dress", "role": "full_outfit", "colors": "peach",
               "patterns_and_design": "embroidered skirt"}
    prompt, _ = build_qwen_tryon_prompt("Original person", [garment], [], avatar_gender=gender)
    assert ("NATURAL PORTRAIT GLOW" in prompt) == expected
    if expected:
        assert "lighting only" in prompt
        assert "without whitening" in prompt
        assert "Keep pores, fine lines, freckles, moles" in prompt
        assert "Do not reshape eyes, nose, lips, cheeks or jaw" in prompt
