import pytest
from PIL import Image

from app.core.studio.pipeline import JewelryCutoutError, _reject_jewelry_wearer
from app.core.studio.prompts.cloth_generation import build_seedream_cloth_prompt
from app.core.tryon.prompts.verification import face_review_prompt


def test_wrapped_textile_is_not_forced_into_trousers():
    prompt = build_seedream_cloth_prompt(
        {"category": "pants", "recognized_label": "Wrapped lower cloth"}
    )
    assert "one continuous cloth" in prompt
    assert "Never invent trouser legs" in prompt
    assert "For stitched trousers" in prompt


def test_isolated_wrap_excludes_blouse_but_set_keeps_it():
    plan = {"category": "saree"}
    assert "Exclude separate blouses" in build_seedream_cloth_prompt(plan)
    plan["outfit_component_count"] = 2
    assert "Exclude separate blouses" not in build_seedream_cloth_prompt(plan)


@pytest.mark.parametrize("face", [True, False])
def test_jewelry_face_gate(monkeypatch, face):
    monkeypatch.setattr(
        "app.core.image_processing.smart_router.detect_human_presence_detailed",
        lambda image: (True, 0.95, {"face_detected": face}),
    )
    image = Image.new("RGB", (100, 100))
    if face:
        with pytest.raises(JewelryCutoutError, match="visible face"):
            _reject_jewelry_wearer(image)
    else:
        _reject_jewelry_wearer(image)


def test_identity_review_keeps_glasses_and_facial_hair():
    prompt = face_review_prompt(["accepted", "face_changed", "uncertain"])
    assert "Preserve original glasses" in prompt
    assert "beard and moustache" in prompt
    assert "Reject beautification" in prompt


@pytest.mark.parametrize(
    "hint,expected", [("auto", "bottom"), ("bottom", "bottom"), ("drape", "drape")]
)
def test_draped_skirt_is_not_a_second_shoulder_wrap(monkeypatch, hint, expected):
    from app.core.tryon import stylist

    monkeypatch.setattr(
        stylist,
        "_call_openai_json",
        lambda *a, **kw: {
            "title": "White Draped Skirt with Gold Trim",
            "role": "drape",
            "included_components": [],
        },
    )
    item = stylist._analyze_garment_single(
        {"index": 0, "image": Image.new("RGB", (100, 100)), "role_hint": hint},
        3,
        "test",
        "test",
        "test",
    )
    assert item["role"] == expected
