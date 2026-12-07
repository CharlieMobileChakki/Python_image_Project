import json
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image

from app.core.ai_generation.prompt_generator import (
    _consolidate_single_outfit_with_dupatta,
    analyze_garment_and_build_prompts,
)
from app.core.pipeline import studio_pipeline


@pytest.mark.parametrize("components", [
    [("dress", "Connected jumpsuit")],
    [("upper_clothes", "Cotton shirt"), ("pants", "Straight denim jeans")],
    [("upper_clothes", "Suit jacket"), ("upper_clothes", "Waistcoat"),
     ("upper_clothes", "Dress shirt"), ("tie", "Silk necktie"), ("pants", "Suit trousers")],
])
def test_vision_inventory_preserves_all_independent_components(monkeypatch, components):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    garments = [
        {"category": category, "recognized_label": label, "garment_description": label,
         "box_2d": [100, 100, 900, 900], "has_logo": False}
        for category, label in components
    ]
    response = MagicMock()
    inventory = {"garments": garments, "tie_visible": any(category == "tie" for category, _ in components)}
    response.json.return_value = {"choices": [{"message": {"content": json.dumps(inventory)}}]}
    with patch("app.core.ai_generation.prompt_generator.httpx.Client") as client:
        client.return_value.__enter__.return_value.post.return_value = response
        plans = analyze_garment_and_build_prompts(
            Image.new("RGB", (64, 64)), custom_prompt="Use soft catalog lighting.",
        )
    assert [plan["recognized_label"] for plan in plans] == [label for _, label in components]
    assert all(plan["has_logo"] is False for plan in plans)
    assert all(plan["box_2d"] == [100, 100, 900, 900] for plan in plans)
    assert all(plan["studio_styling"] == "Use soft catalog lighting." for plan in plans)


@pytest.mark.parametrize(("tie_visible", "tie_box", "expected_count"), [
    (False, [190, 460, 500, 540], 3),
    (True, None, 3),
    (True, [190, 460, 500, 540], 4),
])
def test_cloth_generates_one_image_for_each_confirmed_formal_piece(
    monkeypatch, tmp_path, tie_visible, tie_box, expected_count,
):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(studio_pipeline, "OUTPUT_DIR", tmp_path)
    source = Image.new("RGB", (500, 600), "grey")
    garments = [
        ("upper_clothes", "Navy suit jacket", [130, 200, 590, 800]),
        ("upper_clothes", "White dress shirt", [140, 350, 600, 650]),
        ("pants", "Dark trousers", [585, 320, 975, 700]),
        ("tie", "Silk necktie", tie_box),
    ]
    inventory = {
        "tie_visible": tie_visible,
        "garments": [
            {"category": category, "recognized_label": label, "garment_description": label,
             "box_2d": box, "is_part_of_ensemble": True}
            for category, label, box in garments
        ],
    }
    response = MagicMock()
    response.json.return_value = {"choices": [{"message": {"content": json.dumps(inventory)}}]}
    rendered = Image.new("RGB", (2048, 2048), "white")
    with (
        patch("app.core.ai_generation.prompt_generator.httpx.Client") as client,
        patch.object(studio_pipeline, "generate_image_via_flux1", return_value=(rendered, {})) as generate,
        patch.object(studio_pipeline, "validate_product_output", return_value={"verified": True}),
    ):
        client.return_value.__enter__.return_value.post.return_value = response
        result = studio_pipeline.execute_studio_generation(source, "formalwear")
        if expected_count == 3:
            with pytest.raises(ValueError, match="visible standalone necktie"):
                studio_pipeline.execute_studio_generation(source, "tie-only", target_garment="tie")

    assert result["outfit_group"] is None
    assert result["total_garments"] == generate.call_count == expected_count
    assert [item["recognized_label"] for item in result["garments"]] == [label for _, label, _ in garments[:expected_count]]
    assert len(list(tmp_path.glob("*.png"))) == expected_count
    tie_requests = [
        call.kwargs for call in generate.call_args_list
        if "Isolate exactly one standalone necktie or bow tie" in call.kwargs["prompt"]
    ]
    assert len(tie_requests) == expected_count - 3


def test_long_tunic_is_not_assumed_to_be_one_piece_dress():
    items = [
        {"category": "upper_clothes", "recognized_label": "Long tunic",
         "silhouette": {"garment_length": "floor_length"}},
        {"category": "dupatta", "recognized_label": "Separate drape"},
    ]
    assert _consolidate_single_outfit_with_dupatta(items) == items
