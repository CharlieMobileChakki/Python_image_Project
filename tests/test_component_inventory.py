import json
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image

from app.core.ai_generation.prompt_generator import (
    _consolidate_single_outfit_with_dupatta,
    analyze_garment_and_build_prompts,
)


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
    response.json.return_value = {"choices": [{"message": {"content": json.dumps({"garments": garments})}}]}
    with patch("app.core.ai_generation.prompt_generator.httpx.Client") as client:
        client.return_value.__enter__.return_value.post.return_value = response
        plans = analyze_garment_and_build_prompts(
            Image.new("RGB", (64, 64)), custom_prompt="Use soft catalog lighting.",
        )
    assert [plan["recognized_label"] for plan in plans] == [label for _, label in components]
    assert all(plan["has_logo"] is False for plan in plans)
    assert all(plan["box_2d"] == [100, 100, 900, 900] for plan in plans)
    assert all(plan["studio_styling"] == "Use soft catalog lighting." for plan in plans)


def test_long_tunic_is_not_assumed_to_be_one_piece_dress():
    items = [
        {"category": "upper_clothes", "recognized_label": "Long tunic",
         "silhouette": {"garment_length": "floor_length"}},
        {"category": "dupatta", "recognized_label": "Separate drape"},
    ]
    assert _consolidate_single_outfit_with_dupatta(items) == items
