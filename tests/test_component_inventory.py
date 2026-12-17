import json
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image

from app.core.studio.prompts import (
    _consolidate_single_outfit_with_dupatta,
    analyze_garment_and_build_prompts,
    review_cloth_fidelity,
)
from app.core.studio import pipeline as studio_pipeline


@pytest.mark.parametrize("components", [
    [("dress", "Connected jumpsuit")],
    [("upper_clothes", "Cotton shirt"), ("pants", "Straight denim jeans")],
    [("upper_clothes", "Suit jacket"), ("upper_clothes", "Waistcoat"),
     ("upper_clothes", "Dress shirt"), ("tie", "Silk necktie"), ("pants", "Suit trousers")],
    [("upper_clothes", "Overcoat"), ("upper_clothes", "Field jacket"),
     ("upper_clothes", "Quilted vest"), ("upper_clothes", "Plaid shirt"),
     ("upper_clothes", "Knit turtleneck"), ("scarf", "Patterned scarf"), ("pants", "Cargo jeans")],
])
def test_vision_inventory_preserves_all_independent_components(monkeypatch, components):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    garments = [
        {"category": category, "recognized_label": label, "garment_description": label,
         "box_2d": [100, 100, 900, 900], "has_logo": False}
        for category, label in components
    ]
    response = MagicMock()
    inventory = {"garments": [*garments, garments[0]], "tie_visible": any(category == "tie" for category, _ in components)}
    response.json.return_value = {"choices": [{"message": {"content": json.dumps(inventory)}}]}
    with patch("app.core.studio.prompts.httpx.Client") as client:
        client.return_value.__enter__.return_value.post.return_value = response
        plans = analyze_garment_and_build_prompts(
            Image.new("RGB", (64, 64)), custom_prompt="Use soft catalog lighting.",
        )
    assert [plan["recognized_label"] for plan in plans] == [label for _, label in components]
    assert all(plan["has_logo"] is False for plan in plans)
    assert all(plan["box_2d"] == [100, 100, 900, 900] for plan in plans)
    assert all(plan["studio_styling"] == "Use soft catalog lighting." for plan in plans)


def test_pagdi_kurta_waistcoat_pajama_remain_four_standalone_outputs(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(studio_pipeline, "OUTPUT_DIR", tmp_path)
    source = Image.new("RGB", (512, 768), "white")
    garments = [
        ("headwear", "Navy pagdi", [5, 300, 155, 700]),
        ("upper_clothes", "Navy waistcoat", [180, 220, 610, 790]),
        ("upper_clothes", "Cream kurta", [190, 235, 700, 770]),
        ("pajama", "Cream pajama", [680, 300, 980, 700]),
    ]
    plans = [
        {"category": category, "recognized_label": label, "garment_description": label,
         "box_2d": bounds, "prompt_source": "openai:test", "item_count": None}
        for category, label, bounds in garments
    ]
    rendered = Image.new("RGB", (2048, 2048), "white")
    with (
        patch.object(studio_pipeline, "analyze_garment_and_build_prompts", return_value=plans),
        patch.object(studio_pipeline, "generate_image_via_flux1", return_value=(rendered, {})) as generate,
        patch.object(studio_pipeline, "validate_product_output", return_value={"verified": True}) as validate,
    ):
        result = studio_pipeline.execute_studio_generation(source, "pagdi-four-items")

    assert result["outfit_group"] is None
    assert result["total_garments"] == result["total_detected"] == generate.call_count == 4
    assert all(call.kwargs["expected_count"] == 1 for call in validate.call_args_list)
    assert [item["recognized_label"] for item in result["garments"]] == [label for _, label, _ in garments]
    headwear_request = next(call.kwargs for call in generate.call_args_list if "Navy pagdi" in call.kwargs["prompt"])
    assert "Isolate exactly one standalone headwear item" in headwear_request["prompt"]


def test_all_items_fails_instead_of_silently_returning_one_fallback_item(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="needs vision analysis to count separate garments"):
        analyze_garment_and_build_prompts(Image.new("RGB", (64, 96)), target_garment="all")


def test_pagdi_kurta_inventory_rechecks_visible_missing_pajama(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    existing = [
        {"category": "headwear", "recognized_label": "Blue pagdi", "garment_description": "Blue pagdi", "box_2d": [5, 300, 160, 700]},
        {"category": "upper_clothes", "recognized_label": "Navy waistcoat", "garment_description": "Navy waistcoat", "box_2d": [180, 220, 600, 790]},
        {"category": "upper_clothes", "recognized_label": "Cream kurta", "garment_description": "Cream kurta", "box_2d": [180, 240, 720, 760]},
    ]
    responses = []
    for result in (
        {"garments": existing},
        {"missing_garments": [], "duplicate_entries": []},
        {"garments": [{"category": "", "recognized_label": "Cream pajama",
                       "garment_description": "Cream straight pajama trousers", "box_2d": [680, 300, 980, 700]}]},
    ):
        response = MagicMock()
        response.json.return_value = {"choices": [{"message": {"content": json.dumps(result)}}]}
        responses.append(response)
    with patch("app.core.studio.prompts.httpx.Client") as client:
        client.return_value.__enter__.return_value.post.side_effect = responses
        plans = analyze_garment_and_build_prompts(Image.new("RGB", (256, 384)), target_garment="all")

    assert [plan["category"] for plan in plans] == ["headwear", "upper_clothes", "upper_clothes", "pajama"]
    assert plans[-1]["recognized_label"] == "Cream pajama"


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
        patch("app.core.studio.prompts.httpx.Client") as client,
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


def test_waistcoat_chain_stays_with_its_garment_in_seedream_request(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(studio_pipeline, "OUTPUT_DIR", tmp_path)
    source = Image.new("RGB", (500, 600), "navy")
    source.paste("gold", (260, 195, 325, 205))
    chain = "Gold double-loop pocket chain with two mounts on the image-right chest"
    garments = [
        {
            "category": "upper_clothes", "recognized_label": "Navy waistcoat", "garment_description": "Navy waistcoat",
            "box_2d": [100, 180, 620, 780],
            "mounted_trim": [{"description": chain, "box_2d": [315, 508, 360, 666]}],
        },
        {
            "category": "upper_clothes", "recognized_label": "Red shirt", "garment_description": "Red shirt",
            "box_2d": [100, 120, 640, 845],
            "mounted_trim": [],
        },
    ]
    response = MagicMock()
    response.json.return_value = {"choices": [{"message": {"content": json.dumps({"garments": garments})}}]}
    rendered = Image.new("RGB", (2048, 2048), "white")
    with (
        patch("app.core.studio.prompts.httpx.Client") as client,
        patch.object(studio_pipeline, "generate_image_via_flux1", return_value=(rendered, {})) as generate,
        patch.object(studio_pipeline, "validate_product_output", return_value={"verified": True}),
    ):
        client.return_value.__enter__.return_value.post.return_value = response
        result = studio_pipeline.execute_studio_generation(source, "coat-trim")

    assert result["total_garments"] == generate.call_count == 2
    requests = [call.kwargs for call in generate.call_args_list]
    waistcoat = next(request for request in requests if "Product: Navy waistcoat" in request["prompt"])
    shirt = next(request for request in requests if "Product: Red shirt" in request["prompt"])
    assert chain in waistcoat["prompt"]
    assert "Retain it on this garment" in waistcoat["prompt"]
    assert len(waistcoat["reference_image"]) == 2
    detail = waistcoat["reference_image"][1]
    assert detail.getpixel((detail.width // 2, detail.height // 2)) == (255, 215, 0)
    assert chain not in shirt["prompt"]
    assert isinstance(shirt["reference_image"], Image.Image)


@pytest.mark.parametrize("matches", [True, False])
def test_cloth_submits_once_even_when_fidelity_review_fails(monkeypatch, tmp_path, matches):
    monkeypatch.setattr(studio_pipeline, "OUTPUT_DIR", tmp_path)
    source = Image.new("RGB", (200, 300), "navy")
    initial = Image.new("RGB", (2048, 2048), "lightblue")
    plan = {
        "category": "pants",
        "recognized_label": "Cargo jeans",
        "prompt_source": "openai:test",
        "box_2d": [100, 100, 950, 900],
        "visible_detail_boxes": [[300, 200, 500, 500], [0, 0, 300, 300]],
    }
    mismatch = ["The denim wash is too light."]
    with (
        patch.object(studio_pipeline, "analyze_garment_and_build_prompts", return_value=[plan]),
        patch.object(studio_pipeline, "generate_image_via_flux1", return_value=(initial, {})) as generate,
        patch.object(studio_pipeline, "review_cloth_fidelity", return_value=[] if matches else mismatch),
        patch.object(studio_pipeline, "validate_product_output", return_value={"verified": True}),
    ):
        item = studio_pipeline.execute_studio_generation(source, "wash-test")["garments"][0]

    generate.assert_called_once()
    first = generate.call_args.kwargs
    assert len(first["reference_image"]) == 2
    assert first["reference_image"][1].size == (60, 60)
    assert item["validation_metrics"]["verified"] is matches
    if not matches:
        assert item["validation_metrics"]["quality_tier"] == "rejected"
        assert mismatch[0] in item["validation_errors"]
    with Image.open(tmp_path / item["image"]) as saved:
        assert saved.getpixel((0, 0)) == initial.getpixel((0, 0))


def test_cloth_review_uses_target_crop_without_assuming_inventory_description():
    source = Image.new("RGB", (200, 300), "navy")
    output = Image.new("RGB", (200, 200), "white")
    plan = {
        "category": "coat",
        "box_2d": [100, 200, 900, 800],
        "garment_description": "Fully buttoned coat",
    }
    with patch(
        "app.core.studio.prompts._compare_product_images",
        return_value={"target_mismatches": []},
    ) as compare:
        assert review_cloth_fidelity(source, output, plan) == []

    _, request, full, rendered, detail = compare.call_args.args
    assert full is source and rendered is output
    assert detail.size == (120, 240)
    assert "Fully buttoned coat" not in request


def test_frame_cropped_garment_preserves_reference_edges_and_requests_partial_render():
    source = Image.new("RGB", (200, 300), "navy")
    plan = {"category": "upper_clothes", "cropped_by_frame": True, "box_2d": [500, 100, 1000, 900]}
    reference = studio_pipeline.prepare_cloth_reference(source, plan, 1)
    assert reference.size == (160, 150)
    prompt = studio_pipeline.build_seedream_cloth_prompt(plan)
    assert "isolate only the photographed portion" in prompt
    assert "keep the entire hem in frame" not in prompt


def test_cropped_fabric_preview_preserves_source_pixels_without_paid_render(monkeypatch, tmp_path):
    monkeypatch.setattr(studio_pipeline, "OUTPUT_DIR", tmp_path)
    source = Image.new("RGB", (200, 300), "pink")
    source.paste("navy", (40, 180, 120, 240))
    plan = {
        "category": "upper_clothes", "recognized_label": "Cropped top", "cropped_by_frame": True,
        "box_2d": [500, 100, 1000, 900], "visible_detail_boxes": [[600, 200, 800, 600]],
    }
    with (
        patch.object(studio_pipeline, "analyze_garment_and_build_prompts", return_value=[plan]),
        patch.object(studio_pipeline, "generate_image_via_flux1") as generate,
    ):
        item = studio_pipeline.execute_studio_generation(source, "fabric-detail")["garments"][0]
    generate.assert_not_called()
    assert item["validation_metrics"]["validation_scope"] == "source_fabric_detail"
    with Image.open(tmp_path / item["image"]) as saved:
        assert saved.crop((984, 994, 1064, 1054)).tobytes() == source.crop((40, 180, 120, 240)).tobytes()


def test_inventory_audit_adds_missing_layers_to_generation_queue(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(studio_pipeline, "OUTPUT_DIR", tmp_path)
    source = Image.new("RGB", (500, 750), "grey")
    garments = [
        {"category": category, "recognized_label": label, "garment_description": label, "box_2d": bounds}
        for category, label, bounds in [
            ("upper_clothes", "Overcoat", [100, 120, 820, 880]),
            ("upper_clothes", "Navy blue puffer jacket", [130, 260, 550, 740]),
            ("upper_clothes", "Sweater", [140, 410, 480, 590]),
            ("pants", "Jeans", [480, 300, 960, 710]),
            ("upper_clothes", "Plaid shirt", [210, 340, 590, 650]),
            ("scarf", "Patterned scarf", [110, 230, 470, 730]),
        ]
    ]
    responses = []
    aliases = [
        {**garments[2], "recognized_label": "Cream knit pullover", "box_2d": [155, 430, 460, 580]},
    ]
    for inventory in (
        {"garments": [*garments[:4], *aliases]},
        {
            "missing_garments": [
                garments[0], *garments[4:],
                {**garments[1], "category": "vest", "recognized_label": "Navy blue puffer vest",
                 "box_2d": [170, 290, 500, 710]},
            ],
            "duplicate_entries": [{"drop_index": 4, "keep_index": 2}],
        },
    ):
        response = MagicMock()
        response.json.return_value = {"choices": [{"message": {"content": json.dumps(inventory)}}]}
        responses.append(response)

    with (
        patch("app.core.studio.prompts.httpx.Client") as client,
        patch.object(studio_pipeline, "generate_image_via_flux1",
                     return_value=(Image.new("RGB", (2048, 2048), "white"), {})) as generate,
        patch.object(studio_pipeline, "review_cloth_fidelity", return_value=[]),
        patch.object(studio_pipeline, "validate_product_output", return_value={"verified": True}),
    ):
        post = client.return_value.__enter__.return_value.post
        post.side_effect = responses
        result = studio_pipeline.execute_studio_generation(source, "layer-audit")

    assert post.call_count == 2
    assert result["total_detected"] == result["total_extracted"] == generate.call_count == 6
    assert [item["recognized_label"] for item in result["garments"]] == [
        garment["recognized_label"] for garment in garments
    ]
