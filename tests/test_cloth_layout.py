from unittest.mock import Mock

import pytest
from PIL import Image, ImageDraw

from app.core.studio import pipeline
from app.core.studio.prompts.cloth_generation import (
    _build_outfit_generation_plan,
    build_seedream_cloth_prompt,
)
from app.schemas.outfit_grouping import create_parent_outfit_from_items


def test_dupatta_layout_for_assembled_and_combined_dresses():
    pieces = [
        {"category": category, "recognized_label": category, "garment_id": str(i)}
        for i, category in enumerate(("kurta", "churidar", "dupatta"))
    ]
    outfit = create_parent_outfit_from_items("example", pieces)
    assembled = _build_outfit_generation_plan(outfit, pieces, None)
    for plan in (assembled, {"category": "dress", "includes_dupatta": True}):
        prompt = build_seedream_cloth_prompt(plan)
        assert "over both shoulders" in prompt
        assert "left and right front edges" in prompt
        assert "No duplicates" in prompt
    for category in ("dress", "dupatta", "pants"):
        assert "over both shoulders" not in build_seedream_cloth_prompt({"category": category})


def catalog(duplicate):
    image = Image.new("RGB", (2048, 2048), "white")
    draw = ImageDraw.Draw(image)
    for x in ([540, 1508] if duplicate else [1024]):
        draw.rectangle((x-330, 160, x+330, 1990), fill="darkgreen")
        for side in (-1, 1):
            draw.line((x+side*265, 220, x+side*414, 1040), fill="darkgreen", width=152)
            draw.line((x+side*170, 155, x+side*320, 1190), fill="gold", width=90)
    return image


def test_single_outfit_with_trouser_gap():
    image = catalog(False)
    ImageDraw.Draw(image).rectangle((930, 1120, 1120, 2000), fill="white")
    assert not pipeline._has_side_by_side_outfits(image)


@pytest.mark.parametrize("retry_duplicate", [False, True])
def test_split_outfit_not_saved(monkeypatch, tmp_path, retry_duplicate):
    split = catalog(True)
    generate = Mock(side_effect=[(split, {}), (split if retry_duplicate else catalog(False), {})])
    monkeypatch.setattr(pipeline, "generate_image_via_flux1", generate)
    monkeypatch.setattr(pipeline, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(pipeline, "validate_product_output", lambda *a, **kw: {"verified": True})
    plan = {"category": "dress", "recognized_label": "Kurta with dupatta", "includes_dupatta": True}
    args = (0, plan, 1, catalog(False), "case", False, None)
    if retry_duplicate:
        with pytest.raises(RuntimeError, match="duplicate outfits"):
            pipeline._process_single_planned_garment(*args)
        assert not list(tmp_path.iterdir())
    else:
        item, *_ = pipeline._process_single_planned_garment(*args)
        assert item["trace"]["prompt"] == generate.call_args.kwargs["prompt"]
        with Image.open(tmp_path / item["image"]) as saved:
            assert saved.getpixel((1024, 1500)) == (0, 100, 0)
    assert generate.call_count == 2
    assert "single neckline" in generate.call_args.kwargs["prompt"]
    assert [call.kwargs["idempotency_key"] for call in generate.call_args_list] == [
        "case:garment_001:cloth:layout:0",
        "case:garment_001:cloth:layout:1",
    ]
