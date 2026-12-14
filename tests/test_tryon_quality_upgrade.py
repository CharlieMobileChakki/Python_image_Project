import asyncio
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from time import monotonic, sleep
from unittest.mock import Mock

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw
import httpx
import pytest

from app.core.ai_generation import tryon_stylist as stylist
from app.core.ai_generation.flux1_client import fit_full_body_frame
from app.core.ai_generation.tryon_accessories import accessory_wear, jewelry_components
from app.core.ai_generation.tryon_pose_references import POSE_REFERENCES, neutral_pose_map
from app.core.pipeline import tryon_identity, tryon_quality, virtual_tryon as pipeline


def photo(color, size=(256, 384)):
    with BytesIO() as buffer:
        Image.new("RGB", size, color).save(buffer, format="PNG")
        return buffer.getvalue()


def garment(name, index=0):
    return {"filename": name + ".png", "bytes": photo((50 + index * 20, 23, 51)), "role_hint": "auto"}


def test_full_body_canvas_retains_provider_top_and_bottom():
    native = Image.new("RGB", (80, 120), "white")
    for y in range(112, 120):
        for x in range(25, 55):
            native.putpixel((x, y), (220, 20, 20))
    result = fit_full_body_frame(native, (80, 80))
    assert result.size == (80, 80)
    assert result.getpixel((40, 79))[0] > result.getpixel((40, 79))[1]


def test_studio_bottom_edge_distinguishes_a_cut_shoe_from_a_complete_shoe_and_shadow():
    floor = Image.new("RGB", (180, 300), "#e3e0dc")
    shadow = ImageDraw.Draw(floor)
    shadow.rectangle((44, 288, 108, 299), fill="#b6b3af")
    complete = floor.copy()
    ImageDraw.Draw(complete).rectangle((67, 270, 95, 292), fill="#9b673d")
    clipped = floor.copy()
    ImageDraw.Draw(clipped).rectangle((67, 270, 95, 299), fill="#9b673d")
    assert not tryon_quality._subject_intersects_studio_floor_edge(complete)
    assert tryon_quality._subject_intersects_studio_floor_edge(clipped)


def test_pose_library_is_broad_and_maps_have_no_person_palette():
    assert 50 <= len(POSE_REFERENCES) <= 100
    assert len({study["family"] for study in POSE_REFERENCES.values()}) >= 15
    diagram = neutral_pose_map(POSE_REFERENCES["walk_defined_original"]["geometry"], (240, 320))
    assert {color for _, color in diagram.getcolors()} == {(255, 255, 255), (32, 32, 32)}


@pytest.fixture
def engine(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setattr(pipeline, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(pipeline, "is_flux1_configured", lambda: True)
    monkeypatch.setattr(pipeline, "TRYON_OUTPUT_WIDTH", 320)
    monkeypatch.setattr(pipeline, "TRYON_OUTPUT_HEIGHT", 480)
    renderer = Mock(return_value=(Image.new("RGB", (320, 480)), {"credits": 3}))
    monkeypatch.setattr(pipeline, "generate_image_via_flux1", renderer)
    monkeypatch.setattr(pipeline, "review_tryon_face", Mock(return_value="accepted"))
    monkeypatch.setattr(pipeline, "review_tryon_outfit", Mock(return_value={"status": "accepted"}))
    return renderer


@pytest.mark.parametrize(("names", "layers"), [
    (["T-shirt"], {"top"}),
    (["Blue blazer", "Beige trousers"], {"outerwear", "bottom"}),
    (["Blue blazer", "White shirt", "Beige trousers"], {"outerwear", "top", "bottom"}),
    (["Canvas jacket", "T-shirt", "Indigo jeans"], {"outerwear", "top", "bottom"}),
    (["Red gold saree", "Crimson blouse"], {"full_outfit", "top"}),
    (["Embroidered kurti", "Wide palazzo"], {"top", "bottom"}),
    (["Western wrap dress"], {"full_outfit"}),
    (["Trench coat", "Blue blazer", "Suit vest", "Thermal top", "White shirt", "Trousers"],
     {"coat", "outerwear", "midlayer", "underlayer", "top", "bottom"}),
    (["Brocade kurti", "Palazzo", "Gold paisley dupatta"], {"top", "bottom", "drape"}),
    (["Unisex hoodie", "Unisex jeans"], {"top", "bottom"}),
])
def test_compatible_inventory_reaches_seedream(names, layers, engine):
    events = {}
    output = pipeline.process_virtual_tryon_pipeline(
        photo((129, 82, 58)), [garment(name, index) for index, name in enumerate(names)],
        progress=lambda stage, details: events.update({stage: details}), pose_variant=0,
    )
    assert len(output["combinations"]) == engine.call_count == 1
    assert set(output["combinations"][0]["selected_garment_indices"]) == set(range(len(names)))
    assert {item["layer"] for item in events["Outfit and pose planned"]["outfit"]["items"]} == layers
    assert len(engine.call_args.kwargs["reference_image"]) == len(names) + 1
    assert "plain black" not in output["combinations"][0]["prompt_used"]


def test_portrait_conditioning_and_conservative_pose_fallback(engine, monkeypatch):
    analyze = pipeline.analyze_wardrobe_and_plan_tryon

    def traced_analysis(**kwargs):
        return {**analyze(**kwargs), "avatar_face_box_2d": [50, 250, 350, 750],
                "visible_clothing": {"bottom": "original carpenter jeans"}}

    monkeypatch.setattr(pipeline, "analyze_wardrobe_and_plan_tryon", traced_analysis)
    people = [(125, 85, 55), (125, 85, 55), (215, 174, 140)]
    for variant, color in enumerate(people):
        pipeline.process_virtual_tryon_pipeline(photo(color), [garment("T-shirt")], pose_variant=variant)
    for call, color in zip(engine.call_args_list, people):
        refs = call.kwargs["reference_image"]
        assert refs[0].size == (256, 384)
        assert refs[2].width > 128 and refs[2].height > 115
        assert refs[0].getpixel((60, 60)) == refs[2].getpixel((1, 1)) == color
        assert "original carpenter jeans" in call.kwargs["prompt"]
    assert engine.call_args_list[0].kwargs["prompt"] == engine.call_args_list[1].kwargs["prompt"]
    assert pipeline.review_tryon_face.call_count == 3


def test_conflicting_items_generate_the_best_single_outfit(engine):
    names = ["Dress", "Kurti", "Palazzo", "Dupatta"]
    output = pipeline.process_virtual_tryon_pipeline(
        photo((62, 28, 11)), [garment(name, index) for index, name in enumerate(names)], max_combinations=2,
    )
    sets = {frozenset(look["selected_garment_indices"]) for look in output["combinations"]}
    assert sets == {frozenset({1, 2, 3})}
    assert engine.call_count == 1


def test_old_portrait_analysis_still_preserves_a_visible_shirt_under_outerwear():
    items = [{"garment_index": 0, "role": "outerwear", "title": "Blazer"},
             {"garment_index": 1, "role": "bottom", "title": "Trousers"}]
    outfit = tryon_quality.plan_outfit(
        {"garments": items, "original_worn_clothes": "White floral shirt, no lower garment visible"}, items, [],
    )
    assert outfit.preserved_clothing == {"top": "White floral shirt"}
    assert outfit.needs_full_length
    assert "Never crop trousers" in outfit.framing


@pytest.mark.parametrize(("titles", "accessories", "source", "visibility"), [
    (["Navy blazer", "Black trousers"], [], "not_required", "full"),
    (["White polo"], [], "not_required", "not_applicable"),
    (["Floor-length gown"], [], "not_required", "hidden"),
    (["Black trousers"], [{"title": "Brown boots", "accessory_type": "leather_boots"}], "user_provided", "full"),
])
def test_footwear_respects_garment_framing_and_selected_shoes(titles, accessories, source, visibility):
    items = [{"garment_index": index, "role": role, "title": title} for index, (role, title) in enumerate(zip(
        {"Navy blazer": ["outerwear", "bottom"], "White polo": ["top"], "Floor-length gown": ["full_outfit"],
         "Black trousers": ["bottom"]}[titles[0]], titles,
    ))]
    outcome = tryon_quality.plan_outfit({"garments": items}, items, accessories)
    assert outcome.footwear.source == source
    assert outcome.footwear.visibility == visibility
    if source == "user_provided":
        assert outcome.footwear.style == "Brown boots"


@pytest.mark.parametrize(("avatar_gender", "jewelry_gender"), [("male", "women"), ("female", "men")])
def test_uploaded_jewelry_is_worn_on_both_avatar_genders(avatar_gender, jewelry_gender, engine, monkeypatch):
    from app.api import virtual_tryon as route
    from app.main import app

    base_analysis = pipeline.analyze_wardrobe_and_plan_tryon
    original_analyze = stylist._analyze_accessory_single
    fixtures = {
        "set.png": {
            "accessory_type": "jewelry set", "title": "Gold necklace and earrings", "body_placement": "held in hand",
            "jewelry_components": [{"kind": "necklace", "count": 1}, {"kind": "earrings", "count": 2}],
            "product_box_2d": [220, 220, 780, 780],
        },
        "chudi.png": {"accessory_type": "chudi", "title": "Gold chudi", "body_placement": "around waist"},
    }

    def planned(**kwargs):
        plan = base_analysis(**kwargs)
        items = []
        for entry in kwargs["accessories"]:
            vision = Mock(return_value={**fixtures[entry["filename"]], "target_gender": jewelry_gender})
            with monkeypatch.context() as patch:
                patch.setattr(stylist, "_call_openai_json", vision)
                items.append(original_analyze(entry, "test-key", "test-model", "https://example.test"))
        plan["avatar_gender"], plan["accessories"] = avatar_gender, items
        plan["combinations"] = stylist._build_deterministic_combinations(plan["garments"], items, 1, "smart_casual")
        return plan

    async def read(upload, expected="product"):
        return await upload.read()

    monkeypatch.setattr(route, "validate_and_read_image", read)
    monkeypatch.setattr(pipeline, "analyze_wardrobe_and_plan_tryon", planned)
    client = TestClient(app)
    response = client.post("/api/virtual-tryon", files=[
        ("avatar", ("avatar.png", photo((100, 60, 40)), "image/png")),
        ("tops", ("shirt.png", photo((20, 30, 50)), "image/png")),
        ("accessories", ("set.png", photo((200, 180, 50)), "image/png")),
        ("accessories", ("chudi.png", photo((150, 130, 70)), "image/png")),
    ], data={"include_base64": "false"})
    assert response.status_code == 200, response.text
    look = response.json()["combinations"][0]
    assert look["selected_accessory_indices"] == [0, 1]
    assert "around the neck" in look["accessory_details"][0]["body_placement"]
    assert "earlobes" in look["accessory_details"][0]["body_placement"]
    assert "encircling the wrist" in look["accessory_details"][1]["body_placement"]
    assert "exactly 2 supplied pieces" in engine.call_args.kwargs["prompt"]
    assert "wear this set on exactly one wrist" in engine.call_args.kwargs["prompt"]
    assert engine.call_args.kwargs["compact_reference"]
    assert engine.call_args.kwargs["reference_image"][2].width < 256
    assert "_product_box_2d" not in response.json()["accessory_catalog"][0]


def test_unverified_accessories_fail_review_and_name_the_correct_wear_position(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setattr(tryon_quality, "detect_tryon_face", lambda image: (65, 30, 125, 95))
    image = Image.new("RGB", (200, 330))
    top = {"role": "top", "title": "Open collar shirt", "garment_index": 0}
    accessories = [
        {"accessory_index": 0, "accessory_type": "earrings", "title": "Gold pair"},
        {"accessory_index": 1, "accessory_type": "chudi", "title": "Gold chudi"},
    ]
    outfit = tryon_quality.plan_outfit({"garments": [top]}, [top], accessories)
    result = {
        **dict.fromkeys(tryon_quality.CORE_CHECKS + tryon_quality.INTEGRATION_CHECKS, "pass"),
        "missing": [], "unexpected": [], "issues": [], "footwear_visible": False,
        "pose": "suitable", "layering": "pass", "professional_pose": "pass", "footwear_accuracy": "not_applicable",
        "accessory_wearing": [{"accessory_index": 0, "status": "fail", "issue": "Earrings hanging from the necklace."}],
    }
    vision = Mock(return_value=result)
    monkeypatch.setattr(tryon_quality, "_call_openai_json", vision)
    kwargs = {"landmarks": {"left_wrist": (.3, .6), "right_wrist": (.7, .62)}}
    failed = tryon_quality.review_tryon_outfit(image, image, [image, image, image], outfit, **kwargs)
    assert failed["status"] == "accessory_mismatch"
    assert "earlobes" in failed["issues"][0]
    assert "encircling the wrist" in failed["issues"][1]
    labels = [block["text"] for block in vision.call_args.args[1] if block["type"] == "text"]
    assert any("both ears, neck" in label for label in labels)
    assert any("right wrist" in label for label in labels)
    result["accessory_wearing"] = [
        {"accessory_index": 0, "status": "pass", "issue": ""},
        {"accessory_index": 1, "status": "pass", "issue": "", "bangle_wrists": 2, "bangle_count": 6},
    ]
    duplicate = tryon_quality.review_tryon_outfit(image, image, [image, image, image], outfit, **kwargs)
    assert duplicate["status"] == "accessory_mismatch"
    assert "Expected the supplied bangles on 1 wrist" in duplicate["issues"][0]
    result["accessory_wearing"][1].update(bangle_wrists=1, bangle_count=3)
    assert tryon_quality.review_tryon_outfit(image, image, [image, image, image], outfit, **kwargs)["status"] == "accepted"


def test_single_earring_and_chain_strap_keep_their_distinct_placements():
    single = {"accessory_type": "earrings", "jewelry_components": [{"kind": "earring", "count": 1}]}
    assert "one visible earlobe" in accessory_wear(single)
    assert jewelry_components({"accessory_type": "handbag", "title": "Gold chain strap handbag"}) == []
    assert jewelry_components({"accessory_type": "nose ring"})[0]["kind"] == "nose_ring"


def test_maang_tikka_pendant_uses_the_forehead_even_with_a_generic_necklace_label():
    item = {
        "accessory_type": "gold pendant",
        "title": "Maang tikka with gold teardrop pendant",
        "jewelry_components": [{"kind": "necklace", "count": 1}],
    }
    assert jewelry_components(item) == [{"kind": "headpiece", "count": 1}]
    assert "upper forehead" in accessory_wear(item)


def test_stylist_keeps_the_chosen_jewelry_set_without_stacking_competing_pieces():
    gown = {"garment_index": 0, "title": "White gown", "role": "full_outfit"}
    jewelry = [
        {"accessory_index": 0, "title": "Gold necklace", "body_placement": "neck"},
        {"accessory_index": 1, "title": "Gold necklace and earrings set", "body_placement": "ears and neck",
         "jewelry_components": [{"kind": "necklace", "count": 1}, {"kind": "earrings", "count": 2}]},
        {"accessory_index": 2, "title": "Drop earrings", "body_placement": "ears"},
        {"accessory_index": 3, "title": "Gold kada", "body_placement": "wrist"},
        {"accessory_index": 4, "title": "Maang tikka", "body_placement": "head"},
    ]
    planned = stylist._sanitize_combinations(
        [{"selected_garment_indices": [0], "selected_accessory_indices": [1, 3]}],
        [gown], jewelry, 1, "formal",
    )
    assert planned[0]["selected_accessory_indices"] == [1, 3, 4]


def test_independent_bangle_count_can_override_a_passing_first_review(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setattr(tryon_quality, "detect_tryon_face", lambda image: None)
    image = Image.new("RGB", (200, 330))
    top = {"role": "top", "title": "Shirt", "garment_index": 0}
    item = {"accessory_index": 0, "title": "Gold chudi", "accessory_type": "chudi",
            "jewelry_components": [{"kind": "bangles", "count": 3, "wrists": 1}]}
    outfit = tryon_quality.plan_outfit({"garments": [top]}, [top], [item])
    result = {
        **dict.fromkeys(tryon_quality.CORE_CHECKS + tryon_quality.INTEGRATION_CHECKS, "pass"),
        "missing": [], "unexpected": [], "issues": [], "footwear_visible": False,
        "pose": "suitable", "layering": "pass", "professional_pose": "pass", "footwear_accuracy": "not_applicable",
        "accessory_wearing": [{"accessory_index": 0, "status": "pass", "issue": "", "bangle_count": 3, "bangle_wrists": 2}],
    }
    independent = {"region_a_count": 4, "region_b_count": 0}
    vision = Mock(side_effect=[result, independent])
    monkeypatch.setattr(tryon_quality, "_call_openai_json", vision)
    reviewed = tryon_quality.review_tryon_outfit(image, image, [image, image], outfit)
    assert reviewed["status"] == "accessory_mismatch"
    assert "Expected 3 bangles total" in reviewed["issues"][0]
    assert reviewed["accessory_wearing"][0]["bangle_count"] == 4


def test_accessory_mismatch_never_submits_a_second_render(engine, monkeypatch, tmp_path):
    monkeypatch.setenv("TRYON_QUALITY_RETRIES", "1")
    pipeline.review_tryon_outfit.return_value = {
        "status": "accessory_mismatch", "issues": ["Gold chudi is held in the hand."],
    }
    with pytest.raises(RuntimeError, match="accessories were worn correctly"):
        pipeline.process_virtual_tryon_pipeline(
            photo((120, 80, 50)), [garment("Black shirt")], accessory_entries=[garment("gold chudi")],
        )
    assert engine.call_count == 1
    assert not list(tmp_path.glob("*.png"))


def test_directed_footwear_respects_supplied_shoes_and_covered_hem():
    gown = {"title": "Floor-length gown", "garment_length": "floor_length",
            "role": "full_outfit", "garment_index": 0}
    proposal = {"source": "ai_selected", "description": "Pale blue satin slippers", "visibility": "full",
                "reason": "Related to the fabric palette"}
    plain = tryon_quality.plan_outfit({"garments": [gown]}, [gown], [])
    assert tryon_quality.apply_footwear_direction(plain, proposal).footwear.visibility == "hidden"
    shoe = {"title": "Brown boots", "accessory_type": "leather_boots"}
    supplied = tryon_quality.plan_outfit({"garments": [gown]}, [gown], [shoe])
    shoes = tryon_quality.apply_footwear_direction(supplied, proposal).footwear
    assert (shoes.source, shoes.visibility, shoes.style) == ("user_provided", "hidden", "Brown boots")


def test_narrow_pose_uses_a_wider_canvas_for_a_floor_length_gown(engine, monkeypatch):
    base_analysis = pipeline.analyze_wardrobe_and_plan_tryon

    def analyze(**kwargs):
        result = base_analysis(**kwargs)
        result["garments"][0]["garment_length"] = "floor_length"
        return result

    def pose(*args, pose_diagnostics, **kwargs):
        pose_diagnostics.update(reference_cues="Hands low and feet together.", reference_head_to_floor=True)
        return {"direction": "Hands low and feet together.", "source": "ai_outfit_pose"}

    monkeypatch.setattr(pipeline, "analyze_wardrobe_and_plan_tryon", analyze)
    monkeypatch.setattr(pipeline, "plan_outfit_pose", pose)
    pipeline.process_virtual_tryon_pipeline(
        photo((120, 80, 50)), [garment("Gown")], pose_reference_bytes=photo((25, 50, 110), (210, 440)),
    )
    request = engine.call_args.kwargs
    assert request["width"] / request["height"] == pytest.approx(.75, abs=.02)
    assert any(image.size == (210, 440) for image in request["reference_image"])
    assert "Keep the complete drape, pallu or train inside the image" in request["prompt"]
    engine.assert_called_once()


def test_comparison_shares_plan_and_prompt_and_keeps_rejected_renders(tmp_path, engine, monkeypatch):
    analyze = Mock(wraps=pipeline.analyze_wardrobe_and_plan_tryon)
    monkeypatch.setattr(pipeline, "analyze_wardrobe_and_plan_tryon", analyze)
    pipeline.review_tryon_face.side_effect = ["face_changed", "accepted"]
    events = []
    result = pipeline.process_virtual_tryon_pipeline(
        photo((120, 80, 50)), [garment("Blue blazer"), garment("Black trousers", 1)],
        output_dir=tmp_path, benchmark_models=("gpt-image-2-6", "seedream-5-0-flash"),
        progress=lambda stage, info: events.append((stage, info)),
    )
    assert analyze.call_count == 1
    assert engine.call_count == 2
    first, second = [call.kwargs for call in engine.call_args_list]
    assert first["prompt"] == second["prompt"]
    assert first["reference_image"] is second["reference_image"]
    assert first["model_id"] != second["model_id"]
    assert len([event for event in events if event[0] == "Candidate rendered"]) == 2
    assert [model["accepted"] for model in result["models"]] == [False, True]
    assert pipeline.review_tryon_outfit.call_count == 2
    assert not list(tmp_path.glob("*.png"))


def test_paired_benchmark_adds_only_a_neutral_diagram(engine, monkeypatch):
    def planned(*args, pose_diagnostics, **kwargs):
        pose_diagnostics["selected"] = {"reference_id": "open_stance"}
        return {"direction": "A balanced stance.", "source": "ai_outfit_pose"}

    monkeypatch.setattr(pipeline, "plan_outfit_pose", planned)
    result = pipeline.process_virtual_tryon_pipeline(
        photo((110, 56, 25)), [garment("Trousers")], benchmark_models=("seedream-5-0-flash",),
        benchmark_pose_modes=("text", "diagram"),
    )
    text_call, diagram_call = [call.kwargs for call in engine.call_args_list]
    assert diagram_call["reference_image"][:-1] == text_call["reference_image"]
    assert "> is an abstract joint guide only" in diagram_call["prompt"]
    assert diagram_call["prompt"].startswith(text_call["prompt"])
    assert {color for _, color in diagram_call["reference_image"][-1].getcolors()} == {(255, 255, 255), (32, 32, 32)}
    assert [record["conditioning_mode"] for record in result["models"]] == ["text", "diagram"]


def test_garment_mismatch_and_unverified_face_each_stop_at_one_render(engine, tmp_path):
    pipeline.review_tryon_outfit.return_value = {"status": "outfit_mismatch", "missing": ["blue blazer"]}
    with pytest.raises(RuntimeError, match="against the uploaded garments"):
        pipeline.process_virtual_tryon_pipeline(photo((120, 80, 50)), [garment("Blue blazer")], pose_variant=1)
    assert engine.call_count == 1
    engine.reset_mock()
    pipeline.review_tryon_outfit.reset_mock()
    pipeline.review_tryon_face.return_value = "review_unavailable"
    with pytest.raises(RuntimeError, match="could not verify the faces"):
        pipeline.process_virtual_tryon_pipeline(photo((120, 80, 50)), [garment("Blue blazer")])
    assert engine.call_count == 1
    pipeline.review_tryon_outfit.assert_not_called()
    assert not list(tmp_path.glob("*.png"))


def test_exhausted_vision_balance_stops_before_seedream(engine, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    response = httpx.Response(429, json={"error": {"code": "credit_balance_exhausted"}})
    monkeypatch.setattr(httpx.Client, "post", Mock(return_value=response))
    with pytest.raises(stylist.TryOnVisionQuotaError, match="credit balance is exhausted"):
        pipeline.process_virtual_tryon_pipeline(photo((120, 80, 50)), [garment("Blue blazer")])
    engine.assert_not_called()


def test_context_crop_keeps_the_neck_and_avoids_face_only_crops():
    source = Image.new("RGB", (200, 300), (120, 80, 60))
    source.putpixel((100, 85), (130, 100, 75))
    context = tryon_identity.portrait_context_crop(source, (75, 30, 125, 80), includes_hair=True)
    assert context is not None
    assert context.getpixel((59, 61)) == (130, 100, 75)
    assert tryon_identity.portrait_context_crop(source, (20, 120, 180, 295)) is None


def test_identity_failure_never_composites_or_saves_a_candidate(engine, tmp_path):
    pipeline.review_tryon_face.side_effect = ["face_changed", "accepted"]
    with pytest.raises(RuntimeError, match="face that matched"):
        pipeline.process_virtual_tryon_pipeline(photo((120, 80, 50)), [garment("Blue blazer")])
    assert engine.call_count == 1
    assert pipeline.review_tryon_face.call_count == 1
    assert pipeline.review_tryon_face.call_args.args[1] is engine.return_value[0]
    assert not list(tmp_path.glob("*.png"))


def test_unscored_pose_reference_stops_before_generation(engine):
    with pytest.raises(RuntimeError, match="Could not score a pose"):
        pipeline.process_virtual_tryon_pipeline(
            photo((120, 80, 50)), [garment("Blue blazer")], pose_reference_bytes=photo((25, 50, 110)),
        )
    engine.assert_not_called()


@pytest.mark.parametrize("retries", [0, 1])
def test_uploaded_pose_stays_in_render_and_wrong_pose_is_never_saved(engine, monkeypatch, tmp_path, retries):
    cues = "Left leg crossed in front of the right. Both hands at the trouser pockets."

    def planned(*args, pose_diagnostics, **kwargs):
        pose_diagnostics["reference_cues"] = cues
        return {"direction": "Stand straight with hands down.", "source": "deterministic_fallback"}

    monkeypatch.setattr(pipeline, "plan_outfit_pose", planned)
    monkeypatch.setattr(pipeline, "detect_tryon_face", lambda image: (40, 40, 160, 160))
    face_detail = Mock(return_value=Image.new("RGB", (60, 80)))
    monkeypatch.setattr(pipeline, "portrait_context_crop", face_detail)
    model_id = "seedream-5-0-flash"
    monkeypatch.setenv("TRYON_FLUX1_MODEL", model_id)
    monkeypatch.setitem(pipeline.FLUX_IMAGE_MODELS, model_id,
                        replace(pipeline.FLUX_IMAGE_MODELS[model_id], max_references=3))
    monkeypatch.setenv("TRYON_QUALITY_RETRIES", str(retries))
    pipeline.review_tryon_outfit.side_effect = [
        {"status": "pose_mismatch", "issues": ["Parallel legs and hands down"]},
        {"status": "accepted"},
    ]
    pose_color = (25, 50, 110)
    args = (photo((120, 80, 50)), [garment("Blue blazer")])
    with pytest.raises(RuntimeError, match="match to the uploaded pose reference"):
        pipeline.process_virtual_tryon_pipeline(*args, pose_reference_bytes=photo(pose_color, (205, 426)))

    face_detail.assert_called_once()
    assert engine.call_count == 1
    for call in engine.call_args_list:
        assert call.kwargs["prompt"].startswith("Use <image3> as the required body pose")
        assert cues in call.kwargs["prompt"]
        assert "Stand straight" not in call.kwargs["prompt"]
        assert call.kwargs["reference_image"][2].getpixel((0, 0)) == pose_color
        assert call.kwargs["preserve_frame"]
        assert abs(call.kwargs["width"] / call.kwargs["height"] - 205 / 426) < 0.06
    reviewed_reference = pipeline.review_tryon_outfit.call_args.kwargs["pose_reference"]
    assert reviewed_reference is engine.call_args.kwargs["reference_image"][2]
    assert not list(tmp_path.glob("*.png"))


@pytest.mark.parametrize("retries", [0, 1])
def test_full_body_pose_checks_native_crop_before_saving(engine, monkeypatch, tmp_path, retries):
    cropped = Image.new("RGB", (122, 244))

    def planned(*args, pose_diagnostics, **kwargs):
        pose_diagnostics.update(reference_cues="Crossed legs, both hands in pockets.",
                                reference_head_to_floor=True, reference_footwear_visible=True,
                                reference_prop="plain chair")
        return {"direction": "Crossed legs.", "source": "ai_outfit_pose"}

    def rendered(**kwargs):
        kwargs["on_native_image"](cropped)
        return engine.return_value

    monkeypatch.setattr(pipeline, "plan_outfit_pose", planned)
    monkeypatch.setenv("TRYON_QUALITY_RETRIES", str(retries))
    engine.side_effect = rendered
    pipeline.review_tryon_outfit.side_effect = lambda source, image, *args, **kwargs: {
        "status": "pose_framing_mismatch" if image is cropped else "accepted",
    }
    def try_on():
        return pipeline.process_virtual_tryon_pipeline(
            photo((120, 80, 50)), [garment("Blue blazer")], pose_reference_bytes=photo((25, 50, 110)),
        )

    with pytest.raises(RuntimeError, match="crop that cut off part of the body"):
        try_on()

    assert engine.call_count == 1
    first = engine.call_args_list[0]
    assert "including a lifted or crossed foot" in first.kwargs["prompt"]
    assert "Use a plain chair only where the pose requires it" in first.kwargs["prompt"]
    assert "Add this one coordinating pair" in first.kwargs["prompt"]
    assert [call.args[1] for call in pipeline.review_tryon_outfit.call_args_list] == [cropped]
    assert not list(tmp_path.glob("*.png"))


def test_first_pose_render_uses_measured_joint_guide(engine, monkeypatch):
    joints = POSE_REFERENCES["open_stance"]["geometry"]

    def planned(*args, pose_diagnostics, **kwargs):
        pose_diagnostics["reference_cues"] = "Hands at different heights, elbows relaxed."
        return {"direction": "Hands at different heights.", "source": "ai_outfit_pose"}

    monkeypatch.setenv("TRYON_QUALITY_RETRIES", "1")
    monkeypatch.setattr(pipeline, "plan_outfit_pose", planned)
    monkeypatch.setattr(pipeline, "local_pose_analysis", lambda image: {
        "landmarks": joints, "measurements": {}, "status": "measured",
    })
    pipeline.review_tryon_outfit.return_value = {"status": "pose_mismatch", "issues": ["Hands mirrored"]}
    with pytest.raises(RuntimeError, match="match to the uploaded pose reference"):
        pipeline.process_virtual_tryon_pipeline(
            photo((120, 80, 50)), [garment("Blue blazer")], pose_reference_bytes=photo((25, 50, 110)),
        )
    assert engine.call_count == 1
    assert "body and arm-placement skeleton guide" in engine.call_args.kwargs["prompt"]
    assert pipeline.review_tryon_outfit.call_args.kwargs["pose_experiment"]


def test_reference_head_instructions_and_landmark_hand_mismatch(engine, monkeypatch):
    target = Image.new("RGB", (80, 120))
    joined = {
        "left_shoulder": (.63, .23), "right_shoulder": (.37, .23),
        "left_hip": (.58, .45), "right_hip": (.42, .45),
        "left_wrist": (.55, .42), "right_wrist": (.45, .42),
        "nose": (.5, .12), "left_elbow": (.68, .36), "right_elbow": (.32, .36),
    }
    lowered = {**joined, "left_wrist": (.66, .57), "right_wrist": (.34, .57)}

    def planned(*args, pose_diagnostics, **kwargs):
        pose_diagnostics.update(reference_cues="Standing with elbows bent.",
                                reference_head_pose="Turn toward the viewer's right with a lowered chin.")
        return {"direction": "Standing with elbows bent.", "source": "ai_outfit_pose"}

    monkeypatch.setattr(pipeline, "plan_outfit_pose", planned)
    monkeypatch.setattr(pipeline, "local_head_geometry", lambda image: {})
    monkeypatch.setattr(pipeline, "local_pose_analysis", lambda image: {
        "landmarks": joined if image.size == target.size else lowered, "measurements": {}, "status": "measured",
    })

    with pytest.raises(RuntimeError, match="match to the uploaded pose reference"):
        pipeline.process_virtual_tryon_pipeline(
            photo((120, 80, 50)), [garment("Blue blazer")],
            pose_reference_bytes=photo((25, 50, 110), target.size),
        )

    prompt = engine.call_args.kwargs["prompt"]
    assert "lowered chin" in prompt
    assert "bring both hands together in front of the waist" in prompt
    assert "only to place the elbows and joined hands" in prompt
    assert "Use the avatar portrait for the face, hair and expression" in prompt
    assert pipeline.review_tryon_face.call_count == 1
    assert pipeline.review_tryon_outfit.call_args.kwargs["reference_geometry"]["candidate_waist_hand_pose"] == "arms_down_at_sides"


def test_high_collar_gown_does_not_require_neckwear_from_old_outfit():
    gown = {"garment_index": 0, "role": "full_outfit", "title": "Evening gown",
            "patterns_and_design": "Silver embroidery and high collar"}
    necklace = {"accessory_index": 0, "accessory_type": "necklace", "title": "Uploaded pendant"}
    wardrobe = {"garments": [gown], "visible_clothing": {"neckwear": "Thin chain.", "drape": "Patterned scarf."}}
    outfit = tryon_quality.plan_outfit(wardrobe, [gown], [necklace])
    assert "neckwear" not in outfit.preserved_clothing
    assert "drape" not in outfit.preserved_clothing
    assert outfit.accessories == [necklace]


def test_review_checks_visual_references_and_rejects_contradictory_acceptance(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    vision = Mock(return_value={
        "garment_fidelity": "pass", "anatomy": "pass", "photographic_quality": "pass", "pose": "variation",
        "garment_coverage": "pass", "source_continuity": "pass",
        "missing": ["polo"], "unexpected": [], "issues": [], "footwear_visible": False,
        "layering": "pass", "professional_pose": "pass", "footwear_accuracy": "not_applicable",
        **dict.fromkeys(tryon_quality.INTEGRATION_CHECKS, "pass"),
    })
    monkeypatch.setattr(tryon_quality, "_call_openai_json", vision)
    image = Image.new("RGB", (60, 80))
    item = {"role": "top", "title": "Polo", "garment_index": 0}
    outfit = tryon_quality.plan_outfit({"garments": [item]}, [item], [])
    assert tryon_quality.review_tryon_outfit(image, image, [image], outfit)["status"] == "outfit_mismatch"
    assert len([entry for entry in vision.call_args.args[1] if entry["type"] == "image_url"]) == 3
    vision.return_value.update(missing=[], issues=["Arms are at different heights from the prompt."])
    assert tryon_quality.review_tryon_outfit(image, image, [image], outfit)["status"] == "accepted"
    vision.return_value.update(face_integration="fail", issues=["A sharp jaw edge is visible over a soft neck."])
    review = tryon_quality.review_tryon_outfit(image, image, [image], outfit)
    assert review["status"] == "outfit_mismatch"
    assert review["checks"]["face_integration"] == "fail"
    vision.return_value.update(face_integration="pass")
    vision.return_value["pose"] = "obstructed"
    assert tryon_quality.review_tryon_outfit(image, image, [image], outfit)["status"] == "outfit_mismatch"
    vision.return_value.update(pose="suitable", garment_coverage="fail", source_continuity="fail", issues=[])
    review = tryon_quality.review_tryon_outfit(image, image, [image], outfit)
    assert review["status"] == "outfit_mismatch"
    assert review["issues"] == ["garment coverage failed review", "source continuity failed review"]
    vision.return_value.update(garment_coverage="pass", source_continuity="pass", footwear_visible=True)
    assert tryon_quality.review_tryon_outfit(image, image, [image], outfit)["unexpected"] == ["Unselected footwear"]
    vision.return_value.update(footwear_visible=False, pose_adherence="fail")
    assert tryon_quality.review_tryon_outfit(image, image, [image], outfit, pose="Hands down")["status"] == "outfit_mismatch"
    pose_photo = Image.new("RGB", (50, 90))
    vision.return_value.update(reference_head_alignment="pass", reference_hand_alignment="pass")
    assert tryon_quality.review_tryon_outfit(
        image, image, [image], outfit, pose_reference=pose_photo,
    )["status"] == "pose_mismatch"
    assert len([entry for entry in vision.call_args.args[1] if entry["type"] == "image_url"]) == 4
    assert "Compare the first photo directly to it" in vision.call_args.args[0]
    vision.return_value.update(pose_adherence="pass", reference_head_alignment="fail")
    review = tryon_quality.review_tryon_outfit(
        image, image, [image], outfit, pose_reference=pose_photo,
        reference_head_pose="Turn to the viewer's right with the chin lowered.",
    )
    assert review["status"] == "pose_mismatch"
    assert "avatar face" in review["issues"][0]
    vision.return_value.update(reference_head_alignment="pass", reference_hand_alignment="fail")
    assert tryon_quality.review_tryon_outfit(image, image, [image], outfit, pose_reference=pose_photo)["status"] == "pose_mismatch"
    vision.return_value["reference_hand_alignment"] = "pass"
    vision.return_value["pose_adherence"] = "uncertain"
    assert tryon_quality.review_tryon_outfit(
        image, image, [image], outfit, pose_reference=pose_photo,
    )["status"] == "pose_review_unavailable"
    vision.return_value.pop("pose_adherence")
    assert tryon_quality.review_tryon_outfit(image, image, [image], outfit, pose="Hands down")["status"] == "review_unavailable"
    trousers = {"role": "bottom", "title": "Trousers", "garment_index": 0}
    full_length = tryon_quality.plan_outfit({"garments": [trousers]}, [trousers], [])
    full_pose = tryon_quality.frame_uploaded_pose(full_length, head_to_floor=True, reference_shoes=True, floor_margin=.123)
    assert "12% of the image height below the lowest shoe" in full_pose.framing
    vision.return_value.update(pose_adherence="pass", footwear_accuracy="pass", footwear_visible=True,
                               full_body_framing="fail")
    assert tryon_quality.review_tryon_outfit(
        image, image, [image], full_pose, pose_reference=pose_photo, reference_head_to_floor=True,
    )["status"] == "pose_framing_mismatch"
    vision.side_effect = [
        {**vision.return_value, "garment_coverage": "fail"},
        {"full_body_framing": "pass", "garment_coverage": "pass"},
    ]
    assert tryon_quality.review_tryon_outfit(
        image, image, [image], full_pose, pose_reference=pose_photo, reference_head_to_floor=True,
    )["status"] == "accepted"
    assert "Uncropped candidate" in vision.call_args.args[1][0]["text"]
    for verified_framing, expected in (("pass", "accepted"), ("fail", "pose_framing_mismatch")):
        vision.side_effect = [
            {**vision.return_value, "full_body_framing": "pass"},
            {"full_body_framing": verified_framing, "garment_coverage": "pass"},
        ]
        assert tryon_quality.review_tryon_outfit(
            image, image, [image], full_pose, pose_reference=pose_photo, reference_head_to_floor=True,
            measured_pose={"body": {"margin_below_lowest_visible_foot": .005}},
        )["status"] == expected
    vision.side_effect = [
        {**vision.return_value, "full_body_framing": "fail"},
        {"full_body_framing": "uncertain", "garment_coverage": "pass"},
    ]
    assert tryon_quality.review_tryon_outfit(
        image, image, [image], full_pose, pose_reference=pose_photo, reference_head_to_floor=True,
    )["status"] == "pose_framing_unavailable"
    clipped = Image.new("RGB", (180, 300), "#e3e0dc")
    ImageDraw.Draw(clipped).rectangle((67, 270, 95, 299), fill="#9b673d")
    vision.side_effect = [
        {**vision.return_value, "full_body_framing": "pass"},
        {"full_body_framing": "pass", "garment_coverage": "pass"},
    ]
    reviewed = tryon_quality.review_tryon_outfit(
        image, clipped, [image], full_pose, pose_reference=pose_photo, reference_head_to_floor=True,
    )
    assert reviewed["status"] == "pose_framing_mismatch"
    assert "original bottom edge" in reviewed["issues"][0]
    vision.side_effect = None
    vision.side_effect = [
        {**vision.return_value, "full_body_framing": "pass", "footwear_visible": False,
         "footwear_accuracy": "uncertain", "pose_adherence": "fail", "missing": ["Planned footwear"]},
        {"full_body_framing": "pass", "garment_coverage": "pass",
         "footwear_visible": True, "footwear_accuracy": "pass"},
        {"pose_adherence": "fail", "issues": ["Bag is held on the opposite side."]},
    ]
    reviewed = tryon_quality.review_tryon_outfit(image, image, [image], full_pose, pose_reference=pose_photo)
    assert reviewed["status"] == "pose_mismatch"
    assert reviewed["missing"] == []
    assert reviewed["issues"] == ["Bag is held on the opposite side."]
    vision.side_effect = None
    vision.return_value["full_body_framing"] = "pass"
    assert tryon_quality.review_tryon_outfit(
        image, image, [image], full_pose, pose_reference=pose_photo, reference_head_to_floor=True,
    )["status"] == "accepted"
    vision.return_value.update(footwear_visible=False, footwear_accuracy="not_applicable")
    vision.side_effect = [{**vision.return_value, "pose_adherence": "pass"}, {"footwear_visible": True}]
    assert tryon_quality.review_tryon_outfit(
        image, image, [image], full_length, pose="Hands down",
    )["unexpected"] == ["Unselected footwear"]


def test_analysis_reuses_identical_products_but_not_avatar(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "tryon-cache-test")
    product = {"_style_context": "casual", "role": "top", "title": "Polo"}
    garment_analysis = Mock(return_value=product)
    avatar_analysis = Mock(return_value={"avatar_summary": "Original user"})
    monkeypatch.setattr(stylist, "_analyze_garment_single", garment_analysis)
    monkeypatch.setattr(stylist, "_analyze_avatar_single", avatar_analysis)
    monkeypatch.setattr(stylist, "_garment_cache", stylist.OrderedDict())
    monkeypatch.setattr(stylist, "_call_openai_json", Mock(return_value={"combinations": []}))
    original = Image.new("RGB", (64, 80))
    uploads = [{"index": 0, "image": original}, {"index": 1, "image": original.copy()}]
    result = stylist.analyze_wardrobe_and_plan_tryon(original, uploads, max_combinations=1)
    stylist.analyze_wardrobe_and_plan_tryon(Image.new("RGB", (64, 80), "white"), uploads[:1])
    assert garment_analysis.call_count == 1
    assert avatar_analysis.call_count == 2
    assert [item["garment_index"] for item in result["garments"]] == [0, 1]


def test_production_multipart_contract_and_headers(engine, monkeypatch):
    from app.api import virtual_tryon as route
    from app.main import app

    async def read(upload, expected="product"):
        return await upload.read()

    monkeypatch.setattr(route, "validate_and_read_image", read)
    response = TestClient(app).post("/api/virtual-tryon", files=[
        ("avatar", ("avatar.png", photo((100, 50, 20)), "image/png")),
        ("outerwears", ("blazer.png", garment("blazer")["bytes"], "image/png")),
        ("bottoms", ("trousers.png", garment("trousers")["bytes"], "image/png")),
    ], data={"quality": "auto", "max_combinations": "1", "include_base64": "false", "seed": "23"})
    assert response.status_code == 200
    result = response.json()
    assert set(result) == set(route.VirtualTryOnResponse.model_fields)
    assert result["image_url"] == result["output_png_url"]
    assert response.headers["X-Job-Id"] == result["job_id"]
    assert response.headers["X-Total-Combinations"] == "1"
    assert response.headers["X-Execution-Time-Ms"]
    look = result["combinations"][0]
    assert look["selected_garment_indices"] == [0, 1]
    assert all(set(item) == {"role", "index", "label", "details", "body_placement", "is_complementary"}
               for item in look["garment_details"])

    files = [
        ("avatar", ("avatar.png", photo((100, 50, 20)), "image/png")),
        ("tops", ("shirt.png", garment("shirt")["bytes"], "image/png")),
        ("tops", ("polo.png", garment("polo", 1)["bytes"], "image/png")),
    ]
    default = TestClient(app).post("/api/virtual-tryon", files=files)
    explicit = TestClient(app).post("/api/virtual-tryon", files=files, data={"max_combinations": "2"})
    assert default.status_code == explicit.status_code == 200
    assert default.json()["total_combinations"] == 1
    assert explicit.json()["total_combinations"] == 1


def test_duplicate_tryon_requests_share_one_provider_job(engine, monkeypatch):
    from app.api import virtual_tryon as route
    from app.main import app

    async def read(upload, expected="product"):
        return await upload.read()

    monkeypatch.setattr(route, "validate_and_read_image", read)
    headers = {"Idempotency-Key": "tryon-duplicate-regression"}
    files = [
        ("avatar", ("avatar.png", photo((100, 50, 20)), "image/png")),
        ("tops", ("shirt.png", garment("shirt")["bytes"], "image/png")),
        ("tops", ("polo.png", garment("polo", 1)["bytes"], "image/png")),
    ]

    async def send_requests():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            async def submit(occasion="smart_casual"):
                return await client.post("/api/virtual-tryon", files=files, headers=headers,
                                         data={"max_combinations": "4", "occasion": occasion, "include_base64": "false"})

            first, duplicate = await asyncio.gather(submit(), submit())
            replay = await submit()
            conflict = await submit("formal")
            return first, duplicate, replay, conflict

    first, duplicate, replay, conflict = asyncio.run(send_requests())
    assert first.status_code == duplicate.status_code == replay.status_code == 200
    assert first.json() == duplicate.json() == replay.json()
    assert first.json()["total_combinations"] == 1
    assert conflict.status_code == 409
    assert engine.call_count == 1
    assert engine.call_args.kwargs["idempotency_key"]



def test_flask_dashboard_uses_private_job_output_and_live_progress(engine, monkeypatch):
    pytest.importorskip("flask")
    from scripts.tryon_dashboard import create_app
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    def planned(*args, pose_diagnostics, **kwargs):
        pose_diagnostics["reference_cues"] = "A balanced quarter turn."
        return {"direction": "A balanced quarter turn.", "source": "ai_outfit_pose"}

    pose_planner = Mock(side_effect=planned)
    monkeypatch.setattr(pipeline, "plan_outfit_pose", pose_planner)

    def mock_render(**kwargs):
        kwargs["on_native_image"](Image.new("RGB", (200, 360)))
        return engine.return_value

    engine.side_effect = mock_render
    app = create_app()
    client = app.test_client()
    headers = {"X-Try-On-Token": app.config["DASHBOARD_ACCESS_TOKEN"]}
    assert client.get("/").status_code == 200
    assert client.get("/", environ_base={"REMOTE_ADDR": "192.0.2.4"}).status_code == 403
    assert client.post("/local/run").status_code == 403
    run = client.post("/local/run", headers=headers, data={
        "avatar": (BytesIO(photo((110, 56, 25))), "original.png"),
        "garments": (BytesIO(garment("Polo")["bytes"]), "polo.png"),
        "pose_reference": (BytesIO(photo((25, 50, 110), (75, 120))), "pose.png"),
        "variant": "2",
    })
    assert run.status_code == 202
    url = "/local/jobs/" + run.json["job_id"]
    deadline = monotonic() + 5
    while monotonic() < deadline:
        status = client.get(url, headers=headers).json
        if status["done"]:
            break
        sleep(0.02)
    assert status["stage"] == "Complete"
    assert status["metrics"]["provider_credits"] == 3
    assert pose_planner.call_args.kwargs["pose_reference"].size == (75, 120)
    assert any(image.size == (75, 120) for image in engine.call_args.kwargs["reference_image"])
    assert any(event["stage"] == "Image reviewed" for event in status["events"])
    assert client.get(url + "/image", headers=headers).data.startswith(b"\x89PNG")
    native = client.get(url + "/image?version=native", headers=headers)
    assert status["has_native_image"] and Image.open(BytesIO(native.data)).size == (200, 360)
    assert app.test_client().get(url, headers=headers).status_code == 404
    assert not list(Path(pipeline.OUTPUT_DIR).glob("*.png"))
