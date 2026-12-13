from io import BytesIO
from pathlib import Path
from time import monotonic, sleep
from unittest.mock import Mock

from fastapi.testclient import TestClient
from PIL import Image
import pytest

from app.core.ai_generation import tryon_stylist as stylist
from app.core.ai_generation.flux1_client import fit_full_body_frame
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


def test_pose_library_is_broad_and_maps_have_no_person_palette():
    assert 50 <= len(POSE_REFERENCES) <= 100
    assert len({study["family"] for study in POSE_REFERENCES.values()}) >= 15
    diagram = neutral_pose_map(POSE_REFERENCES["walk_defined_original"]["geometry"], (240, 320))
    assert {color for _, color in diagram.getcolors()} == {(255, 255, 255), (32, 32, 32)}


@pytest.fixture
def engine(monkeypatch, tmp_path):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("TRYON_QUALITY_RETRIES", "0")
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


def test_conflicting_items_are_alternatives(engine):
    names = ["Dress", "Kurti", "Palazzo", "Dupatta"]
    output = pipeline.process_virtual_tryon_pipeline(
        photo((62, 28, 11)), [garment(name, index) for index, name in enumerate(names)], max_combinations=2,
    )
    sets = {frozenset(look["selected_garment_indices"]) for look in output["combinations"]}
    assert sets == {frozenset({1, 2, 3}), frozenset({0, 3})}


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


def test_targeted_correction_and_reject_unverified_face(engine, monkeypatch, tmp_path):
    monkeypatch.setenv("TRYON_QUALITY_RETRIES", "1")
    pipeline.review_tryon_outfit.side_effect = [
        {"status": "outfit_mismatch", "missing": ["blue blazer"], "unexpected": ["gray hoodie"], "issues": []},
        {"status": "accepted"},
    ]
    pipeline.process_virtual_tryon_pipeline(photo((120, 80, 50)), [garment("Blue blazer")], pose_variant=1)
    assert engine.call_count == 2
    assert "Correction from candidate review:" in engine.call_args.kwargs["prompt"]
    assert "Restore missing items: blue blazer. Remove unexpected items: gray hoodie." in engine.call_args.kwargs["prompt"]
    assert len(list(tmp_path.glob("*.png"))) == 1
    engine.reset_mock()
    pipeline.review_tryon_outfit.reset_mock()
    pipeline.review_tryon_face.return_value = "review_unavailable"
    with pytest.raises(RuntimeError, match="could not verify the faces"):
        pipeline.process_virtual_tryon_pipeline(photo((120, 80, 50)), [garment("Blue blazer")])
    assert engine.call_count == 1
    pipeline.review_tryon_outfit.assert_not_called()
    assert len(list(tmp_path.glob("*.png"))) == 1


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
    vision.return_value.pop("pose_adherence")
    assert tryon_quality.review_tryon_outfit(image, image, [image], outfit, pose="Hands down")["status"] == "review_unavailable"
    trousers = {"role": "bottom", "title": "Trousers", "garment_index": 0}
    full_length = tryon_quality.plan_outfit({"garments": [trousers]}, [trousers], [])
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
    assert explicit.json()["total_combinations"] == 2


def test_flask_dashboard_uses_private_job_output_and_live_progress(engine, monkeypatch):
    pytest.importorskip("flask")
    from scripts.tryon_dashboard import create_app
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    pose_planner = Mock(return_value={"direction": "A balanced quarter turn.", "source": "ai_outfit_pose"})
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
    assert all(image.size != (75, 120) for image in engine.call_args.kwargs["reference_image"])
    assert any(event["stage"] == "Image reviewed" for event in status["events"])
    assert client.get(url + "/image", headers=headers).data.startswith(b"\x89PNG")
    native = client.get(url + "/image?version=native", headers=headers)
    assert status["has_native_image"] and Image.open(BytesIO(native.data)).size == (200, 360)
    assert app.test_client().get(url, headers=headers).status_code == 404
    assert not list(Path(pipeline.OUTPUT_DIR).glob("*.png"))
