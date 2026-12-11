from __future__ import annotations

import asyncio
import base64
from io import BytesIO
import json
from pathlib import Path
from random import Random
from threading import Barrier
from unittest.mock import Mock, patch

import httpx
from fastapi.testclient import TestClient
import pytest
from PIL import Image

from app.core.ai_generation import qwen_client
from app.core.pipeline import studio_pipeline


def png(image: Image.Image) -> bytes:
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.mark.parametrize("require_native_size", [False, True])
def test_flux1_retry_keeps_generation_key_and_download_omits_auth(monkeypatch, require_native_size):
    from app.core.ai_generation import flux1_client

    reference = Image.new("RGB", (64, 96), (110, 100, 90))
    body = png(reference)
    provider_png = png(reference.resize((96, 144)))
    submissions = []
    downloads = []

    def handle(request):
        if request.method == "POST":
            submissions.append((request.headers["Idempotency-Key"], request.content))
            assert request.headers["Authorization"] == "Bearer test-key"
            if len(submissions) == 1:
                return httpx.Response(503, request=request)
            return httpx.Response(202, json={"id": "gen_test", "status": "queued"}, request=request)
        if request.url.host == "flux1.ai":
            assert request.headers["Authorization"] == "Bearer test-key"
            return httpx.Response(200, json={
                "status": "succeeded",
                "credits": 3,
                "output": {"images": [{"url": "https://r2.flux1.ai/ring.png"}]},
            }, request=request)
        assert request.url.host == "r2.flux1.ai"
        assert "Authorization" not in request.headers
        downloads.append(request.url)
        if len(downloads) == 1:
            return httpx.Response(503, request=request)
        return httpx.Response(200, content=provider_png, request=request)

    client = httpx.Client(transport=httpx.MockTransport(handle))
    monkeypatch.setenv("FLUX1_API_KEY", "test-key")
    monkeypatch.setattr(flux1_client.httpx, "Client", lambda **_: client)
    monkeypatch.setattr(flux1_client.time, "sleep", lambda _: None)
    options = dict(
        reference_image=reference, prompt="Edit <image1>.", width=64, height=96, negative_prompt="extra engraving"
    )
    if require_native_size:
        with pytest.raises(RuntimeError, match="returned 96x144 instead of 64x96"):
            flux1_client.generate_image_via_flux1(**options, require_native_size=True)
    else:
        image, metadata = flux1_client.generate_image_via_flux1(**options)
        assert image.size == (64, 96)
        assert image.tobytes() == reference.tobytes()
        assert metadata["credits"] == 3

    assert len(submissions) == 2
    assert submissions[0] == submissions[1]
    assert len(downloads) == 2
    assert downloads[0] == downloads[1]
    payload = json.loads(submissions[0][1])
    assert (payload["model"], payload["aspect_ratio"], payload["resolution"]) == ("seedream-5-0-flash", "2:3", "1K")
    assert "reference image 1" in payload["prompt"]
    assert "extra engraving" in payload["prompt"]
    assert base64.b64decode(payload["images"][0].split(",", 1)[1]) == body


@pytest.mark.parametrize("reject_size", [False, True])
def test_flux1_bounds_combined_tryon_upload_before_submitting(monkeypatch, reject_size):
    from app.core.ai_generation import flux1_client

    random = Random(42)
    sizes = [(1536, 1536), (1024, 1536)]
    references = [Image.frombytes("RGB", (w, h), random.randbytes(w * h * 3)) for w, h in sizes]
    assert sum(len(base64.b64encode(png(photo))) for photo in references) > 4_000_000
    output = png(Image.new("RGB", (2048, 2048)))
    submissions = []

    def handle(request):
        if request.method == "POST":
            submissions.append(request)
            assert request.headers["Content-Type"] == "application/json"
            assert len(request.content) <= 4_000_000
            payload = json.loads(request.content)
            assert payload["resolution"] == "2K"
            assert len(payload["images"]) == len(references)
            for uri, (w, h) in zip(payload["images"], sizes):
                prefix, encoded = uri.split(",", 1)
                assert prefix == "data:image/jpeg;base64"
                with Image.open(BytesIO(base64.b64decode(encoded))) as reference:
                    assert abs(reference.width - reference.height * w / h) <= 1
            if reject_size:
                return httpx.Response(413, text="Payload Too Large")
            return httpx.Response(202, json={
                "id": "gen_try_on",
                "status": "succeeded",
                "output": {"images": [{"url": "https://r2.flux1.ai/look.png"}]},
            })
        assert request.url.host == "r2.flux1.ai"
        return httpx.Response(200, content=output)

    client = httpx.Client(transport=httpx.MockTransport(handle))
    monkeypatch.setenv("FLUX1_API_KEY", "test-key")
    monkeypatch.setattr(flux1_client.httpx, "Client", lambda **_: client)
    options = dict(reference_image=references, prompt="Fit reference image 2 onto the person in reference image 1.")
    if reject_size:
        with pytest.raises(RuntimeError, match="combined reference photo size.*HTTP 413"):
            flux1_client.generate_image_via_flux1(**options)
    else:
        image, _ = flux1_client.generate_image_via_flux1(**options, require_native_size=True)
        assert image.size == (2048, 2048)
    assert len(submissions) == 1


@pytest.mark.parametrize(("upload_mode", "inventory_shape", "extra_ring", "batch"), [
    ("source_angles", "matching_set", False, False),
    ("catalog_stand", "separate", False, False),
    ("source_angles", "separate", False, True),
    ("catalog_stand", "matching_set", True, False),
    ("source_angles", "split_pair", False, False),
])
def test_jewelry_endpoint_generates_one_image_per_product(
    monkeypatch, tmp_path, upload_mode, inventory_shape, extra_ring, batch,
):
    from app.main import app

    reference = Image.new("RGB", (1300, 1000), (171, 117, 68))
    output = Image.new("RGB", (2048, 2048), (240, 238, 233))
    generation = Mock(return_value=output)
    ring_product = {"category": "ring", "recognized_label": "Ring", "item_count": 1,
                    "source_angle": "Front", "box_2d": [700, 800, 950, 950]}
    necklace = {
        "category": "necklace", "recognized_label": "Beaded necklace", "item_count": 1,
        "visible_piece_types": ["necklace"], "box_2d": [400, 200, 800, 750],
        "source_angle": "Necklace from the front", "jewelry_description": "Ivory pearl fringe",
        "visible_design_details": ["Single teardrop below the center square link"],
    }
    earrings = {
        "category": "earrings", "recognized_label": "Earring pair", "item_count": 2,
        "visible_piece_types": ["earrings"], "box_2d": [100, 100, 300, 850],
        "source_angle": "Earrings from the front", "piece_descriptor": "both visible matching earrings",
    }
    if inventory_shape == "split_pair":
        earrings["visible_piece_types"] = ["stud", "drop"]
    jewelry_set = {
        **necklace, "category": "jewelry_set", "recognized_label": "Matching necklace and earrings",
        "item_count": 3, "visible_piece_types": ["necklace", "earrings"], "box_2d": [100, 100, 800, 850],
        "piece_descriptor": "the necklace and both matching earrings",
    }
    products = [earrings, necklace]
    if inventory_shape == "matching_set":
        initial_products = [jewelry_set]
    elif inventory_shape == "split_pair":
        initial_products = [
            {**earrings, "recognized_label": "Left earring", "item_count": 1},
            {**earrings, "recognized_label": "Right earring", "item_count": 1},
            necklace,
        ]
    else:
        initial_products = products.copy()
    if extra_ring:
        products.append(ring_product)
        initial_products.append(ring_product)
    inventory = {
        "subject": "jewelry",
        "face_visible": True,
        "excluded_subject": False,
        "confidence": 0.98,
        "product_evidence": "Beaded necklace and two earrings",
        "jewelry_item": {
            "category": "jewelry",
            "stand_type": "none",
            "item_count": 3 + extra_ring,
            "products": initial_products,
        },
    }
    ring = {**inventory, "jewelry_item": ring_product}
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setattr(studio_pipeline, "render_jewelry_cutout", generation)
    monkeypatch.setattr(studio_pipeline, "OUTPUT_DIR", tmp_path)
    inventories = [inventory]
    if inventory_shape != "separate":
        inventories.append({"jewelry_item": {"products": products}})
    if batch:
        inventories.append(ring)
    inventories.extend({"status": "match"} for _ in range(len(products) + batch))
    filenames = ["set.png", "ring.png"] if batch else ["set.png"]
    with patch("app.core.image_processing.content_validation.httpx.Client") as vision:
        post = vision.return_value.__enter__.return_value.post
        post.return_value.json.side_effect = [
            {"choices": [{"message": {"content": json.dumps(result)}}]} for result in inventories
        ]
        form = {"upload_mode": upload_mode, "generation_mode": "cutout"}
        if inventory_shape != "separate" and not extra_ring:
            form["item_count_override"] = "3"
        response = TestClient(app).post(
            "/api/generate-jewelry", data=form,
            files=[("files", (name, png(reference), "image/png")) for name in filenames],
        )

    assert response.status_code == 200
    assert post.call_count == len(inventories)
    assert post.call_args.args[0].endswith("/chat/completions")
    output_count = len(products) + batch
    assert generation.call_count == output_count
    for call in generation.call_args_list:
        source, bounds = call.args
        assert source.size == reference.size
        assert bounds is not None
    necklace_index = 1
    payload = response.json()
    assert payload["total_garments"] == output_count
    items = payload["garments"]
    expected_products = products + ([ring_product] if batch else [])
    assert [item["category"] for item in items] == [product["category"] for product in expected_products]
    assert [item["source_upload_index"] for item in items] == [0] * len(products) + ([1] if batch else [])
    assert len({item["garment_id"] for item in items}) == output_count
    assert len({item["output_png_url"] for item in items}) == output_count
    assert [item["detected_item_count"] for item in items] == [product["item_count"] for product in expected_products]
    assert items[0]["engine"] == "Original Photo (Jewelry Cutout)"
    assert all(item["validation_metrics"] == {"jewelry_fidelity_review": "match"} for item in items)
    assert all("stand_type" not in item for item in items)
    assert items[necklace_index]["source_angle"] == "Necklace from the front"
    for output_path in tmp_path.iterdir():
        with Image.open(output_path) as saved:
            assert saved.size == output.size


@pytest.mark.parametrize(("form", "second_product_count", "status"), [
    ({"response_format": "image_direct"}, 1, 400),
    ({"item_count_override": "3"}, 1, 422),
    ({}, 0, 422),
])
def test_jewelry_rejects_unusable_multi_piece_request_before_generation(monkeypatch, form, second_product_count, status):
    from app.core.image_processing import content_validation
    from app.main import app

    vision = Mock(return_value={"jewelry_item": {
        "category": "ring", "item_count": 2, "products": [
            {"category": "ring", "recognized_label": "Ring one", "item_count": 1, "box_2d": [100, 100, 400, 400]},
            {"category": "ring", "recognized_label": "Ring two", "item_count": second_product_count,
             "box_2d": [500, 500, 800, 800]},
        ],
    }})
    generation = Mock()
    monkeypatch.setattr(content_validation, "validate_image_subject", vision)
    monkeypatch.setattr(studio_pipeline, "render_jewelry_cutout", generation)
    response = TestClient(app).post(
        "/api/generate-jewelry", data={**form, "generation_mode": "cutout"},
        files={"file": ("rings.png", png(Image.new("RGB", (128, 128))), "image/png")},
    )
    assert response.status_code == status
    generation.assert_not_called()


def test_bridal_portrait_recovers_missing_product_groups_and_allows_an_obscured_count(monkeypatch, tmp_path):
    from app.core.ai_generation import prompt_generator
    from app.core.image_processing import content_validation
    from app.main import app

    validate = Mock(return_value={"jewelry_item": {
        "category": "jewelry_set", "item_count": 8, "visible_piece_types": ["necklace", "bangle"],
    }})
    recover = Mock(return_value={"jewelry_item": {"products": [
        {"category": "necklace", "recognized_label": "Bridal choker", "item_count": 1,
         "source_position": "high at the collarbone", "box_2d": [200, 300, 450, 700]},
        {"category": "bangle", "recognized_label": "Bridal bangle stack", "item_count": None,
         "source_position": "on the image-left wrist", "box_2d": [500, 100, 900, 250]},
    ]}})
    generate = Mock(return_value=Image.new("RGB", (2048, 2048)))
    monkeypatch.setattr(content_validation, "validate_image_subject", validate)
    monkeypatch.setattr(prompt_generator, "_jewelry_vision", recover)
    monkeypatch.setattr(studio_pipeline, "review_jewelry_fidelity", Mock())
    monkeypatch.setattr(studio_pipeline, "render_jewelry_cutout", generate)
    monkeypatch.setattr(studio_pipeline, "OUTPUT_DIR", tmp_path)

    files = {"file": ("bridal.png", png(Image.new("RGB", (128, 128))), "image/png")}
    client = TestClient(app)
    response = client.post("/api/generate-jewelry", files=files, data={"generation_mode": "cutout"})
    assert response.status_code == 200, response.text
    assert '"products": [' in validate.call_args.kwargs["prompt_instruction"]
    assert "jewelry_item.products array" in recover.call_args.args[1]
    items = response.json()["garments"]
    assert [item["category"] for item in items] == ["necklace", "bangle"]
    assert "detected_item_count" not in items[1]
    assert generate.call_args.args[1] is not None

    generate.reset_mock()
    response = client.post("/api/generate-jewelry", files=files, data={"item_count_override": 8, "generation_mode": "cutout"})
    assert response.status_code == 422
    assert "some jewelry pieces are obscured" in response.json()["detail"]
    generate.assert_not_called()


@pytest.mark.parametrize("recovered", ["still_mixed", "missing_earrings"])
def test_jewelry_api_rejects_incomplete_separation_before_generation(monkeypatch, recovered):
    from app.core.ai_generation import prompt_generator
    from app.core.image_processing import content_validation
    from app.main import app

    mixed = {"category": "jewelry_set", "visible_piece_types": ["necklace", "earrings"], "item_count": 3}
    necklace = {"category": "necklace", "recognized_label": "Necklace", "item_count": 1}
    monkeypatch.setattr(content_validation, "validate_image_subject", Mock(return_value={
        "jewelry_item": {"products": [mixed]},
    }))
    monkeypatch.setattr(prompt_generator, "_jewelry_vision", Mock(return_value={
        "jewelry_item": {"products": [mixed if recovered == "still_mixed" else necklace]},
    }))
    generate = Mock()
    monkeypatch.setattr(studio_pipeline, "render_jewelry_cutout", generate)

    response = TestClient(app).post("/api/generate-jewelry", data={"generation_mode": "cutout"}, files={
        "file": ("set.png", png(Image.new("RGB", (256, 256))), "image/png"),
    })

    assert response.status_code == 422
    assert "separate all visible jewelry products" in response.json()["detail"]
    generate.assert_not_called()


@pytest.mark.parametrize("upload_mode", [None, "separate_products", "source_angles"])
def test_source_angles_keep_each_upload_separate_and_preserve_its_view(monkeypatch, tmp_path, upload_mode):
    from app.main import app

    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setattr(studio_pipeline, "OUTPUT_DIR", tmp_path)
    original_angles = ["Right shoulder with star engraving", "Straight through the inner band"]
    inventories = [
        {
            "subject": "jewelry", "face_visible": False, "excluded_subject": False, "confidence": 0.99,
            "product_evidence": "Silver-tone ring",
            "jewelry_item": {"category": "ring", "item_count": 1, "source_angle": angle, "box_2d": [200, 250, 800, 750]},
        }
        for angle in original_angles
    ]
    generate = Mock(return_value=Image.new("RGB", (2048, 2048)))
    monkeypatch.setattr(studio_pipeline, "render_jewelry_cutout", generate)
    with patch("app.core.image_processing.content_validation.httpx.Client") as vision:
        post = vision.return_value.__enter__.return_value.post
        post.return_value.json.side_effect = [
            {"choices": [{"message": {"content": json.dumps(inventory)}}]} for inventory in inventories
        ] + [{"choices": [{"message": {"content": '{"status":"match"}'}}]}] * len(inventories)
        response = TestClient(app).post(
            "/api/generate-jewelry", data={"generation_mode": "cutout", **({"upload_mode": upload_mode} if upload_mode else {})},
            files=[("files", (f"{i}.png", png(Image.new("RGB", (100, 140), (i, 200, 240))), "image/png")) for i in range(2)],
        )

    assert response.status_code == 200
    assert generate.call_count == 2
    for index, call in enumerate(generate.call_args_list):
        source, bounds = call.args
        assert bounds == (25, 28, 75, 112)
        assert source.getpixel((0, 0)) == (index, 200, 240)
    items = response.json()["garments"]
    assert [item["source_angle"] for item in items] == original_angles
    assert all(item["presentation_mode"] == "white_background" and "angle_gallery" not in item for item in items)
    assert all("stand_type" not in item for item in items)


def test_jewelry_inventory_describes_white_background_regardless_of_styling():
    from app.core.ai_generation.prompt_generator import _build_final_jewelry_prompt

    prompt = _build_final_jewelry_prompt({"category": "necklace"}, "Add a velvet bust.")
    assert "pure white background" in prompt
    assert "Exclude hands, existing stands" in prompt
    assert "Add a velvet bust" not in prompt


def test_same_product_views_generate_one_hero_and_keep_all_original_angles(monkeypatch, tmp_path):
    from app.core.ai_generation import prompt_generator
    from app.main import app

    colors = [(160 + index, 125, 80) for index in range(5)]
    originals = [Image.new("RGB", (100, 120), color) for color in colors]
    inventory = {
        "same_product": True,
        "hero_index": 4,
        "jewelry_item": {"category": "ring", "item_count": 1, "ring_construction": "Horizontal grooves and star engraving"},
        "views": [
            {"jewelry": True, "angle": angle, "details": angle, "box_2d": [200, 250, 800, 750]}
            for angle in ("Side engraving", "Inner band", "Back", "Opposite profile", "Stone face")
        ],
        "missing_views": ["Clasp close-up"],
    }
    vision = Mock(side_effect=[inventory, {"status": "match"}])
    generate = Mock(return_value=Image.new("RGB", (2048, 2048)))
    monkeypatch.setattr(prompt_generator, "_jewelry_vision", vision)
    monkeypatch.setattr(studio_pipeline, "render_jewelry_cutout", generate)
    monkeypatch.setattr(studio_pipeline, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr("app.api.studio_routes.OUTPUT_DIR", tmp_path)
    client = TestClient(app)
    response = client.post(
        "/api/generate-jewelry",
        headers={"Accept": "application/json"},
        data={"upload_mode": "same_product_views", "generation_mode": "cutout", "include_base64": "false"},
        files=[("files", (f"angle-{index}.png", png(photo), "image/png")) for index, photo in enumerate(originals)],
    )

    assert response.status_code == 200
    assert vision.call_count == 2
    assert len(vision.call_args_list[0].args[2:]) == 5
    generate.assert_called_once()
    source, bounds = generate.call_args.args
    assert source.getpixel((0, 0)) == colors[-1]
    assert bounds == (25, 24, 75, 96)
    assert vision.call_args.args[2].getpixel((0, 0)) == colors[-1]
    item, = response.json()["garments"]
    assert item["detected_item_count"] == 1
    assert item["views_analyzed"] == 5
    assert "stand_type" not in item
    assert item["suggested_angles"] == ["Clasp close-up"]
    hero = client.get(item["output_png_url"])
    assert hero.status_code == 200
    data_uri_prefix, encoded = item["output_png_base64"].split(",", 1)
    assert data_uri_prefix == "data:image/png;base64"
    with Image.open(BytesIO(hero.content)) as saved, Image.open(BytesIO(base64.b64decode(encoded))) as inline:
        assert inline.size == saved.size == (2048, 2048)
        assert inline.tobytes() == saved.tobytes()
    assert [angle["is_hero_reference"] for angle in item["angle_gallery"]] == [False] * 4 + [True]
    for index, angle in enumerate(item["angle_gallery"]):
        assert angle["upload_index"] == index
        original = client.get(angle["url"])
        assert original.status_code == 200
        assert original.headers["content-disposition"].startswith("inline")
        with Image.open(BytesIO(original.content)) as saved:
            assert saved.size == originals[index].size
            assert saved.tobytes() == originals[index].tobytes()


@pytest.mark.parametrize(("same_product", "second_is_jewelry"), [(False, True), (None, True), (True, False)])
def test_same_product_mode_rejects_unconfirmed_groups_before_generation(monkeypatch, same_product, second_is_jewelry):
    from app.core.ai_generation import prompt_generator
    from app.main import app

    monkeypatch.setattr(prompt_generator, "_jewelry_vision", Mock(return_value={
        "same_product": same_product,
        "views": [{"jewelry": True}, {"jewelry": second_is_jewelry}],
    }))
    generate = Mock()
    monkeypatch.setattr(studio_pipeline, "render_jewelry_cutout", generate)
    photo = png(Image.new("RGB", (64, 64)))
    response = TestClient(app).post(
        "/api/generate-jewelry", data={"upload_mode": "same_product_views", "generation_mode": "cutout"},
        files=[("files", ("view.png", photo, "image/png"))] * 2,
    )
    assert response.status_code == 422
    generate.assert_not_called()


def test_jewelry_upload_refines_missing_inventory(monkeypatch):
    from app.core.ai_generation import prompt_generator
    from app.core.image_processing import content_validation

    monkeypatch.setattr(content_validation, "validate_image_subject", Mock(return_value={
        "product_evidence": "A necklace with a pair of matching earrings",
    }))
    recognize = Mock(return_value={"jewelry_item": {
        "category": "jewelry_set",
        "visible_piece_types": ["necklace", "earrings"],
        "item_count": 3,
    }})
    monkeypatch.setattr(prompt_generator, "_jewelry_vision", recognize)
    plan = prompt_generator.analyze_jewelry_and_build_prompts(
        Image.new("RGB", (64, 64)), validate_upload=True,
    )
    recognize.assert_called_once()
    assert plan["category"] == "jewelry_set"
    assert "stand_type" not in plan
    assert plan["item_count"] == 3


def test_engagement_ring_inventory_preserves_split_band(monkeypatch):
    from app.core.ai_generation import prompt_generator

    construction = (
        "Two split arms create open gaps on either side of the four-prong head. "
        "One arm has accent stones and the other is polished plain metal."
    )
    vision = Mock(return_value={
        "jewelry_item": {
            "category": "engagement_ring",
            "item_count": 1,
            "visible_piece_types": ["ring"],
            "stand_type": "slotted_mount",
            "ring_construction": construction,
        }
    })
    monkeypatch.setattr(prompt_generator, "_jewelry_vision", vision)

    plan = prompt_generator.analyze_jewelry_and_build_prompts(Image.new("RGB", (64, 64)))

    assert "ring_construction" in vision.call_args.args[0]
    assert "stand_type" not in plan
    assert construction in plan["prompt"]


@pytest.mark.parametrize("category", ["kada", "wide_gold_kada", "bracelet"])
def test_rigid_bangle_inventory_keeps_visible_inner_pattern(monkeypatch, category):
    from app.core.ai_generation import prompt_generator

    construction = "Wide closed band with pierced inner engraving and red stones on the raised outer floral motifs."
    vision = Mock(return_value={
        "jewelry_item": {
            "category": category,
            "visible_piece_types": ["bangle"],
            "item_count": 1,
            "bangle_construction": construction,
            "stand_type": "none",
        }
    })
    monkeypatch.setattr(prompt_generator, "_jewelry_vision", vision)

    plan = prompt_generator.analyze_jewelry_and_build_prompts(Image.new("RGB", (64, 64)))

    assert "bangle_construction" in vision.call_args.args[0]
    assert "stand_type" not in plan
    assert construction in plan["prompt"]


def test_bangle_identified_from_validation_evidence_when_inventory_is_missing(monkeypatch):
    from app.core.ai_generation import prompt_generator
    from app.core.image_processing import content_validation

    monkeypatch.setattr(content_validation, "validate_image_subject", Mock(return_value={
        "product_evidence": "A wide rigid gold bangle with a pierced band",
    }))

    plan = prompt_generator.analyze_jewelry_and_build_prompts(
        Image.new("RGB", (64, 64)), validate_upload=True,
    )

    assert plan["category"] == "bangle"
    assert "stand_type" not in plan
    assert "pierced band" in plan["prompt"]


@pytest.mark.parametrize("runpod", [True, False])
def test_jewelry_worker_receives_lossless_detail_reference(monkeypatch, runpod):
    reference = Image.new("RGB", (1400, 1100), (142, 92, 57))
    url = "https://api.runpod.ai/v2/test" if runpod else "http://qwen.test:8001"
    monkeypatch.setattr(qwen_client, "is_gpu_worker_configured", lambda: (True, url))
    monkeypatch.setattr(qwen_client, "_ordered_urls_for_request", lambda: [url])
    if runpod:
        run = Mock(return_value={
            "image_base64": base64.b64encode(png(reference)).decode(),
            "metadata": {"reference_detail_preserved": True},
        })
        monkeypatch.setattr(qwen_client, "_call_runpod_endpoint", run)
    else:
        run = Mock(return_value=(reference, {"reference_detail_preserved": True}))
        monkeypatch.setattr(qwen_client, "_call_http_worker_generate", run)

    qwen_client.generate_garment_via_gpu(reference, "One jewelry set", preserve_reference=True)

    if runpod:
        data = run.call_args.args[1]
        assert data["preserve_reference"] is True
        encoded_reference = base64.b64decode(data["image_base64"])
    else:
        assert run.call_args.args[2]["preserve_reference"] == "true"
        encoded_reference = run.call_args.args[1]
        assert qwen_client._build_http_files_payload(encoded_reference)["image"][2] == "image/png"
    with Image.open(BytesIO(encoded_reference)) as sent:
        assert sent.format == "PNG"
        assert sent.size == reference.size
        assert sent.tobytes() == reference.tobytes()


def test_jewelry_rejects_empty_segmentation():
    from app.core.image_processing.jewelry_display import render_jewelry_cutout

    with pytest.raises(ValueError, match="No visible jewelry"):
        render_jewelry_cutout(Image.new("RGB", (100, 100), "white"), (25, 25, 75, 75))


def test_jewelry_segmentation_preserves_source_color_and_opening():
    from PIL import ImageDraw
    from app.core.image_processing.jewelry_display import render_jewelry_cutout

    source = Image.new("RGB", (140, 140), (45, 47, 49))
    draw = ImageDraw.Draw(source)
    draw.ellipse((32, 32, 108, 108), outline=(222, 164, 47), width=12)
    result = render_jewelry_cutout(source, (28, 28, 112, 112))
    assert result.size == (2048, 2048)
    assert result.getpixel((1024, 1024)) == (255, 255, 255)
    assert result.getpixel((1024, 310)) == (222, 164, 47)
    assert result.getpixel((0, 0)) == (255, 255, 255)


@pytest.mark.parametrize("file_name,products,expected", [
    ("1.jpeg", [
        {"category": "necklace", "recognized_label": "Gold necklace", "item_count": 1,
         "box_2d": [100, 200, 800, 600], "source_position": "center"},
        {"category": "earrings", "recognized_label": "Earring pair", "item_count": 2,
         "box_2d": [100, 100, 400, 400], "source_position": "top"},
    ], ["necklace", "earrings"]),
    ("WhatsApp Image 2026-12-03 at 4.33.50 PM.jpeg", [
        {"category": "ring", "recognized_label": "Silver ring", "item_count": 1,
         "box_2d": [200, 300, 800, 600], "source_position": "held in hand",
         "visibility_limits": "partially obscured by fingers"},
    ], ["ring"]),
])
def test_original_jewelry_jpegs_recover_inaccurate_boxes(monkeypatch, tmp_path, file_name, products, expected):
    from app.core.image_processing import content_validation
    from app.main import app

    monkeypatch.setattr(content_validation, "validate_image_subject", Mock(return_value={
        "jewelry_item": {"products": products},
    }))
    monkeypatch.setattr(studio_pipeline, "OUTPUT_DIR", tmp_path)
    review = Mock()
    monkeypatch.setattr(studio_pipeline, "review_jewelry_fidelity", review)
    paid_generation = Mock(side_effect=AssertionError("Jewelry must use original pixels"))
    monkeypatch.setattr(studio_pipeline, "generate_image_via_flux1", paid_generation)
    source = Path(__file__).resolve().parents[1] / "input" / "jwellery" / file_name
    response = TestClient(app).post("/api/generate-jewelry", data={"generation_mode": "cutout"}, files={
        "file": (file_name, source.read_bytes(), "image/jpeg"),
    })
    assert response.status_code == 200, response.text
    result = response.json()
    assert [item["category"] for item in result["garments"]] == expected
    assert result["diagnostics"]["flux1_credits"] == 0
    if "earrings" in expected:
        necklace_source, _, _ = review.call_args_list[0].args
        earrings_source, _, _ = review.call_args_list[1].args
        assert earrings_source.width < necklace_source.width // 2
        assert earrings_source.height < necklace_source.height // 2
    for item in result["garments"]:
        assert "stand_type" not in item
        with Image.open(tmp_path / Path(item["output_png_url"]).name) as output:
            assert output.size == (2048, 2048)
            assert output.getpixel((0, 0)) == (255, 255, 255)
            assert output.getextrema() != ((255, 255),) * 3
    paid_generation.assert_not_called()


def test_jewelry_batch_returns_verified_product_when_another_cannot_be_cut_out(monkeypatch, tmp_path):
    from app.core.image_processing import content_validation
    from app.core.image_processing.jewelry_display import JewelryCutoutError
    from app.main import app

    monkeypatch.setattr(content_validation, "validate_image_subject", Mock(return_value={
        "jewelry_item": {"products": [
            {"category": "necklace", "recognized_label": "Necklace", "item_count": 1,
             "box_2d": [450, 100, 900, 900]},
            {"category": "earrings", "recognized_label": "Earrings", "item_count": 2,
             "box_2d": [100, 300, 450, 700]},
        ]},
    }))
    cutout = Image.new("RGB", (2048, 2048), "white")
    monkeypatch.setattr(studio_pipeline, "render_jewelry_cutout", Mock(return_value=cutout))
    monkeypatch.setattr(studio_pipeline, "review_jewelry_fidelity", Mock(side_effect=[
        JewelryCutoutError("The necklace could not be isolated."), None,
    ]))
    monkeypatch.setattr(studio_pipeline, "OUTPUT_DIR", tmp_path)
    response = TestClient(app).post("/api/generate-jewelry", data={"generation_mode": "cutout"}, files={
        "file": ("set.png", png(Image.new("RGB", (100, 100))), "image/png"),
    })
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["status"] == "partial"
    assert [item["category"] for item in result["garments"]] == ["earrings"]
    assert result["diagnostics"]["cutout_failures"] == [{
        "source_upload_index": 0, "product": "Necklace", "message": "The necklace could not be isolated.",
    }]


@pytest.mark.parametrize("review_status", ["mismatch", "uncertain", "invalid"])
def test_jewelry_fidelity_failure_does_not_publish_png(monkeypatch, tmp_path, review_status):
    from app.core.ai_generation import prompt_generator

    source = Image.new("RGB", (720, 1280))
    candidate = Image.new("RGB", (2048, 2048))
    vision = Mock(return_value={"status": review_status})
    monkeypatch.setattr(prompt_generator, "_jewelry_vision", vision)
    monkeypatch.setattr(studio_pipeline, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(studio_pipeline, "render_jewelry_cutout", Mock(return_value=candidate))
    with pytest.raises((ValueError, RuntimeError), match="verification is unavailable|cutout review failed"):
        studio_pipeline.execute_jewelry_studio_pipeline(source, "ring", jewelry_plan={
            "category": "ring", "stand_type": "low_ivory_ring_box", "prompt": "Keep only the visible engraving.",
            "box_2d": [420, 420, 620, 650], "review_source_design": True,
        })
    assert vision.call_args.args[2] is source
    assert vision.call_args.args[3] is candidate
    assert len(vision.call_args.args) == 4
    assert not list(tmp_path.iterdir())


def test_transparent_jewelry_uses_original_pixels_without_generation(monkeypatch, tmp_path):
    from app.core.image_processing import content_validation
    from app.main import app

    cutout = Image.new("RGBA", (300, 450))
    cutout.paste((48, 92, 125, 255), (90, 100, 210, 330))
    monkeypatch.setattr(content_validation, "validate_image_subject", Mock(return_value={
        "jewelry_item": {"products": [{
            "category": "ring", "recognized_label": "Engraved ring", "item_count": 1,
        }]},
    }))
    review = Mock()
    monkeypatch.setattr(studio_pipeline, "review_jewelry_fidelity", review)
    generate = Mock()
    monkeypatch.setattr(studio_pipeline, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(studio_pipeline, "generate_image_via_flux1", generate)
    response = TestClient(app).post(
        "/api/generate-jewelry", data={"generation_mode": "cutout"},
        files={"file": ("ring.png", png(cutout), "image/png")},
    )
    assert response.status_code == 200, response.text
    assert response.json()["garments"][0]["engine"] == "Original Photo (Jewelry Cutout)"
    assert response.json()["garments"][0]["validation_metrics"] == {"jewelry_fidelity_review": "source_pixels"}
    generate.assert_not_called()
    review.assert_not_called()
    with Image.open(next(tmp_path.glob("*.png"))) as output:
        assert output.size == (2048, 2048)
        assert output.getpixel((1024, 1024)) == (48, 92, 125)


@pytest.mark.parametrize("local_mask_available", [True, False])
def test_jewelry_seedream_mode_posts_one_job_per_product(monkeypatch, tmp_path, local_mask_available):
    from app.core.ai_generation import flux1_client
    from app.core.image_processing import content_validation
    from app.core.image_processing.jewelry_display import JewelryCutoutError
    from app.main import app

    photo = Image.new("RGB", (100, 100), "gray")
    image = Image.new("RGB", (2048, 2048), "white")
    image.paste((171, 117, 20), (730, 730, 1300, 1300))
    seedream_png = png(image)
    submissions = []
    concurrent_submissions = Barrier(2)
    httpx_client = httpx.Client

    def provider(request):
        if request.method == "POST":
            assert str(request.url) == "https://flux1.ai/api/v1/generations"
            assert request.headers["Authorization"] == "Bearer test-key"
            payload = json.loads(request.content)
            index = 1 if "necklace bust" in payload["prompt"] else 2
            submissions.append((index, payload))
            concurrent_submissions.wait(timeout=5)
            job_id = f"gen_jewelry_{index}"
            return httpx.Response(200, json={
                "id": job_id, "status": "succeeded", "credits": 3,
                "output": {"images": [{"url": f"https://r2.flux1.ai/{job_id}.png"}]},
            })
        assert request.url.host == "r2.flux1.ai"
        return httpx.Response(200, content=seedream_png)

    monkeypatch.setenv("FLUX1_API_KEY", "test-key")
    monkeypatch.setenv("MAX_CONCURRENT_JOBS", "2")
    monkeypatch.setattr(flux1_client.httpx, "Client", lambda **kwargs: httpx_client(
        transport=httpx.MockTransport(provider), **kwargs,
    ))
    monkeypatch.setattr(content_validation, "validate_image_subject", Mock(return_value={
        "jewelry_item": {"products": [
            {"category": "necklace", "recognized_label": "Necklace", "item_count": 1,
             "box_2d": [400, 100, 900, 900], "visible_design_details": ["An amber stone at the pendant center"]},
            {"category": "earrings", "recognized_label": "Earrings", "item_count": 2,
             "box_2d": [100, 300, 350, 700], "visible_design_details": ["Blue beads below the hooks"]},
        ]},
    }))
    cutout = Mock(return_value=image) if local_mask_available else Mock(
        side_effect=JewelryCutoutError("The background could not be removed."),
    )
    monkeypatch.setattr(studio_pipeline, "render_jewelry_cutout", cutout)
    review = Mock()
    monkeypatch.setattr(studio_pipeline, "review_jewelry_fidelity", review)
    monkeypatch.setattr(studio_pipeline, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr("app.api.studio_routes.OUTPUT_DIR", tmp_path)

    with TestClient(app) as client:
        files = {"file": ("jewelry.png", png(photo), "image/png")}
        local = client.post("/api/generate-jewelry", data={"generation_mode": "cutout"}, files=files)
        assert local.status_code == (200 if local_mask_available else 422), local.text
        assert not submissions
        if local_mask_available:
            assert all("output_png_base64" not in item for item in local.json()["garments"])
        generated = client.post(
            "/api/generate-jewelry",
            headers={"Accept": "application/json"},
            data={
                "upload_mode": "source_angles", "generation_mode": "seedream", "jewelry_type": "auto",
                "response_format": "json", "include_base64": "false",
            },
            files=files,
        )
        assert generated.status_code == 200, generated.text
        assert generated.headers["content-type"] == "application/json"
        for item in generated.json()["garments"]:
            download = client.get(item["output_png_url"])
            assert download.status_code == 200
            data_uri_prefix, encoded = item["output_png_base64"].split(",", 1)
            assert data_uri_prefix == "data:image/png;base64"
            with Image.open(BytesIO(download.content)) as saved, Image.open(BytesIO(base64.b64decode(encoded))) as inline:
                assert inline.tobytes() == saved.tobytes() == image.tobytes()

    assert generated.status_code == 200, generated.text
    result = generated.json()
    assert [item["gpu_job_id"] for item in result["garments"]] == ["gen_jewelry_1", "gen_jewelry_2"]
    assert [item["stand_type"] for item in result["garments"]] == ["necklace_bust", "earring_t_bar"]
    assert all(item["engine"] == flux1_client.FLUX1_MODEL_LABEL for item in result["garments"])
    assert result["diagnostics"]["flux1_credits"] == 6
    assert len(submissions) == 2
    for index, payload in sorted(submissions):
        assert (payload["model"], payload["resolution"], payload["aspect_ratio"]) == (
            "seedream-5-0-flash", "2K", "1:1",
        )
        assert f"Keep exactly {index} visible pieces" in payload["prompt"]
        assert "gently straighten" in payload["prompt"]
        assert "asymmetries" in payload["prompt"]
        assert "#FFFFFF" in payload["prompt"]
        assert len(payload["images"]) == 1
        reference_png = base64.b64decode(payload["images"][0].split(",", 1)[1])
        with Image.open(BytesIO(reference_png)) as reference:
            assert reference.getpixel((0, 0)) == photo.getpixel((0, 0))
        assert payload["images"][0].startswith("data:image/jpeg")
    necklace, earrings = (payload for _, payload in sorted(submissions))
    assert "necklace bust" in necklace["prompt"]
    assert "T-bar" in earrings["prompt"]
    assert "An amber stone at the pendant center" in necklace["prompt"]
    assert "Blue beads below the hooks" not in necklace["prompt"]
    assert "Blue beads below the hooks" in earrings["prompt"]
    assert "An amber stone at the pendant center" not in earrings["prompt"]
    assert "Exclude these other products entirely: Earrings" in necklace["prompt"]
    assert "Exclude these other products entirely: Necklace" in earrings["prompt"]
    stand_checks = [call.kwargs["expected_stand"] for call in review.call_args_list if call.kwargs]
    assert any("velvet necklace bust" in stand and "pedestal base" in stand for stand in stand_checks)
    assert any("T-bar" in stand and "upright post" in stand and "weighted base" in stand for stand in stand_checks)
    assert "both ends of the crossbar down to the base" in earrings["prompt"]
    assert "clear space between them" in earrings["prompt"]
    assert "entire bust from the crown through the pedestal" in necklace["prompt"]
    assert "50 to 55 percent of the image width" in necklace["prompt"]
    assert "Scale the entire necklace uniformly" in necklace["prompt"]
    assert "filigree gaps, individual stone settings and bead groups" in necklace["prompt"]


@pytest.mark.parametrize(("category", "expected_stand"), [
    ("engraved_ring", "ring_display_block"),
    ("kada", "bangle_rim_cradle"),
    ("bracelet", "bracelet_bar"),
    ("payal", "anklet_display_bar"),
    ("nath", "nose_jewelry_pedestal"),
])
def test_seedream_assigns_a_stand_from_the_detected_category(category, expected_stand):
    from app.core.ai_generation.prompt_generator import jewelry_stand_for_product

    assert jewelry_stand_for_product({"category": category})[0] == expected_stand


@pytest.mark.parametrize(("category", "label", "stand"), [
    ("necklace", "Gold necklace", "necklace_bust"),
    ("ring", "Gold ring", "ring_display_block"),
    ("earrings", "Gold earrings", "earring_t_bar"),
])
def test_seedream_uses_original_photo_when_jewelry_cutout_review_fails(monkeypatch, tmp_path, category, label, stand):
    from app.core.image_processing.jewelry_display import JewelryCutoutError

    photo = Image.new("RGB", (320, 480), (185, 132, 110))
    finished = Image.new("RGB", (2048, 2048), "white")
    plan = {
        "category": category, "recognized_label": label, "item_count": 1,
        "box_2d": [95, 60, 900, 950], "source_position": "held in a hand",
    }
    monkeypatch.setattr(studio_pipeline, "_prepare_jewelry_cutout", Mock(
        side_effect=JewelryCutoutError("Could not isolate all visible jewelry on white."),
    ))
    generation = Mock(return_value=(finished, {"job_id": "gen_held_necklace", "credits": 3}))
    review = Mock()
    monkeypatch.setattr(studio_pipeline, "generate_image_via_flux1", generation)
    monkeypatch.setattr(studio_pipeline, "review_jewelry_fidelity", review)
    monkeypatch.setattr(studio_pipeline, "OUTPUT_DIR", tmp_path)

    with pytest.raises(JewelryCutoutError):
        studio_pipeline.execute_jewelry_studio_pipeline(photo, "cutout-only", jewelry_plan=plan)
    generation.assert_not_called()

    result = studio_pipeline.execute_jewelry_studio_pipeline(
        photo, "necklace-fallback", jewelry_plan=plan, use_seedream=True,
    )
    generation.assert_called_once()
    assert generation.call_args.kwargs["reference_image"] is photo
    if category == "necklace":
        assert "Remove the hand, fingers" in generation.call_args.kwargs["prompt"]
        assert "visible chain, pendant and fringe as one necklace" in generation.call_args.kwargs["prompt"]
    elif category == "ring":
        assert "selected ring is in normalized source bounds" in generation.call_args.kwargs["prompt"]
    else:
        assert "selected earrings are within normalized source bounds" in generation.call_args.kwargs["prompt"]
    assert result["diagnostics"]["reference_mode"] == "original_photo"
    assert result["garments"][0]["stand_type"] == stand
    assert result["garments"][0]["gpu_job_id"] == "gen_held_necklace"
    assert review.call_args.args[:2] == (photo, finished)
    assert review.call_args.kwargs["expected_stand"]


def test_jewelry_cutout_reports_the_observed_failure(monkeypatch):
    from app.core.ai_generation import prompt_generator
    from app.core.image_processing.jewelry_display import JewelryCutoutError

    photo = Image.new("RGB", (64, 64), "white")
    monkeypatch.setattr(prompt_generator, "_jewelry_vision", Mock(return_value={
        "status": "mismatch", "mismatch_reason": "The right earring's bottom drop is missing.",
    }))
    with pytest.raises(JewelryCutoutError, match="bottom drop is missing"):
        prompt_generator.review_jewelry_fidelity(photo, photo, {"category": "earrings"})


@pytest.mark.parametrize(("category", "failed_check", "companions"), [
    ("necklace", "source_pattern_matches", []),
    ("earrings", "stand_fully_visible", ["matching necklace"]),
])
def test_seedream_review_failure_returns_cutout_to_json_client(monkeypatch, tmp_path, category, failed_check, companions):
    from app.api import studio_routes
    from app.core.ai_generation import prompt_generator
    from app.main import app

    photo = Image.new("RGB", (100, 100), "gray")
    rejected = Image.new("RGB", (2048, 2048), "red")
    cutout = Image.new("RGB", (2048, 2048), "white")
    cutout.paste("gold", (900, 550, 1150, 1400))
    plan = {
        "category": category, "item_count": 2 if category == "earrings" else 1,
        "box_2d": [200, 200, 800, 800], "companion_products": companions, "isolate_product": bool(companions),
    }
    stand_review = {
        "status": "match", "stand_fully_visible": True,
        "source_colors_match": True, "source_pattern_matches": True, "extra_jewelry": False,
    }
    stand_review[failed_check] = False
    cutout_review = {"status": "match"}
    vision = Mock(side_effect=[stand_review, cutout_review] if companions else [cutout_review, stand_review])
    provider = Mock(return_value=(rejected, {"job_id": "gen_rejected", "credits": 3}))
    render = Mock(return_value=cutout)
    monkeypatch.setattr(studio_routes, "is_flux1_configured", lambda: True)
    monkeypatch.setattr(studio_routes, "analyze_jewelry_and_build_prompts", Mock(return_value=plan))
    monkeypatch.setattr(studio_pipeline, "generate_image_via_flux1", provider)
    monkeypatch.setattr(studio_pipeline, "has_jewelry_cutout", lambda source: False)
    monkeypatch.setattr(studio_pipeline, "find_high_contrast_jewelry", Mock(return_value=None))
    monkeypatch.setattr(studio_pipeline, "render_jewelry_cutout", render)
    monkeypatch.setattr(prompt_generator, "_jewelry_vision", vision)
    monkeypatch.setattr(studio_pipeline, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(studio_routes, "OUTPUT_DIR", tmp_path)

    client = TestClient(app)
    response = client.post(
        "/api/generate-jewelry",
        headers={"Accept": "application/json"},
        data={"generation_mode": "seedream", "response_format": "json", "include_base64": "false"},
        files={"file": ("jewelry.png", png(photo), "image/png")},
    )

    assert response.status_code == 200, response.text
    assert response.headers["content-type"] == "application/json"
    payload = response.json()
    assert payload["diagnostics"]["seedream_job_id"] == "gen_rejected"
    assert payload["diagnostics"]["seedream_fallback_reason"]
    assert payload["diagnostics"]["flux1_credits"] == 3
    provider.assert_called_once()
    render.assert_called_once()
    item, = payload["garments"]
    assert item["presentation_mode"] == "white_background"
    assert "stand_type" not in item
    assert item["validation_metrics"]["jewelry_fidelity_review"] == "match"
    download = client.get(item["output_png_url"])
    assert download.status_code == 200
    prefix, encoded = item["output_png_base64"].split(",", 1)
    assert prefix == "data:image/png;base64"
    with Image.open(BytesIO(download.content)) as saved, Image.open(BytesIO(base64.b64decode(encoded))) as inline:
        assert saved.tobytes() == inline.tobytes() == cutout.tobytes()


def test_seedream_stand_only_output_is_rejected(monkeypatch, tmp_path):
    from app.core.ai_generation import prompt_generator

    source = Image.new("RGBA", (120, 120))
    source.paste((189, 139, 62, 255), (45, 32, 74, 86))
    empty_stand = Image.new("RGB", (2048, 2048), "white")
    provider = Mock(return_value=(empty_stand, {"job_id": "gen_stand", "credits": 3}))
    vision = Mock(return_value={"status": "mismatch", "stand_fully_visible": True})
    monkeypatch.setattr(studio_pipeline, "generate_image_via_flux1", provider)
    monkeypatch.setattr(prompt_generator, "_jewelry_vision", vision)
    monkeypatch.setattr(studio_pipeline, "OUTPUT_DIR", tmp_path)

    with pytest.raises(studio_pipeline.JewelrySeedreamError, match="assigned stand"):
        studio_pipeline.execute_jewelry_studio_pipeline(
            source, "stand-only", jewelry_plan={"category": "ring", "item_count": 1}, use_seedream=True,
        )
    assert "A stand alone" in vision.call_args_list[0].args[0]
    provider.assert_called_once()
    assert not list(tmp_path.iterdir())


def test_stand_review_rejects_necklace_render_with_companion_earrings(monkeypatch):
    from app.core.ai_generation import prompt_generator
    from app.core.image_processing.jewelry_display import JewelryCutoutError

    vision = Mock(return_value={"status": "match", "extra_jewelry": True, "stand_fully_visible": True,
                                "source_colors_match": True, "source_pattern_matches": True})
    monkeypatch.setattr(prompt_generator, "_jewelry_vision", vision)
    photo = Image.new("RGB", (100, 100))
    with pytest.raises(JewelryCutoutError):
        prompt_generator.review_jewelry_fidelity(
            photo, photo, {"category": "necklace", "recognized_label": "Necklace with attached pendant",
                           "companion_products": ["matching jhumkas"]},
            expected_stand="an upright matte ivory necklace bust",
        )
    assert "matching jhumkas" in vision.call_args.args[1]
    assert "extra_jewelry" in vision.call_args.args[0]
    assert "Allow uniform enlargement" in vision.call_args.args[0]
    assert "number and placement of bead or drop groups" in vision.call_args.args[0]


@pytest.mark.parametrize("stand_fully_visible", [False, True])
def test_stand_review_requires_complete_earring_holder(monkeypatch, stand_fully_visible):
    from app.core.ai_generation import prompt_generator
    from app.core.image_processing.jewelry_display import JewelryCutoutError

    vision = Mock(return_value={"status": "match", "stand_fully_visible": stand_fully_visible,
                                "source_colors_match": True, "source_pattern_matches": True})
    monkeypatch.setattr(prompt_generator, "_jewelry_vision", vision)
    photo = Image.new("RGB", (100, 100))
    plan = {"category": "earrings", "item_count": 2}
    _, stand = prompt_generator.jewelry_stand_for_product(plan)

    if stand_fully_visible:
        prompt_generator.review_jewelry_fidelity(photo, photo, plan, expected_stand=stand)
    else:
        with pytest.raises(JewelryCutoutError, match="incomplete or cropped"):
            prompt_generator.review_jewelry_fidelity(photo, photo, plan, expected_stand=stand)
    assert "A clipped bar" in vision.call_args.args[0]
    assert "upright post" in vision.call_args.args[0]
    assert "weighted base" in vision.call_args.args[0]


@pytest.mark.parametrize(("category", "label", "stand"), [
    ("ring", "Engraved ring", "ring_display_block"),
    ("bangle", "Relief bangle", "bangle_rim_cradle"),
])
def test_seedream_mounts_rigid_jewelry_in_its_source_pose(monkeypatch, tmp_path, category, label, stand):
    source = Image.new("RGBA", (120, 120))
    source.paste((149, 129, 83, 255), (35, 22, 82, 93))
    output = Image.new("RGB", (2048, 2048), "white")
    generate = Mock(return_value=(output, {"job_id": "gen_source_pose", "credits": 3}))
    review = Mock()
    monkeypatch.setattr(studio_pipeline, "generate_image_via_flux1", generate)
    monkeypatch.setattr(studio_pipeline, "review_jewelry_fidelity", review)
    monkeypatch.setattr(studio_pipeline, "OUTPUT_DIR", tmp_path)

    result = studio_pipeline.execute_jewelry_studio_pipeline(
        source, "jewelry-pose", jewelry_plan={"category": category, "recognized_label": label, "item_count": 1},
        use_seedream=True,
    )
    assert result["garments"][0]["stand_type"] == stand
    prompt = generate.call_args.kwargs["prompt"]
    assert "exact visible source viewpoint and product tilt" in prompt
    assert "plain outer contact point" in prompt
    assert "projected opening" in prompt
    assert "straight on" not in prompt
    assert review.call_args.args[0] is source


@pytest.mark.parametrize(("category", "changed_flag", "message"), [
    ("ring", "source_view_preserved", "angle changed"),
    ("bangle", "visible_pattern_unobstructed", "pattern changed or was covered"),
])
def test_stand_review_rejects_hidden_details_in_rigid_jewelry(monkeypatch, category, changed_flag, message):
    from app.core.ai_generation import prompt_generator
    from app.core.image_processing.jewelry_display import JewelryCutoutError

    answer = {"status": "match", "stand_fully_visible": True,
              "source_colors_match": True, "source_pattern_matches": True,
              "source_view_preserved": True, "visible_pattern_unobstructed": True}
    vision = Mock(return_value=answer)
    monkeypatch.setattr(prompt_generator, "_jewelry_vision", vision)
    photo = Image.new("RGB", (100, 100))
    plan = {"category": category, "item_count": 1}
    _, stand_description = prompt_generator.jewelry_stand_for_product(plan)
    prompt_generator.review_jewelry_fidelity(photo, photo, plan, expected_stand=stand_description)
    answer[changed_flag] = False
    with pytest.raises(JewelryCutoutError, match=message):
        prompt_generator.review_jewelry_fidelity(photo, photo, plan, expected_stand=stand_description)


@pytest.mark.parametrize(("category", "failed_check", "message"), [
    ("necklace", "source_colors_match", "original visible jewelry colors"),
    ("brooch", "source_pattern_matches", "original visible jewelry pattern"),
])
def test_stand_review_requires_explicit_color_and_pattern_matches(monkeypatch, category, failed_check, message):
    from app.core.ai_generation import prompt_generator
    from app.core.image_processing.jewelry_display import JewelryCutoutError

    answer = {"status": "match", "stand_fully_visible": True,
              "source_colors_match": True, "source_pattern_matches": True}
    vision = Mock(return_value=answer)
    monkeypatch.setattr(prompt_generator, "_jewelry_vision", vision)
    source = Image.new("RGB", (100, 100), "purple")
    output = Image.new("RGB", (100, 100), "white")
    plan = {"category": category, "visible_design_details": ["Purple accent above the lower edge"]}
    _, stand = prompt_generator.jewelry_stand_for_product(plan)

    prompt_generator.review_jewelry_fidelity(source, output, plan, expected_stand=stand)
    assert "Purple accent above the lower edge" in vision.call_args.args[1]
    assert vision.call_args.args[2:] == (source, output)
    answer[failed_check] = False
    with pytest.raises(JewelryCutoutError, match=message):
        prompt_generator.review_jewelry_fidelity(source, output, plan, expected_stand=stand)
    del answer[failed_check]
    with pytest.raises(JewelryCutoutError, match=message):
        prompt_generator.review_jewelry_fidelity(source, output, plan, expected_stand=stand)


def test_seedream_rejects_a_rotated_silver_band_before_vision_review(monkeypatch, tmp_path):
    from PIL import ImageDraw

    source = Image.new("RGBA", (400, 400))
    ImageDraw.Draw(source).polygon(
        [(100, 267), (237, 94), (287, 133), (149, 306)], fill=(153, 155, 159, 255),
    )
    render = Image.new("RGB", (2048, 2048), "white")
    draw = ImageDraw.Draw(render)
    draw.rectangle((610, 1400, 1438, 1700), fill=(226, 215, 192))
    draw.rectangle((918, 570, 1130, 1430), fill=(151, 153, 157))
    monkeypatch.setattr(studio_pipeline, "generate_image_via_flux1", Mock(
        return_value=(render, {"job_id": "gen_rotated_silver", "credits": 3}),
    ))
    vision = Mock()
    monkeypatch.setattr(studio_pipeline, "review_jewelry_fidelity", vision)
    monkeypatch.setattr(studio_pipeline, "OUTPUT_DIR", tmp_path)

    result = studio_pipeline.execute_jewelry_studio_pipeline(
        source, "rotated-band", jewelry_plan={"category": "ring", "item_count": 1}, use_seedream=True,
    )
    assert "rotated away from its source tilt" in result["diagnostics"]["seedream_fallback_reason"]
    assert result["garments"][0]["presentation_mode"] == "white_background"
    vision.assert_called_once()
    assert not vision.call_args.kwargs
    with Image.open(tmp_path / "rotated-band_jewelry_ring.png") as saved:
        assert saved.tobytes() != render.tobytes()


def test_jewelry_seedream_requires_provider_key_before_analyzing_upload(monkeypatch):
    from app.core.image_processing import content_validation
    from app.main import app

    monkeypatch.delenv("FLUX1_API_KEY", raising=False)
    analyze = Mock()
    monkeypatch.setattr(content_validation, "validate_image_subject", analyze)
    response = TestClient(app).post(
        "/api/generate-jewelry",
        files={"file": ("ring.png", png(Image.new("RGB", (32, 32))), "image/png")},
    )
    assert response.status_code == 503
    assert "FLUX1_API_KEY" in response.json()["detail"]
    analyze.assert_not_called()


def test_jewelry_stream_yields_ready_earrings_before_necklace_finishes():
    from app.api.studio_routes import _stream_jewelry_products
    from app.core.pipeline.studio_pipeline import JewelrySeedreamError

    async def check_progress():
        release_necklace = asyncio.Event()
        jobs = [(0, {"category": "necklace"}), (0, {"category": "earrings"})]

        async def run_product(index, upload_index, plan):
            if plan["category"] == "necklace":
                await release_necklace.wait()
                return JewelrySeedreamError("The stand could not be verified.")
            return {"garments": [{"category": "earrings", "url": "/api/outputs/earrings.png"}]}

        stream = _stream_jewelry_products("0123456789", jobs, run_product)
        assert json.loads(await anext(stream))["event"] == "started"
        first_result = json.loads(await asyncio.wait_for(anext(stream), timeout=2))
        assert first_result["event"] == "product"
        assert first_result["index"] == 2
        assert first_result["garments"][0]["output_png_url"] == "/api/outputs/earrings.png"
        release_necklace.set()
        failure = json.loads(await anext(stream))
        assert failure["event"] == "failed"
        assert failure["product"] == "necklace"
        assert json.loads(await anext(stream))["event"] == "finished"
        await stream.aclose()

    asyncio.run(check_progress())


def test_jewelry_seedream_upload_can_negotiate_progress_stream(monkeypatch):
    from app.api import studio_routes
    from app.main import app

    monkeypatch.setenv("FLUX1_API_KEY", "test-key")
    monkeypatch.setattr(studio_routes, "analyze_jewelry_and_build_prompts", Mock(return_value={
        "product_plans": [{"category": "earrings", "recognized_label": "Jhumka pair"}],
    }))
    execute = Mock(return_value={
        "garments": [{"category": "earrings", "output_png_url": "/api/outputs/verified_earrings.png"}],
    })
    monkeypatch.setattr(studio_routes, "execute_jewelry_studio_pipeline", execute)
    response = TestClient(app).post(
        "/api/generate-jewelry",
        data={"generation_mode": "seedream", "response_format": "stream_json"},
        files={"file": ("earrings.png", png(Image.new("RGB", (32, 32))), "image/png")},
    )
    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("application/x-ndjson")
    events = [json.loads(line) for line in response.text.splitlines()]
    assert [event["event"] for event in events] == ["started", "product", "finished"]
    assert events[1]["garments"][0]["output_png_url"] == "/api/outputs/verified_earrings.png"
    execute.assert_called_once()
    assert execute.call_args.kwargs["use_seedream"] is True


def test_jewelry_job_recovers_only_published_products_for_that_id(monkeypatch, tmp_path):
    from app.api import studio_routes
    from app.main import app

    monkeypatch.setattr(studio_routes, "OUTPUT_DIR", tmp_path)
    completed = tmp_path / "0123456789_002_jewelry_earrings.png"
    completed.write_bytes(png(Image.new("RGB", (32, 32), "white")))
    (tmp_path / "0123456789_001_jewelry_necklace.png.tmp").touch()
    (tmp_path / "9876543210_001_jewelry_ring.png").touch()
    client = TestClient(app)
    response = client.get("/api/jewelry-jobs/0123456789/outputs")
    assert response.status_code == 200
    assert response.json()["garments"] == [{
        "category": "earrings", "output_png_url": f"/api/outputs/{completed.name}",
    }]
    assert client.get(response.json()["garments"][0]["output_png_url"]).status_code == 200
    assert client.get("/api/jewelry-jobs/not-a-job/outputs").status_code == 404
