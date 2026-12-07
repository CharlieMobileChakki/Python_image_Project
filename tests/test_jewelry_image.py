from __future__ import annotations

import base64
from io import BytesIO
import json
from random import Random
from unittest.mock import Mock, patch

import httpx
from fastapi.testclient import TestClient
import pytest
from PIL import Image, ImageDraw

from app.core.ai_generation import qwen_client
from app.core.pipeline import studio_pipeline


@pytest.fixture(autouse=True)
def mock_pipeline_stand_planner(monkeypatch):
    def choose(_reference, product, _history, mount_count=0):
        name = product["category"]
        return {"name": f"{name} display", "structure": f"{name} structure", "construction": "Faceted display",
                "materials": "Satin ceramic", "primary_color": "#334059", "accent_color": "#dec69b",
                "backdrop": "Warm gallery light", "mount_points": [(33, 32), (67, 32)][:mount_count]}

    monkeypatch.setattr(studio_pipeline, "choose_jewelry_stand", choose)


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

    reference = Image.new("RGB", (1300, 1000), (42, 42, 42))
    draw = ImageDraw.Draw(reference)
    for offset in (0, 165):
        draw.polygon([(366 + offset, 107), (398 + offset, 142), (369 + offset, 174), (338 + offset, 140)],
                     fill=(235, 191, 70))
        draw.line((369 + offset, 173, 369 + offset, 211), fill=(235, 191, 70), width=16)
        draw.ellipse((338 + offset, 202, 400 + offset, 271), fill=(25, 150, 72))
    draw.ellipse((330, 428, 730, 600), fill=(180, 30, 60))  # Separate necklace, outside the earring boxes.
    output = Image.new("RGB", (2048, 2048), (240, 238, 233))
    def generated_image(*, reference_image, prompt, **_):
        image = reference_image.resize((2048, 2048)) if "empty premium earring display" in prompt else output
        return image, {"model": "Seedream 5.0 Flash (Flux1.ai)", "conditioning_applied": True}

    generation = Mock(side_effect=generated_image)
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
        "earring_boxes": [[95, 252, 280, 315], [95, 378, 280, 443]],
        "source_angle": "Earrings from the front", "piece_descriptor": "both visible matching earrings",
    }
    if inventory_shape == "split_pair":
        earrings["earring_boxes"] = [earrings["earring_boxes"][0]] * 2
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
    monkeypatch.setattr(studio_pipeline, "generate_jewelry_via_flux1", generation)
    review = Mock()
    monkeypatch.setattr(studio_pipeline, "review_jewelry_source_design", review)
    monkeypatch.setattr(studio_pipeline, "OUTPUT_DIR", tmp_path)
    inventories = [inventory]
    if inventory_shape != "separate":
        inventories.append({"jewelry_item": {"products": products}})
    if batch:
        inventories.append(ring)
    filenames = ["set.png", "ring.png"] if batch else ["set.png"]
    with patch("app.core.image_processing.content_validation.httpx.Client") as vision:
        post = vision.return_value.__enter__.return_value.post
        post.return_value.json.side_effect = [
            {"choices": [{"message": {"content": json.dumps(result)}}]} for result in inventories
        ]
        form = {"upload_mode": upload_mode}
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
    assert review.call_count == output_count
    earring_scene = generation.call_args_list[0].kwargs
    assert "absolutely no jewelry" in earring_scene["prompt"]
    assert earring_scene["reference_image"].size == (512, 512)
    for call, product in zip(generation.call_args_list[1:len(products)], products[1:], strict=True):
        assert call.kwargs["reference_image"].width < reference.width
        if product["item_count"] > 1:
            assert f"Show exactly {product['item_count']} jewelry pieces" in call.kwargs["prompt"]
        if len(products) > 1:
            assert "omit ornaments that belong to another product" in call.kwargs["prompt"]
    necklace_index = 1
    necklace_prompt = generation.call_args_list[1].kwargs["prompt"]
    assert "Ivory pearl fringe" in necklace_prompt
    assert "Single teardrop below the center square link" in necklace_prompt
    assert "earrings" not in necklace_prompt
    earring_review = review.call_args_list[0]
    assert earring_review.args[0].width < reference.width
    assert earring_review.args[1] is not output
    assert earring_review.kwargs["source_context"].size == reference.size
    left, right = (earring_review.args[1].crop(box) for box in [(0, 0, 1024, 2048), (1024, 0, 2048, 2048)])
    for half in (left, right):
        colors = {color for _, color in half.getcolors(100_000)}
        assert (25, 150, 72) in colors
        assert (180, 30, 60) not in colors
    payload = response.json()
    assert payload["total_garments"] == output_count
    items = payload["garments"]
    expected_products = products + ([ring_product] if batch else [])
    assert [item["category"] for item in items] == [product["category"] for product in expected_products]
    assert [item["source_upload_index"] for item in items] == [0] * len(products) + ([1] if batch else [])
    assert len({item["garment_id"] for item in items}) == output_count
    assert len({item["output_png_url"] for item in items}) == output_count
    assert [item["detected_item_count"] for item in items] == [product["item_count"] for product in expected_products]
    assert items[0]["engine"] == "Original Photo Earring Cutout"
    assert items[0]["display_style"]["name"] == "earrings display"
    assert items[necklace_index]["stand_type"] == "upright_neck_bust"
    assert items[necklace_index].get("source_angle") == (
        "Necklace from the front" if upload_mode == "source_angles" else None
    )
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
    monkeypatch.setattr(studio_pipeline, "generate_jewelry_via_flux1", generation)
    response = TestClient(app).post(
        "/api/generate-jewelry", data=form,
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
         "source_position": "high at the collarbone"},
        {"category": "bangle", "recognized_label": "Bridal bangle stack", "item_count": None,
         "source_position": "on the image-left wrist"},
    ]}})
    generate = Mock(return_value=(Image.new("RGB", (2048, 2048)), {"model": "mock"}))
    monkeypatch.setattr(content_validation, "validate_image_subject", validate)
    monkeypatch.setattr(prompt_generator, "_jewelry_vision", recover)
    monkeypatch.setattr(studio_pipeline, "generate_jewelry_via_flux1", generate)
    monkeypatch.setattr(studio_pipeline, "review_jewelry_source_design", Mock())
    monkeypatch.setattr(studio_pipeline, "OUTPUT_DIR", tmp_path)

    files = {"file": ("bridal.png", png(Image.new("RGB", (128, 128))), "image/png")}
    client = TestClient(app)
    response = client.post("/api/generate-jewelry", files=files)
    assert response.status_code == 200, response.text
    assert '"products": [' in validate.call_args.kwargs["prompt_instruction"]
    assert "jewelry_item.products array" in recover.call_args.args[1]
    items = response.json()["garments"]
    assert [item["category"] for item in items] == ["necklace", "bangle"]
    assert "detected_item_count" not in items[1]
    assert "image-left wrist" in generate.call_args.kwargs["prompt"]
    assert "Show exactly" not in generate.call_args.kwargs["prompt"]

    generate.reset_mock()
    response = client.post("/api/generate-jewelry", files=files, data={"item_count_override": 8})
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
    monkeypatch.setattr(studio_pipeline, "generate_jewelry_via_flux1", generate)

    response = TestClient(app).post("/api/generate-jewelry", files={
        "file": ("set.png", png(Image.new("RGB", (256, 256))), "image/png"),
    })

    assert response.status_code == 422
    assert "separate all visible jewelry products" in response.json()["detail"]
    generate.assert_not_called()


@pytest.mark.parametrize(("review_status", "status_code"), [("mismatch", 422), ("unclear", 422), (None, 503)])
def test_jewelry_api_does_not_publish_a_render_that_fails_design_review(monkeypatch, tmp_path, review_status, status_code):
    from app.core.ai_generation import prompt_generator
    from app.core.image_processing import content_validation
    from app.main import app

    necklace = {"category": "necklace", "recognized_label": "Green drop necklace", "item_count": 1}
    monkeypatch.setattr(content_validation, "validate_image_subject", Mock(return_value={
        "jewelry_item": {"products": [necklace]},
    }))
    review = Mock(return_value={"status": review_status})
    render = Image.new("RGB", (2048, 2048), "white")
    generate = Mock(return_value=(render, {"model": "mock"}))
    monkeypatch.setattr(prompt_generator, "_jewelry_vision", review)
    monkeypatch.setattr(studio_pipeline, "generate_jewelry_via_flux1", generate)
    monkeypatch.setattr(studio_pipeline, "OUTPUT_DIR", tmp_path)

    response = TestClient(app).post("/api/generate-jewelry", files={
        "file": ("necklace.png", png(Image.new("RGB", (256, 256))), "image/png"),
    })

    assert response.status_code == status_code
    generate.assert_called_once()
    review.assert_called_once()
    assert "Green drop necklace" in review.call_args.args[1]
    assert review.call_args.args[-1] is render
    assert not list(tmp_path.iterdir())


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
    generate = Mock(return_value=(Image.new("RGB", (2048, 2048)), {"model": "Seedream 5.0 Flash (Flux1.ai)"}))
    monkeypatch.setattr(studio_pipeline, "generate_jewelry_via_flux1", generate)
    monkeypatch.setattr(studio_pipeline, "review_jewelry_source_design", Mock())
    with patch("app.core.image_processing.content_validation.httpx.Client") as vision:
        post = vision.return_value.__enter__.return_value.post
        post.return_value.json.side_effect = [
            {"choices": [{"message": {"content": json.dumps(inventory)}}]} for inventory in inventories
        ]
        response = TestClient(app).post(
            "/api/generate-jewelry", data={"upload_mode": upload_mode} if upload_mode else {},
            files=[("files", (f"{i}.png", png(Image.new("RGB", (100, 140), (i, 200, 240))), "image/png")) for i in range(2)],
        )

    assert response.status_code == 200
    assert generate.call_count == 2
    for index, call in enumerate(generate.call_args_list):
        opts = call.kwargs
        assert original_angles[index] in opts["prompt"]
        assert "Keep the same visible side, viewing direction" in opts["prompt"]
        assert "Remove the person" in opts["prompt"]
        assert "Stand it upright" not in opts["prompt"]
        assert "Faceted display" in opts["prompt"]
        assert "Keep the band opening fully visible" in opts["prompt"]
        assert "Use its visible jewelry as the design master" in opts["prompt"]
        assert "Do not turn a solid band into a split band" in opts["prompt"]
        assert "fingernails" in opts["negative_prompt"]
        assert opts["reference_image"].width < 100
        assert opts["reference_image"].getpixel((0, 0)) == (index, 200, 240)
    items = response.json()["garments"]
    assert [item["source_angle"] for item in items] == original_angles
    assert all(item["presentation_mode"] == "source_angle" and "angle_gallery" not in item for item in items)
    assert all(item["stand_type"] == "low_ivory_ring_box" for item in items)


def test_same_angle_necklace_uses_upright_bust_and_keeps_only_visible_design():
    from app.core.ai_generation.prompt_generator import _build_final_jewelry_prompt

    prompt = _build_final_jewelry_prompt({
        "category": "necklace",
        "item_count": 1,
        "preserve_source_angle": True,
        "source_angle": "slightly tilted front, with green center stone and visible tie cord",
    })
    assert "upright matte ivory neck bust" in prompt
    assert "original panel order, pendant size, fringe and stone layout" in prompt
    assert "visible tie cord and fastening" in prompt
    assert "A small tilt correction is allowed" in prompt
    assert "earring" not in prompt.lower()


def test_necklace_only_prompt_uses_plain_bust_without_companions():
    from app.core.ai_generation.prompt_generator import _build_final_jewelry_prompt

    prompt = _build_final_jewelry_prompt({
        "category": "necklace",
        "item_count": 1,
        "visible_piece_types": ["necklace"],
        "piece_descriptor": "one gold necklace",
        "jewelry_description": "Curved gold collar with one attached pendant",
    })

    assert "Show exactly one jewelry piece from the source photo" in prompt
    assert "plain sculpted neck bust" in prompt
    assert "Leave all unused areas of the bust bare" in prompt
    assert "one attached pendant" in prompt
    assert "earring" not in prompt.lower()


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
    vision = Mock(return_value=inventory)
    generate = Mock(return_value=(Image.new("RGB", (2048, 2048)), {
        "model": "Seedream 5.0 Flash (Flux1.ai)", "conditioning_applied": True,
    }))
    monkeypatch.setattr(prompt_generator, "_jewelry_vision", vision)
    monkeypatch.setattr(studio_pipeline, "generate_jewelry_via_flux1", generate)
    monkeypatch.setattr(studio_pipeline, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr("app.api.studio_routes.OUTPUT_DIR", tmp_path)
    client = TestClient(app)
    response = client.post(
        "/api/generate-jewelry",
        data={"upload_mode": "same_product_views"},
        files=[("files", (f"angle-{index}.png", png(photo), "image/png")) for index, photo in enumerate(originals)],
    )

    assert response.status_code == 200
    vision.assert_called_once()
    assert len(vision.call_args.args[2:]) == 5
    generate.assert_called_once()
    params = generate.call_args.kwargs
    assert "<image1> (Stone face)" in params["prompt"]
    assert "<image2> (Side engraving)" in params["prompt"]
    assert [photo.getpixel((0, 0)) for photo in params["reference_image"]] == [colors[-1], *colors[:-1]]
    assert params["reference_image"][0].width < originals[0].width
    item, = response.json()["garments"]
    assert item["detected_item_count"] == 1
    assert item["views_analyzed"] == 5
    assert item["stand_type"] == "ring_support"
    assert item["suggested_angles"] == ["Clasp close-up"]
    hero = client.get(item["output_png_url"])
    assert hero.status_code == 200
    assert Image.open(BytesIO(hero.content)).size == (2048, 2048)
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
    monkeypatch.setattr(studio_pipeline, "generate_jewelry_via_flux1", generate)
    photo = png(Image.new("RGB", (64, 64)))
    response = TestClient(app).post(
        "/api/generate-jewelry", data={"upload_mode": "same_product_views"},
        files=[("files", ("view.png", photo, "image/png"))] * 2,
    )
    assert response.status_code == 422
    generate.assert_not_called()


def test_jewelry_upload_refines_missing_display_inventory(monkeypatch):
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
    assert plan["stand_type"] == "upright_neck_bust"
    assert "Show exactly 3 jewelry pieces" in plan["prompt"]


def test_engagement_ring_prompt_preserves_split_band_and_uses_unobstructed_support(monkeypatch):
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
    assert plan["stand_type"] == "ring_support"
    prompt = plan["prompt"]
    assert construction in prompt
    assert "Stand it upright on a low matte ivory pedestal" in prompt
    assert "only the bottom of the band" in prompt
    assert "background through the open center and any gaps" in prompt
    assert "about 10 to 15 degrees from straight on" in prompt
    assert "both shoulders and the face of any center stone clearly visible" in prompt
    assert "fill roughly 75 percent of the image height" in prompt
    assert "exact number and paths of each band arm" in prompt
    assert "slotted" not in prompt


@pytest.mark.parametrize("category", ["kada", "wide_gold_kada", "bracelet"])
def test_rigid_bangle_uses_support_that_exposes_inner_pattern(monkeypatch, category):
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
    assert plan["stand_type"] == "bangle_support"
    assert "two slim supports" in plan["prompt"]
    assert "lower outside rim" in plan["prompt"]
    assert "decorated outer face" in plan["prompt"]
    assert "visible inner surface" in plan["prompt"]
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
    assert plan["stand_type"] == "bangle_support"
    assert "pierced band" in plan["prompt"]


def test_flexible_bracelet_keeps_its_own_support_style():
    from app.core.ai_generation.prompt_generator import _build_final_jewelry_prompt

    prompt = _build_final_jewelry_prompt({"category": "bracelet", "visible_piece_types": ["bracelet"]})
    assert "Support the flexible bracelet on a slim raised holder" in prompt
    assert "lower outside rim" not in prompt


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


def test_jewelry_rejects_non_native_provider_image(monkeypatch, tmp_path):
    source = Image.new("RGB", (64, 64), "white")
    monkeypatch.setattr(studio_pipeline, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(studio_pipeline, "generate_jewelry_via_flux1", lambda **_: (source, {}))
    with pytest.raises(RuntimeError, match="native 2048x2048"):
        studio_pipeline.execute_jewelry_studio_pipeline(
            source, "test-job", jewelry_plan={"category": "ring", "prompt": "Stage the ring."}
        )
    assert not list(tmp_path.iterdir())


def test_earrings_with_overlapping_source_boxes_never_get_redrawn(monkeypatch, tmp_path):
    same_box = [200, 200, 800, 800]
    locate = Mock(return_value=[same_box, same_box])
    generate = Mock()
    monkeypatch.setattr(studio_pipeline, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(studio_pipeline, "locate_source_earrings", locate)
    monkeypatch.setattr(studio_pipeline, "generate_jewelry_via_flux1", generate)

    with pytest.raises(ValueError, match="Could not isolate each earring separately"):
        studio_pipeline.execute_jewelry_studio_pipeline(
            Image.new("RGB", (256, 256)), "test-job", jewelry_plan={
                "category": "earrings", "stand_type": "earring_holder", "prompt": "Earring pair",
                "review_source_design": True, "item_count": 2, "earring_boxes": [same_box, same_box],
            },
        )

    locate.assert_called_once()
    generate.assert_not_called()
    assert not list(tmp_path.iterdir())


def test_stand_planner_reserves_distinct_structure_and_palette_across_calls(monkeypatch, tmp_path):
    from app.core.pipeline import jewelry_styling

    first = {"name": "Ink Bridge", "structure": "offset bridge", "construction": "Two unequal piers",
             "materials": "Glazed ceramic", "primary_color": "#16263A", "accent_color": "#E2C489",
             "backdrop": "Soft stone wall"}
    next_style = {**first, "name": "Amber Wing", "structure": "suspended wing",
                  "primary_color": "#7C3F22", "accent_color": "#DFE4EA"}
    vision = Mock(side_effect=[first, {**next_style, "structure": "Offset Bridge!"},
                               {**next_style, "primary_color": "#17273B", "accent_color": "#E3C58A"}, next_style])
    monkeypatch.setattr(jewelry_styling, "_jewelry_vision", vision)
    source = Image.new("RGB", (64, 64))
    db_path = tmp_path / "stand-history.sqlite3"

    assert jewelry_styling.choose_jewelry_stand(source, {"category": "necklace"}, db_path) == first
    assert jewelry_styling.choose_jewelry_stand(source, {"category": "earrings"}, db_path) == next_style
    assert vision.call_count == 4
    assert "Ink Bridge" in vision.call_args.args[1]


def test_all_reserved_mount_marks_are_removed_from_the_stand():
    from app.core.pipeline.jewelry_styling import earring_stand_guide, remove_earring_mount_marks

    scene, positions = earring_stand_guide([(30, 27), (68, 35)])
    ImageDraw.Draw(scene).ellipse((248, 390, 260, 402), fill="#ff00bb")
    clean, anchors = remove_earring_mount_marks(scene, positions)

    assert anchors == [(154, 138), (348, 179)]
    assert "#ff00bb" not in [f"#{r:02x}{g:02x}{b:02x}" for _, (r, g, b) in clean.getcolors(512 * 512)]
