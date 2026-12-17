import io
import json
import hashlib
from unittest.mock import MagicMock, patch

import httpx
import pytest
from fastapi import HTTPException
from PIL import Image

from app.core.image_processing.content_validation import validate_image_subject


def photo_bytes():
    buffer = io.BytesIO()
    Image.new("RGB", (32, 32)).save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.mark.parametrize("subject,expected,face,code", [
    ("unsupported", "product", False, 422),
    ("uncertain", "product", False, 422),
    ("garment", "product", False, None),
    ("jewelry", "product", False, None),
    ("accessory", "product", False, None),
    ("garment", "portrait", True, None),
    ("garment", "portrait", False, 422),
    ("garment", "garment", False, None),
    ("jewelry", "garment", False, 422),
    ("accessory", "garment", False, 422),
    ("unsupported", "garment", False, 422),
    ("jewelry", "jewelry", False, None),
    ("garment", "jewelry", False, 422),
    ("accessory", "jewelry", False, 422),
    ("unsupported", "jewelry", False, 422),
])
def test_semantic_gate(monkeypatch, subject, expected, face, code):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    response = MagicMock()
    response.json.return_value = {"choices": [{"message": {"content": json.dumps(
        {"subject": subject, "face_visible": face, "excluded_subject": subject == "unsupported",
         "confidence": 0.95, "product_evidence": "Visible finished product construction"})}}]}
    with patch("app.core.image_processing.content_validation.httpx.Client") as client:
        client.return_value.__enter__.return_value.post.return_value = response
        if code:
            with pytest.raises(HTTPException) as error:
                validate_image_subject(photo_bytes(), expected)
            assert error.value.status_code == code
        else:
            validate_image_subject(photo_bytes(), expected)


def test_missing_recognition_does_not_allow_generation(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(HTTPException) as error:
        validate_image_subject(photo_bytes())
    assert error.value.status_code == 503


@pytest.mark.parametrize(("payload", "message"), [
    ({"error": {"code": "credit_balance_exhausted", "type": "insufficient_quota"}}, "OpenAI API quota is exhausted."),
    ({"error": {"code": "rate_limit_exceeded"}}, "Image recognition could not be completed."),
    ({"error": None}, "Image recognition could not be completed."),
])
def test_recognition_distinguishes_exhausted_quota_from_other_provider_errors(monkeypatch, payload, message):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    response = httpx.Response(429, request=request, json=payload)
    with patch("app.core.image_processing.content_validation.httpx.Client") as client:
        client.return_value.__enter__.return_value.post.return_value = response
        with pytest.raises(HTTPException) as error:
            validate_image_subject(photo_bytes(), "portrait")

    assert error.value.status_code == 503
    assert error.value.detail.startswith(message)


@pytest.mark.parametrize(("result", "status"), [
    ({"face_visible": True, "face_medium": "photographic"}, 200),
    ({"face_visible": True, "face_medium": "illustrated"}, 422),
    ({"face_visible": False}, 422),
    ({"face_visible": True}, 503),
])
def test_avatar_photo_gate_uses_a_portrait_only_response(monkeypatch, result, status):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    with patch("app.core.image_processing.content_validation.httpx.Client") as client:
        post = client.return_value.__enter__.return_value.post
        post.return_value.json.return_value = {"choices": [{"message": {"content": json.dumps(result)}}]}
        if status == 200:
            assert validate_image_subject(photo_bytes(), "photo_portrait") == result
        else:
            with pytest.raises(HTTPException) as error:
                validate_image_subject(photo_bytes(), "photo_portrait")
            assert error.value.status_code == status
        instruction = post.call_args.kwargs["json"]["messages"][0]["content"]
        assert '"face_medium"' in instruction
        assert "product_evidence" not in instruction


def test_direct_endpoint_rejects_before_routing_or_gpu():
    from app.core.studio.direct_cloth import _run_qwen_pipeline_sync

    with patch("app.core.image_processing.content_validation.validate_image_subject", side_effect=HTTPException(422, "Unsupported")), patch("app.core.studio.direct_cloth.generate_image_via_flux1") as gpu:
        with pytest.raises(HTTPException):
            _run_qwen_pipeline_sync(Image.new("RGB", (32, 32)), "all", "generate a dress", 12, 1.4, None)
        gpu.assert_not_called()


@pytest.mark.parametrize("excluded,confidence,evidence", [
    (True, 0.99, "Loose strands tied around wrist"),
    (False, 0.5, "Uncertain circular object"),
    (False, 0.99, ""),
])
def test_jewelry_label_cannot_override_exclusion_or_missing_evidence(monkeypatch, excluded, confidence, evidence):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    response = MagicMock()
    response.json.return_value = {"choices": [{"message": {"content": json.dumps({
        "subject": "jewelry", "face_visible": False, "excluded_subject": excluded,
        "confidence": confidence, "product_evidence": evidence,
    })}}]}
    with patch("app.core.image_processing.content_validation.httpx.Client") as client:
        client.return_value.__enter__.return_value.post.return_value = response
        with pytest.raises(HTTPException) as error:
            validate_image_subject(photo_bytes())
        assert error.value.status_code == 422


@pytest.mark.parametrize("endpoint", ["/api/generate-cloth", "/api/generate-jewelry"])
def test_studio_api_returns_rejection_without_pipeline(endpoint):
    from fastapi.testclient import TestClient
    from app.main import app

    with patch("app.core.image_processing.content_validation.validate_image_subject", side_effect=HTTPException(422, "No supported product detected")), patch("app.core.studio.routes.process_garment_pipeline") as pipeline:
        form = {"generation_mode": "cutout"} if endpoint.endswith("generate-jewelry") else {}
        response = TestClient(app).post(endpoint, data=form, files={"file": ("threads.png", photo_bytes(), "image/png")})
        assert response.status_code == 422
        assert response.json()["detail"] == "No supported product detected"
        pipeline.assert_not_called()


@pytest.mark.parametrize("inventory_only", [False, True])
def test_studio_routes_extract_the_requested_products_from_the_same_worn_photo(monkeypatch, tmp_path, caplog, inventory_only):
    from fastapi.testclient import TestClient
    from app.core.image_processing.smart_router import ProcessingRoute, RouteClassification
    from app.core.studio import pipeline as studio_pipeline
    from app.main import app

    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    recognition = {"face_visible": True, "excluded_subject": False, "confidence": 0.98}
    jewelry = {
        **recognition, "subject": "jewelry", "product_evidence": "Bridal necklace and earrings plus a ring",
        "jewelry_item": {"item_count": 7, "products": [
            {"category": "necklace", "recognized_label": "Bridal necklace", "item_count": 1,
             "visible_piece_types": ["necklace"], "box_2d": [310, 180, 560, 790], "source_position": "around the neck"},
            {"category": "earrings", "recognized_label": "Bridal earring pair", "item_count": 2,
             "visible_piece_types": ["earrings"], "box_2d": [100, 130, 350, 860], "source_position": "at both ears"},
            {"category": "ring", "recognized_label": "Floral ring", "item_count": 1,
             "box_2d": [600, 300, 850, 500], "source_position": "image-left hand"},
            {"category": "blouse", "recognized_label": "Embroidered blouse", "item_count": 1},
        ]},
    }
    cloth = {**recognition, "subject": "garment", "product_evidence": "Maroon embroidered blouse"}
    garments = {"garments": [
        {"category": "maang_tikka", "recognized_label": "Bridal head ornament", "item_count": "unknown"},
        {"category": "upper_clothes", "recognized_label": "Maroon Blouse",
         "garment_description": "Maroon blouse with metallic floral embroidery", "box_2d": [400, 100, 950, 900]},
        {"category": "necklace", "recognized_label": "Bridal Necklace"},
    ]}

    def vision_response(url, **request):
        system_prompt = request["json"]["messages"][0]["content"]
        if "The requested subject is jewelry" in system_prompt:
            assert "fabric-bound embroidery" in system_prompt
            if "The JSON root must always contain" in system_prompt:
                result = {"jewelry_item": jewelry["jewelry_item"]} if inventory_only else jewelry
            else:
                assert inventory_only
                result = {key: value for key, value in jewelry.items() if key != "jewelry_item"}
        elif system_prompt.startswith("Compare two photos for catalog jewelry fidelity"):
            result = {"status": "match"}
        elif "The requested subject is wearable clothing" in system_prompt:
            assert "even if the jewelry is larger or more prominent" in system_prompt
            result = cloth
        else:
            assert system_prompt.startswith("Inventory only fabric garments")
            result = garments
        response = MagicMock()
        response.json.return_value = {"choices": [{"message": {"content": json.dumps(result)}}]}
        return response

    generated = (Image.new("RGB", (2048, 2048), "white"), {"model": "mock"})
    monkeypatch.setattr(studio_pipeline, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(studio_pipeline, "classify_image_processing_route", lambda *args, **kwargs: RouteClassification(
        route=ProcessingRoute.ROUTE_A_ISOLATED_CATALOGUE, confidence=1, reason="simulated routing miss",
    ))
    with patch("app.core.image_processing.content_validation.httpx.Client") as vision, patch.object(
        studio_pipeline, "render_jewelry_cutout", return_value=generated[0],
    ) as jewelry_generation, patch.object(
        studio_pipeline, "generate_image_via_flux1", return_value=generated,
    ) as cloth_generation:
        vision.return_value.__enter__.return_value.post.side_effect = vision_response
        client = TestClient(app)
        photo = io.BytesIO()
        Image.new("RGB", (128, 128)).save(photo, format="PNG")
        upload = {"file": ("bridal-portrait.png", photo.getvalue(), "image/png")}
        jewelry_response = client.post("/api/generate-jewelry", data={"generation_mode": "cutout"}, files=upload)
        cloth_response = client.post("/api/generate-cloth", files=upload)

    assert jewelry_response.status_code == 200, jewelry_response.text
    assert cloth_response.status_code == 200, cloth_response.text
    assert [item["category"] for item in jewelry_response.json()["garments"]] == ["necklace", "earrings", "ring"]
    assert [item["category"] for item in cloth_response.json()["garments"]] == ["upper_clothes"]
    assert jewelry_generation.call_count == 3
    assert jewelry_generation.call_args_list[0].args[1] is not None
    cloth_generation.assert_called_once()
    assert "Remove body-worn jewelry" in cloth_generation.call_args.kwargs["prompt"]
    assert ("reason=missing or invalid face_visible" in caplog.text) == inventory_only


@pytest.mark.parametrize(("fallback_result", "status"), [
    ({"face_visible": False, "subject": "garment", "excluded_subject": False,
      "confidence": 0.99, "product_evidence": "Visible shirt"}, 422),
    ({"jewelry_item": {"products": []}}, 503),
])
def test_jewelry_inventory_cannot_bypass_failed_eligibility(monkeypatch, fallback_result, status):
    from fastapi.testclient import TestClient
    from app.main import app

    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    inventory_only = {"jewelry_item": {"products": [{"category": "necklace", "item_count": 1}]}}
    with patch("app.core.image_processing.content_validation.httpx.Client") as vision, patch(
        "app.core.studio.routes.process_garment_pipeline"
    ) as pipeline:
        post = vision.return_value.__enter__.return_value.post
        post.return_value.json.side_effect = [
            {"choices": [{"message": {"content": json.dumps(result)}}]}
            for result in (inventory_only, fallback_result)
        ]
        response = TestClient(app).post("/api/generate-jewelry", data={"generation_mode": "cutout"}, files={
            "file": ("upload.png", photo_bytes(), "image/png"),
        })

    assert response.status_code == status
    assert post.call_count == 2
    pipeline.assert_not_called()


def test_cloth_api_rejects_jewelry_upload_and_category(monkeypatch):
    from fastapi.testclient import TestClient
    from app.main import app

    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    response = MagicMock()
    response.json.return_value = {"choices": [{"message": {"content": json.dumps({
        "subject": "jewelry",
        "face_visible": False,
        "excluded_subject": False,
        "confidence": 0.96,
        "product_evidence": "22K gold necklace with pendant",
    })}}]}

    with patch("app.core.image_processing.content_validation.httpx.Client") as client, patch("app.core.studio.routes.process_garment_pipeline") as pipeline:
        client.return_value.__enter__.return_value.post.return_value = response
        res = TestClient(app).post("/api/generate-cloth", files={"file": ("necklace.png", photo_bytes(), "image/png")})
        assert res.status_code == 422
        assert "Jewelry detected" in res.json()["detail"]
        pipeline.assert_not_called()

        res_cat = TestClient(app).post(
            "/api/generate-cloth",
            files={"file": ("item.png", photo_bytes(), "image/png")},
            data={"target_garment": "necklace"},
        )
        assert res_cat.status_code == 422
        assert "/api/generate-jewelry" in res_cat.json()["detail"]
        pipeline.assert_not_called()


def test_jewelry_api_rejects_cloth_upload_and_category(monkeypatch):
    from fastapi.testclient import TestClient
    from app.main import app

    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    response = MagicMock()
    response.json.return_value = {"choices": [{"message": {"content": json.dumps({
        "subject": "garment",
        "face_visible": False,
        "excluded_subject": False,
        "confidence": 0.97,
        "product_evidence": "Cotton button-down shirt",
    })}}]}

    with patch("app.core.image_processing.content_validation.httpx.Client") as client, patch("app.core.studio.routes.process_garment_pipeline") as pipeline:
        client.return_value.__enter__.return_value.post.return_value = response
        res = TestClient(app).post(
            "/api/generate-jewelry", data={"generation_mode": "cutout"},
            files={"file": ("shirt.png", photo_bytes(), "image/png")},
        )
        assert res.status_code == 422
        assert "Clothing/garment detected" in res.json()["detail"]
        pipeline.assert_not_called()

        res_cat = TestClient(app).post(
            "/api/generate-jewelry",
            files={"file": ("item.png", photo_bytes(), "image/png")},
            data={"jewelry_type": "dress"},
        )
        assert res_cat.status_code == 422
        assert "/api/generate-cloth" in res_cat.json()["detail"]
        pipeline.assert_not_called()


def test_jewelry_batch_generates_one_output_per_upload_in_order():
    from fastapi.testclient import TestClient
    from app.main import app

    def generate(*, image_bytes, job_id, **kwargs):
        category = "jewelry_set" if image_bytes == b"matching-set" else "ring"
        return {"garments": [{"category": category, "url": f"/api/outputs/{job_id}_{category}.png"}]}

    photos = [b"matching-set", b"ring-1", b"ring-2", b"ring-3", b"ring-4"]
    uploads = [("files", (f"{index}.png", photo, "image/png")) for index, photo in enumerate(photos)]
    client = TestClient(app)
    with patch("app.core.studio.routes.load_image_bytes", return_value=Image.new("RGB", (32, 32))), patch(
        "app.core.studio.routes.analyze_jewelry_and_build_prompts", return_value={"prompt": "Studio jewelry"}
    ) as prepare_prompt, patch("app.core.studio.routes.process_garment_pipeline", side_effect=generate) as pipeline:
        res = client.post("/api/generate-jewelry", data={"generation_mode": "cutout"}, files=uploads)
        assert res.status_code == 200
        assert prepare_prompt.call_count == len(photos)
        assert [call.kwargs["image_bytes"] for call in pipeline.call_args_list] == photos
        payload = res.json()
        assert payload["total_garments"] == len(photos)
        assert [item["category"] for item in payload["garments"]] == ["jewelry_set"] + ["ring"] * 4
        assert [item["garment_id"] for item in payload["garments"]] == [
            f"jewelry_{index:03d}" for index in range(1, len(photos) + 1)
        ]
        assert all(payload["job_id"] in item["output_png_url"] for item in payload["garments"])

        pipeline.reset_mock()
        direct = client.post("/api/generate-jewelry", files=uploads, data={"response_format": "image_direct"})
        assert direct.status_code == 400
        pipeline.assert_not_called()


def test_jewelry_vision_builds_one_prompt_for_matching_set(monkeypatch):
    from app.core.studio.prompts import analyze_jewelry_and_build_prompts

    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    with patch("app.core.studio.prompts.httpx.Client") as client:
        post = client.return_value.__enter__.return_value.post
        item = {
            "category": "jewelry_set",
            "item_count": 3,
            "piece_descriptor": "one gold necklace and two matching earrings",
            "jewelry_description": "Gold floral necklace and two matching floral drop earrings",
        }
        post.return_value.json.return_value = {"choices": [{"message": {"content": json.dumps(item)}}]}
        plan = analyze_jewelry_and_build_prompts(Image.new("RGB", (32, 32)), jewelry_type="necklace")

    assert plan["category"] == "jewelry_set"
    assert plan["item_count"] == 3
    assert "one gold necklace and two matching earrings" in plan["prompt"]
    vision_content = post.call_args.kwargs["json"]["messages"][1]["content"]
    assert sum(part["type"] == "image_url" for part in vision_content) == 1


def test_removed_legacy_endpoints_return_404():
    from fastapi.testclient import TestClient
    from app.main import app

    client = TestClient(app)
    for removed in ("/api/background-removal", "/api/generate-garment", "/api/jewelry-studio"):
        res = client.post(removed, files={"file": ("item.png", photo_bytes(), "image/png")})
        assert res.status_code == 404


def test_pipeline_strict_separation_guards():
    from app.core.studio.pipeline import process_garment_pipeline
    from app.core.studio.prompts import analyze_garment_and_build_prompts

    raw = photo_bytes()
    with pytest.raises(ValueError, match="Jewelry categor"):
        process_garment_pipeline(image_bytes=raw, target_garment="necklace", force_jewelry=False)

    with pytest.raises(ValueError, match="Cloth pipeline accepts 1 image"):
        process_garment_pipeline(image_bytes=[raw, raw], target_garment="all", force_jewelry=False)

    with pytest.raises(ValueError, match="Clothing category"):
        process_garment_pipeline(image_bytes=raw, target_garment="dress", force_jewelry=True)

    with pytest.raises(ValueError, match="Jewelry categories are not supported"):
        analyze_garment_and_build_prompts(Image.new("RGB", (32, 32)), target_garment="ring", allow_jewelry=False)


def test_qwen_image_rejects_jewelry(monkeypatch):
    from fastapi.testclient import TestClient
    from app.main import app

    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("QWEN_REMOTE_URL", "http://127.0.0.1:8001")
    response = MagicMock()
    response.json.return_value = {"choices": [{"message": {"content": json.dumps({
        "subject": "jewelry",
        "face_visible": False,
        "excluded_subject": False,
        "confidence": 0.95,
        "product_evidence": "Gold diamond ring",
    })}}]}

    with patch("app.core.image_processing.content_validation.httpx.Client") as client, patch("app.core.studio.direct_cloth.generate_image_via_flux1") as gpu:
        client.return_value.__enter__.return_value.post.return_value = response
        res = TestClient(app).post(
            "/api/qwen-image",
            files={"original_image": ("ring.png", photo_bytes(), "image/png")},
        )
        assert res.status_code == 422
        assert "Jewelry detected" in res.json()["detail"]
        gpu.assert_not_called()

        res_cat = TestClient(app).post(
            "/api/qwen-image",
            files={"original_image": ("item.png", photo_bytes(), "image/png")},
            data={"target_garment": "earrings"},
        )
        assert res_cat.status_code == 422
        gpu.assert_not_called()


def test_prompt_generator_rejects_jewelry_only_vision_output(monkeypatch):
    from app.core.studio.prompts import analyze_garment_and_build_prompts

    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    response = MagicMock()
    response.json.return_value = {"choices": [{"message": {"content": json.dumps({
        "garments": [{
            "category": "necklace",
            "recognized_label": "Gold Necklace",
            "garment_description": "22K gold necklace",
        }]
    })}}]}
    with patch("app.core.studio.prompts.httpx.Client") as client:
        client.return_value.__enter__.return_value.post.return_value = response
        with pytest.raises(ValueError, match="Jewelry detected in Cloth pipeline"):
            analyze_garment_and_build_prompts(Image.new("RGB", (64, 64)), target_garment="all", allow_jewelry=False)


def test_cloth_idempotency_key_reuses_stable_job_id_across_retries(monkeypatch):
    from fastapi.testclient import TestClient
    from app.main import app

    monkeypatch.setenv("MONGODB_ENVIRONMENT", "disabled")
    result = {
        "success": True, "status": "success", "job_id": "ignored-random-id",
        "total_garments": 1, "garments": [{"category": "pants", "url": "/api/outputs/item.png"}],
    }

    def run_pipeline(_request, callback, **kwargs):
        return callback(**kwargs)

    with (
        patch("app.core.studio.routes.content_validation.validate_image_subject", return_value={"requires_extraction": True}),
        patch("app.core.studio.routes.run_with_prompts", side_effect=run_pipeline),
        patch("app.core.studio.routes.process_garment_pipeline", return_value=result) as pipeline,
    ):
        client = TestClient(app)
        for _ in range(2):
            response = client.post(
                "/api/generate-cloth",
                headers={"Idempotency-Key": "wardrobe-item-1234567890abcdef"},
                files={"file": ("pants.png", photo_bytes(), "image/png")},
            )
            assert response.status_code == 200

    expected_job_id = hashlib.sha256(b"wardrobe-item-1234567890abcdef").hexdigest()[:10]
    assert [call.kwargs["job_id"] for call in pipeline.call_args_list] == [expected_job_id]
