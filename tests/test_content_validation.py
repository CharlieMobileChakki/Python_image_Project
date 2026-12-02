import io
import json
from unittest.mock import MagicMock, patch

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


def test_direct_endpoint_rejects_before_routing_or_gpu():
    from app.api.reconstruction import _run_qwen_pipeline_sync

    with patch("app.core.image_processing.content_validation.validate_image_subject", side_effect=HTTPException(422, "Unsupported")), patch("app.api.reconstruction.generate_garment_via_gpu") as gpu:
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

    with patch("app.core.image_processing.content_validation.validate_image_subject", side_effect=HTTPException(422, "No supported product detected")), patch("app.api.routes.process_garment_pipeline") as pipeline:
        response = TestClient(app).post(endpoint, files={"file": ("threads.png", photo_bytes(), "image/png")})
        assert response.status_code == 422
        assert response.json()["detail"] == "No supported product detected"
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

    with patch("app.core.image_processing.content_validation.httpx.Client") as client, patch("app.api.routes.process_garment_pipeline") as pipeline:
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

    with patch("app.core.image_processing.content_validation.httpx.Client") as client, patch("app.api.routes.process_garment_pipeline") as pipeline:
        client.return_value.__enter__.return_value.post.return_value = response
        res = TestClient(app).post("/api/generate-jewelry", files={"file": ("shirt.png", photo_bytes(), "image/png")})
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


def test_removed_legacy_endpoints_return_404():
    from fastapi.testclient import TestClient
    from app.main import app

    client = TestClient(app)
    for removed in ("/api/background-removal", "/api/generate-garment", "/api/jewelry-studio"):
        res = client.post(removed, files={"file": ("item.png", photo_bytes(), "image/png")})
        assert res.status_code == 404


def test_pipeline_strict_separation_guards():
    from app.core.pipeline.unified_pipeline import process_garment_pipeline
    from app.core.flow_b.prompt_generator import analyze_garment_and_build_prompts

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

    with patch("app.core.image_processing.content_validation.httpx.Client") as client, patch("app.api.reconstruction.generate_garment_via_gpu") as gpu:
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
    from app.core.flow_b.prompt_generator import analyze_garment_and_build_prompts

    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    response = MagicMock()
    response.json.return_value = {"choices": [{"message": {"content": json.dumps({
        "garments": [{
            "category": "necklace",
            "recognized_label": "Gold Necklace",
            "garment_description": "22K gold necklace",
        }]
    })}}]}
    with patch("app.core.flow_b.prompt_generator.httpx.Client") as client:
        client.return_value.__enter__.return_value.post.return_value = response
        with pytest.raises(ValueError, match="Jewelry detected in Cloth pipeline"):
            analyze_garment_and_build_prompts(Image.new("RGB", (64, 64)), target_garment="all", allow_jewelry=False)
