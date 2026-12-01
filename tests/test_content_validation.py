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
])
def test_semantic_gate(monkeypatch, subject, expected, face, code):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    response = MagicMock()
    response.json.return_value = {"choices": [{"message": {"content": json.dumps(
        {"subject": subject, "face_visible": face})}}]}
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
