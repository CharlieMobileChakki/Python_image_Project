from __future__ import annotations

import base64
from io import BytesIO
import json
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient
import pytest
from PIL import Image

from app.core.flow_b import qwen_client
from app.core.pipeline import unified_pipeline


def png(image: Image.Image) -> bytes:
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def test_jewelry_endpoint_prepares_one_prompt_and_generates_with_qwen(monkeypatch, tmp_path):
    from app.main import app

    reference = Image.new("RGB", (1300, 1000), (171, 117, 68))
    output = Image.new("RGB", (2048, 2048), (240, 238, 233))
    generation = Mock(return_value=(output, {
        "model": "Qwen/Qwen-Image-2.1-Turbo",
        "conditioning_applied": True,
    }))
    inventory = {
        "subject": "jewelry",
        "face_visible": False,
        "excluded_subject": False,
        "confidence": 0.98,
        "product_evidence": "Beaded necklace and two matching earrings",
        "jewelry_item": {
            "category": "jewelry_set",
            "item_count": 3,
            "visible_piece_types": ["necklace", "earrings"],
            "piece_descriptor": "one necklace and two matching earrings",
            "jewelry_description": "Rows of gold beads with an ivory pearl fringe",
            "display_plan": "Keep the jewelry flat on the tabletop as in the source.",
        },
    }
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.delenv("QWEN_JEWELRY_STEPS", raising=False)
    monkeypatch.setattr(unified_pipeline, "generate_garment_via_gpu", generation)
    monkeypatch.setattr(unified_pipeline, "OUTPUT_DIR", tmp_path)
    with patch("app.core.image_processing.content_validation.httpx.Client") as vision:
        post = vision.return_value.__enter__.return_value.post
        post.return_value.json.return_value = {"choices": [{"message": {"content": json.dumps(inventory)}}]}
        response = TestClient(app).post(
            "/api/generate-jewelry", files={"files": ("set.png", png(reference), "image/png")}
        )

    assert response.status_code == 200
    post.assert_called_once()
    assert post.call_args.args[0].endswith("/chat/completions")
    generation.assert_called_once()
    params = generation.call_args.kwargs
    assert params["reference_image"].size == reference.size
    assert params["reference_image"].tobytes() == reference.tobytes()
    assert "one necklace and two matching earrings together" in params["prompt"]
    assert "ivory pearl fringe" in params["prompt"]
    assert params["prompt"].startswith("Photograph the jewelry mounted on a clearly visible upright matte ivory display stand.")
    assert "drape the necklace around both shoulders" in params["prompt"]
    assert "Mount the confirmed earrings upright above the necklace on the same bust" in params["prompt"]
    assert "No flat lay, overhead view" in params["prompt"]
    assert "Keep the jewelry flat on the tabletop" not in params["prompt"]
    assert (params["width"], params["height"]) == (2048, 2048)
    assert params["steps"] == 8
    assert params["guidance_scale"] == 1.0
    assert params["preserve_reference"] is True
    item, = response.json()["garments"]
    assert item["category"] == "jewelry_set"
    assert item["detected_item_count"] == 3
    assert item["engine"] == "Qwen/Qwen-Image-2.1-Turbo"
    output_path, = tmp_path.iterdir()
    with Image.open(output_path) as saved:
        assert saved.size == output.size
        assert saved.tobytes() == output.tobytes()


def test_necklace_only_prompt_uses_plain_bust_without_companions():
    from app.core.flow_b.prompt_generator import _build_final_jewelry_prompt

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


def test_jewelry_rejects_non_native_gpu_image(monkeypatch, tmp_path):
    source = Image.new("RGB", (64, 64), "white")
    monkeypatch.setattr(unified_pipeline, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(unified_pipeline, "generate_garment_via_gpu", lambda **_: (source, {}))
    with pytest.raises(RuntimeError, match="native 2048x2048"):
        unified_pipeline.execute_jewelry_studio_pipeline(
            source, "test-job", jewelry_plan={"category": "ring", "prompt": "Stage the ring."}
        )
    assert not list(tmp_path.iterdir())
