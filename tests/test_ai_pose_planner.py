from unittest.mock import patch

from PIL import Image

from app.core.ai_generation.tryon_stylist import build_qwen_tryon_prompt, plan_outfit_pose


def garment():
    return {"title": "Floor-length embroidered gown", "role": "full_outfit",
            "colors": "peach", "patterns_and_design": "flared skirt", "garment_length": "floor_length"}


def candidate(stance="Subtle quarter turn with balanced weight.", reconstruction=False):
    return {"stance": stance,
                "arms_and_hands": "One hand gently supports the drape.",
                "head_and_expression": "A soft downward gaze.",
                "camera_and_light": "Match the source's elevated camera and diffuse side light.",
                "garment_drape": "Hem rests on floor, shoes covered.",
                "rationale": "Allows the embroidered skirt to remain visible.",
                "requires_face_reconstruction": reconstruction,
                "scores": dict.fromkeys(("identity", "face_angle", "head_alignment", "outfit_suitability",
                                         "garment_visibility", "anatomy", "professional_appearance", "diversity"), 5)}


def test_ai_pose_is_used_in_generation_prompt(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    response = candidate()
    rejected = candidate("Extreme head turn", reconstruction=True)
    diagnostics = {}
    with patch("app.core.ai_generation.tryon_stylist._call_openai_json",
               return_value={"candidates": [rejected, response, candidate("Relaxed staggered stance")]}) as ai:
        plan = plan_outfit_pose([garment()], [], pose_preference="traditional_graceful",
                                portrait_profile={"face_angle": "Slight upward tilt"}, pose_diagnostics=diagnostics)
        assert ai.call_count == 1
        alternate = plan_outfit_pose([garment()], [], pose_variant=1)
    assert plan["source"] == "ai_outfit_pose"
    assert "traditional_graceful" in ai.call_args_list[0].args[1]
    assert "Slight upward tilt" in ai.call_args_list[0].args[1]
    assert not diagnostics["candidates"][0]["eligible"]
    assert "Relaxed staggered stance" in alternate["direction"]
    prompt, _ = build_qwen_tryon_prompt("Person", [garment()], [], pose_direction=plan["direction"])
    assert response["stance"] in prompt
    assert response["head_and_expression"] in prompt
    assert "FLOOR-LENGTH HEM PRIORITY" in prompt


def test_bad_ai_plan_uses_fallback(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    with patch("app.core.ai_generation.tryon_stylist._call_openai_json", return_value={"stance": "Incomplete"}):
        result = plan_outfit_pose([garment()], [])
    assert result["source"] == "deterministic_fallback"
    assert result["direction"]


def test_pose_reference_guides_ranking_without_overriding_identity(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    compatible = candidate("Grounded quarter-turn stance.")
    compatible["scores"]["reference_match"] = 4
    unsafe = candidate("Turn the face away from the camera.", reconstruction=True)
    unsafe["scores"]["reference_match"] = 5
    alternate = candidate("Relaxed front-facing stance.")
    alternate["scores"]["reference_match"] = 1
    with patch("app.core.ai_generation.tryon_stylist._call_openai_json",
               side_effect=[{"pose_cues": "Weight on the rear leg."},
                            {"candidates": [unsafe, alternate, compatible]}]) as ai:
        plan = plan_outfit_pose([garment()], [], pose_reference=Image.new("RGB", (40, 80)))
    assert compatible["stance"] in plan["direction"]
    instruction, content = ai.call_args_list[0].args[:2]
    assert "Ignore the reference person's face" in instruction
    assert content[1]["type"] == "image_url"
    assert "Weight on the rear leg." in ai.call_args_list[1].args[1]


def test_no_key_skips_ai(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with patch("app.core.ai_generation.tryon_stylist._call_openai_json") as ai:
        assert plan_outfit_pose([garment()], [])["source"] == "deterministic_fallback"
    ai.assert_not_called()
