from unittest.mock import patch

from app.core.ai_generation.tryon_stylist import build_qwen_tryon_prompt, plan_outfit_pose


def garment():
    return {"title": "Floor-length embroidered gown", "role": "full_outfit",
            "colors": "peach", "patterns_and_design": "flared skirt", "garment_length": "floor_length"}


def test_ai_pose_is_used_in_generation_prompt(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    response = {"stance": "Subtle quarter turn with balanced weight.",
                "arms_and_hands": "One hand gently supports the drape.",
                "head_and_expression": "A soft downward gaze.",
                "garment_drape": "Hem rests on floor, shoes covered.",
                "rationale": "Allows the embroidered skirt to remain visible."}
    with patch("app.core.ai_generation.tryon_stylist._call_openai_json", return_value=response) as ai:
        plan = plan_outfit_pose([garment()], [], pose_preference="traditional_graceful")
    assert plan["source"] == "ai_outfit_pose"
    assert "traditional_graceful" in ai.call_args.args[1]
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


def test_no_key_skips_ai(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with patch("app.core.ai_generation.tryon_stylist._call_openai_json") as ai:
        assert plan_outfit_pose([garment()], [])["source"] == "deterministic_fallback"
    ai.assert_not_called()
