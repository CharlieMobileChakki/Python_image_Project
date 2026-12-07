from unittest.mock import patch

from PIL import Image

from app.core.ai_generation.tryon_stylist import _determine_dynamic_pose
from app.core.ai_generation.tryon_stylist import build_qwen_tryon_prompt
from app.core.ai_generation.tryon_stylist import review_tryon_face
from app.core.pipeline.virtual_tryon import prepare_face_identity_ref


def test_auto_pose_varies_without_inventing_garments_or_props():
    garments = [{"title": "Narrow ankle-length skirt", "role": "bottom"}]
    poses = [_determine_dynamic_pose("female", "casual", garments, [], pose_variant=index)
             for index in range(4)]
    assert len(set(poses)) == 4
    assert all("Narrow ankle-length skirt" in pose for pose in poses)
    assert all("only if visibly present" in pose for pose in poses)
    assert all("face near frontal" in pose for pose in poses)


def test_dark_identity_reference_keeps_original_central_skin_pixels():
    source = Image.new("RGB", (600, 600), (60, 40, 30))
    reference = prepare_face_identity_ref(source, [200, 200, 800, 800])
    assert reference.getpixel((reference.width // 2, reference.height // 2)) == (60, 40, 30)


def test_complete_gown_with_dupatta_stays_complete_outfit():
    garment = {
        "role": "full_outfit", "title": "Peach Anarkali gown with dupatta",
        "colors": "peach and gold", "patterns_and_design": "floor-length flared skirt with gold border",
        "fabric_texture": "woven floral fabric", "has_logo": False,
    }
    prompt, count = build_qwen_tryon_prompt("Original smiling person", [garment], [], avatar_gender="female")
    assert count == 2
    assert "Dress the model's full_outfit" in prompt
    assert "Drape the authentic Peach Anarkali" not in prompt
    assert "traditional knee-length or calf-length tunic" not in prompt
    assert "DEFAULT LOWER GARMENT" not in prompt
    assert "Keep both hands empty" in prompt
    assert "handbag" not in prompt.lower()
    assert "floor-length gown must not become a calf-length dress" in prompt


def test_floor_length_gown_bag_and_shoes_have_explicit_reference_inventory():
    garment = {
        "role": "full_outfit", "title": "Peach embroidered gown with dupatta",
        "garment_length": "floor_length", "colors": "peach",
        "patterns_and_design": "gold floral embroidery and wide flared skirt",
        "drape_details": "long sheer dupatta with gold border", "has_logo": False,
    }
    accessories = [
        {"title": "Beige handbag", "accessory_type": "handbag", "body_placement": "on shoulder", "design_details": "gold chain strap"},
        {"title": "Gold sandals", "accessory_type": "shoes", "body_placement": "on feet", "design_details": "embroidered straps"},
    ]
    prompt, count = build_qwen_tryon_prompt("Original person", [garment], accessories)
    assert count == 4
    assert "<image2>: wear Peach embroidered gown" in prompt
    assert "hem level=floor_length" in prompt
    assert "<image3>: MUST visibly wear/carry Beige handbag" in prompt
    assert "<image4>: wear Gold sandals beneath the floor-length hem" in prompt
    assert "fully visible on both feet" not in prompt
    assert "chin gently lowered" in prompt
    assert "Do not shorten clothing to expose shoes" in prompt
    assert "Unbranded does NOT mean plain fabric" in prompt
    assert "no embroidery patch" not in prompt


def test_knee_length_dress_does_not_hide_shoes_or_assume_floor_length():
    from app.core.ai_generation.tryon_stylist import _has_floor_length_garment

    garment = {"role": "full_outfit", "title": "Anarkali dress", "garment_length": "knee_length",
               "colors": "blue", "patterns_and_design": "knee-length flared dress", "has_logo": False}
    assert not _has_floor_length_garment([garment])
    prompt, _ = build_qwen_tryon_prompt("Person", [garment], [])
    assert "FLOOR-LENGTH HEM PRIORITY" not in prompt
    assert "Leave uncovered feet bare if they are in frame" in prompt


def test_floor_length_pose_varies_while_preserving_the_source_expression():
    garment = {"title": "Floor-length evening dress", "role": "full_outfit"}
    poses = [_determine_dynamic_pose("female", "formal", [garment], [], pose_variant=index)
             for index in range(4)]
    assert len(set(poses)) == 4
    assert all("source expression" in pose for pose in poses)
    assert all("preserving facial structure" in pose for pose in poses)


def test_seedream_tryon_prompt_keeps_the_whole_photographic_face_and_outfit_in_frame():
    garment = {"title": "Floor-length evening dress", "role": "full_outfit", "colors": "blue",
               "patterns_and_design": "floor-length skirt"}
    prompt, count = build_qwen_tryon_prompt("Person with a closed-lip smile", [garment], [], compact=True)
    assert count == 2
    assert "Keep the entire head and face in frame" in prompt
    assert "chin clearly readable" in prompt
    assert "Preserve the source expression, lip position and teeth visibility" in prompt
    assert "Avoid cartoon contours, painted skin, CGI" in prompt
    assert "complete selected outfit and accessories" in prompt
    assert "FLOOR-LENGTH HEM PRIORITY" in prompt


def test_tryon_face_review_checks_the_full_look_and_its_face_detail(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    source = Image.new("RGB", (250, 250), "navy")
    generated = Image.new("RGB", (600, 800), "blue")
    with (
        patch("app.core.avatar.avatar_cropper.detect_face_bbox_yunet", return_value=(240, 60, 360, 240)),
        patch("app.core.ai_generation.tryon_stylist._call_openai_json",
              return_value={"decision": "face_not_clear"}) as review,
    ):
        assert review_tryon_face(source, generated) == "face_not_clear"
    instructions, images = review.call_args.args[:2]
    assert "forehead, sides, eyes, mouth or chin are cut off" in instructions
    assert sum(part["type"] == "image_url" for part in images) == 3
    assert "Use the full frame to judge visibility and clipping" in images[-2]["text"]


def test_tryon_rejects_face_cut_off_at_the_frame_edge_before_vision(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    source = Image.new("RGB", (250, 250), "navy")
    generated = Image.new("RGB", (600, 800), "blue")
    with (
        patch("app.core.avatar.avatar_cropper.detect_face_bbox_yunet", return_value=(240, 0, 360, 140)),
        patch("app.core.ai_generation.tryon_stylist._call_openai_json") as review,
    ):
        assert review_tryon_face(source, generated) == "face_not_clear"
    review.assert_not_called()


def test_unknown_length_does_not_request_default_black_shoes():
    garment = {"title": "Embroidered outfit", "role": "full_outfit", "colors": "peach",
               "patterns_and_design": "flared skirt", "garment_length": "unknown"}
    prompt, _ = build_qwen_tryon_prompt("Person", [garment], [])
    assert "HEM LENGTH UNCERTAIN" in prompt
    assert "Complete the look with clean understated neutral/black footwear" not in prompt


def test_missing_length_rechecks_image_and_preserves_components():
    from unittest.mock import patch
    from app.core.ai_generation.tryon_stylist import _analyze_garment_single

    initial = {"role": "full_outfit", "title": "Embroidered dress with dupatta",
               "patterns_and_design": "flared skirt", "garment_length": "unknown"}
    recheck = {"garment_length": "floor_length", "length_evidence": "Long skirt extends to ground",
               "included_components": ["dress", "dupatta"], "drape_details": "Long gold-bordered drape"}
    entry = {"index": 0, "image": Image.new("RGB", (64, 64)), "filename": "dress.png", "role_hint": "auto"}
    with patch("app.core.ai_generation.tryon_stylist._call_openai_json", side_effect=[initial, recheck]) as ai:
        result = _analyze_garment_single(entry, 1, "test", "vision", "https://example.invalid")
    assert ai.call_count == 2
    assert result["garment_length"] == "floor_length"
    assert result["included_components"] == ["dress", "dupatta"]
    prompt, _ = build_qwen_tryon_prompt("Person", [result], [])
    assert "FLOOR-LENGTH HEM PRIORITY" in prompt
