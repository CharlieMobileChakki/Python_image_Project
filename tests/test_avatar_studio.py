"""Unit tests for AI Stylized Avatar Profile Picture Generator ("Avatar Studio")."""
from __future__ import annotations

from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image

from app.core.avatar import (
    analyze_avatar_identity,
    build_avatar_stylized_prompt,
    crop_bust_up_portrait,
    detect_face_bbox_yunet,
    process_avatar_pipeline,
    resolve_halo_and_doodle,
)
from app.main import STATIC_DIR, app as main_app
from app.schemas import AvatarGenerationResponse, AvatarIdentityFeatures


def _create_synthetic_test_photo(width: int = 600, height: int = 800) -> Image.Image:
    """Create a synthetic portrait photo with distinct face and shoulders."""
    arr = np.full((height, width, 3), 200, dtype=np.uint8)
    arr[: int(height * 0.4), :] = [180, 210, 235]
    arr[int(height * 0.5):, int(width * 0.15): int(width * 0.85)] = [30, 40, 70]
    cy, cx = int(height * 0.32), int(width * 0.5)
    y_idx, x_idx = np.ogrid[:height, :width]
    mask = ((x_idx - cx) / 100.0) ** 2 + ((y_idx - cy) / 130.0) ** 2 <= 1.0
    arr[mask] = [230, 190, 160]
    return Image.fromarray(arr, mode="RGB")


def _image_to_jpeg_bytes(img: Image.Image) -> bytes:
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


class TestAvatarStudio(unittest.TestCase):
    """Test suite for Avatar Studio cropping, prompt generation, pipeline, and API endpoint."""

    def test_crop_bust_up_portrait_proportions(self):
        """Verify bust-up portrait crop preserves head and upper torso centered."""
        img = _create_synthetic_test_photo(600, 800)
        # 1. With vision face_box_2d [ymin, xmin, ymax, xmax] (0..1000 scale)
        cropped_vision = crop_bust_up_portrait(img, face_box_2d=[160, 330, 480, 670], target_size=1024)
        self.assertIsInstance(cropped_vision, Image.Image)
        self.assertEqual(cropped_vision.mode, "RGB")
        self.assertGreaterEqual(cropped_vision.width, 200)
        self.assertGreaterEqual(cropped_vision.height, 200)

        # 2. With fallback / automated detection
        cropped_auto = crop_bust_up_portrait(img, face_box_2d=None, target_size=1024)
        self.assertIsInstance(cropped_auto, Image.Image)
        self.assertGreaterEqual(cropped_auto.width, 200)

    def test_resolve_halo_and_doodle(self):
        """Verify halo color and doodle accent resolution logic."""
        halo, doodle = resolve_halo_and_doodle(
            {"gender": "female", "recommended_halo_color": "lavender", "recommended_doodle": "heart"}, "auto", "auto",
        )
        self.assertEqual(halo["name"], "lavender")
        self.assertIn("heart", doodle)

        halo_m, doodle_m = resolve_halo_and_doodle({"gender": "male", "recommended_halo_color": "soft_blue"}, "auto", "auto")
        self.assertEqual(halo_m["name"], "soft_blue")
        self.assertEqual(doodle_m, "")

        halo_exp, doodle_exp = resolve_halo_and_doodle({"gender": "female"}, "mint_green", "sparks")
        self.assertEqual(halo_exp["name"], "mint_green")
        self.assertIn("sparkle", doodle_exp)

    @patch("app.core.avatar.avatar_cropper.detect_face_bbox_yunet", return_value=None)
    def test_invalid_face_box_keeps_full_source_when_detection_fails(self, detect_face):
        image = _create_synthetic_test_photo(600, 800)
        image.putpixel((599, 799), (255, 0, 0))

        cropped = crop_bust_up_portrait(image, face_box_2d=[100, "200", 550, 800])

        detect_face.assert_called_once_with(image)
        self.assertEqual(cropped.size, image.size)
        self.assertEqual(cropped.getpixel((599, 799)), (255, 0, 0))

    def test_build_avatar_stylized_prompt_male_suit_glasses(self):
        """Verify prompt construction for an avatar with suit, tie, glasses and sparks."""
        avatar_info = {
            "gender": "male",
            "expression": "confident subtle smile",
            "hair_details": "thick voluminous dark styled textured hair with fringe",
            "eyewear": "thin rectangular wireframe eyeglasses",
            "facial_hair": "neat dark moustache and light chin stubble",
            "upper_garment": "black tailored suit blazer, white collared shirt, vibrant red necktie, and pocket square",
            "distinctive_features": None,
            "recommended_halo_color": "soft_blue",
            "recommended_doodle": "sparks",
        }
        prompt, halo, doodle = build_avatar_stylized_prompt(
            avatar_info=avatar_info,
            style="vector_art",
            halo_color="soft_blue",
            doodle_accent="sparks",
        )

        self.assertEqual(halo, "soft_blue")
        self.assertEqual(doodle, "sparks")
        self.assertIn("AVATAR PORTRAIT", prompt)
        self.assertIn("EXACT FACIAL LIKENESS MANDATE", prompt)
        self.assertIn("MANDATORY EYEWEAR LOCK", prompt)
        self.assertIn("thin rectangular wireframe eyeglasses", prompt)
        self.assertIn("red necktie", prompt)
        self.assertIn("circular disc badge", prompt)
        self.assertIn("sparkle star doodles", prompt)
        self.assertIn("ABSOLUTELY NO ARTIFICIAL FACIAL SLIMMING", prompt)
        self.assertIn("clear iris, hair, eyebrow and facial detail", prompt)

    def test_hanging_glasses_on_shirt_bans_glasses_on_face(self):
        """Verify reading glasses on shirt collar/placket strictly bans eyeglasses on face."""
        avatar_info = {
            "gender": "male",
            "expression": "warm gentle smile",
            "hair_details": "salt-and-pepper cropped hair",
            "eyewear": "reading glasses hanging from shirt collar",
            "glasses_hanging_on_shirt": True,
            "facial_hair": "clean shaven",
            "skin_tone_and_complexion": "medium wheatish Indian skin tone",
            "upper_garment": "light blue floral shirt",
            "distinctive_features": None,
            "recommended_halo_color": "soft_blue",
            "recommended_doodle": "sparks",
        }
        prompt, halo, doodle = build_avatar_stylized_prompt(avatar_info)
        self.assertIn("STRICT EYEWEAR BAN (ZERO GLASSES ON FACE)", prompt)
        self.assertIn("Never invent frames or move eyewear", prompt)
        self.assertNotIn("MANDATORY EYEWEAR LOCK", prompt)

    def test_realistic_avatar_respects_explicit_absence_of_eyewear(self):
        prompt, _, _ = build_avatar_stylized_prompt({
            "eyewear_on_face": False,
            "eyewear": "wireframe glasses",
        })
        self.assertIn("Photorealistic studio profile photograph", prompt)
        self.assertIn("unobstructed eyes and a bare nose bridge", prompt)
        self.assertNotIn("wireframe glasses", prompt)

    def test_realistic_avatar_allows_gentle_pose_and_lighting_edits_with_expression_lock(self):
        prompt, halo, doodle = build_avatar_stylized_prompt(
            {"gender": "female", "recommended_halo_color": "blush_pink", "recommended_doodle": "heart"},
            doodle_accent="auto",
            custom_prompt="use a softer halo",
        )
        self.assertEqual((halo, doodle), ("blush_pink", "heart"))
        self.assertIn("Use <image1> as the authority for the person's face and expression", prompt)
        self.assertIn("original eye size and shape", prompt)
        self.assertIn("lip position and tooth visibility exactly as photographed", prompt)
        self.assertIn("gently level the framing and make the shoulders more upright", prompt)
        self.assertIn("natural slight shoulder turn", prompt)
        self.assertIn("soft directional portrait lighting", prompt)
        self.assertIn("keep the source pose", prompt)
        self.assertIn("small heart accent on the circle", prompt)
        self.assertIn("Optional background preference: use a softer halo", prompt)
        self.assertIn("Keep decorative styling behind the person", prompt)
        for cue in ("digital strokes", "vector lines", "character portrait", "CLOSED-LIP MOUTH LOCK"):
            self.assertNotIn(cue, prompt)

    def test_crown_requests_and_legacy_auto_recommendations_use_plain_halo(self):
        for style in ("realistic", "vector_art"):
            for selection in ("crown", "auto", "none"):
                with self.subTest(style=style, selection=selection):
                    prompt, halo, accent = build_avatar_stylized_prompt(
                        {"recommended_halo_color": "soft_blue", "recommended_doodle": "crown"},
                        style=style,
                        doodle_accent=selection,
                    )
                    self.assertEqual((halo, accent), ("soft_blue", "none"))
                    self.assertIn("plain and undecorated", prompt)
                    self.assertIn("backdrop free of crown icons", prompt)
        self.assertEqual(build_avatar_stylized_prompt({"recommended_doodle": "heart"})[2], "none")

    @patch("app.api.avatar.validate_and_read_image")
    def test_avatar_api_rejects_unknown_style_before_recognition(self, validate_image):
        with TestClient(main_app) as client:
            response = client.post(
                "/api/generate-avatar",
                files={"file": ("portrait.jpg", _image_to_jpeg_bytes(_create_synthetic_test_photo()), "image/jpeg")},
                data={"style": "photo"},
            )
        self.assertEqual(response.status_code, 422)
        self.assertIn("Unsupported avatar style", response.json()["detail"])
        validate_image.assert_not_called()

    def test_build_avatar_stylized_prompt_female_floral_dress(self):
        """Verify prompt construction for feminine avatar with floral dress, bindi, and heart doodle."""
        avatar_info = {
            "gender": "female",
            "expression": "radiant warm smile showing upper teeth",
            "hair_details": "long silky straight-wavy dark hair parted in middle cascading past shoulders",
            "eyewear": None,
            "facial_hair": None,
            "upper_garment": "dark navy blue dress with yellow floral blossom print and square neckline",
            "distinctive_features": "small dark bindi between eyebrows",
            "recommended_halo_color": "periwinkle",
            "recommended_doodle": "heart",
        }
        prompt, halo, doodle = build_avatar_stylized_prompt(
            avatar_info=avatar_info,
            style="vector_art",
            halo_color="auto",
            doodle_accent="auto",
        )

        self.assertEqual(halo, "periwinkle")
        self.assertEqual(doodle, "heart")
        self.assertIn("dark navy blue dress with yellow floral blossom print", prompt)
        self.assertIn("small dark bindi between eyebrows", prompt)
        self.assertIn("outlined heart doodle", prompt)
        self.assertIn("periwinkle", prompt)

    def test_closed_lips_enforces_zero_teeth_prompt(self):
        """Verify closed-lip expression strictly bans exposed teeth in prompt."""
        avatar_info = {
            "gender": "male",
            "expression": "confident subtle smile with closed lips",
            "teeth_visible": False,
            "hair_details": "thick dark hair",
            "eyewear": None,
            "facial_hair": None,
            "skin_tone_and_complexion": "medium wheatish Indian skin tone",
            "upper_garment": "black tailored suit with red tie",
            "distinctive_features": None,
        }
        prompt, halo, doodle = build_avatar_stylized_prompt(avatar_info, style="vector_art")
        self.assertIn("STRICT CLOSED-LIP MOUTH LOCK (ABSOLUTELY ZERO TEETH VISIBLE)", prompt)
        self.assertIn("CRITICAL MANDATE: The character's mouth MUST BE CLOSED with lips resting naturally together!", prompt)
        self.assertIn("ABSOLUTELY DO NOT open the mouth, DO NOT expose teeth", prompt)
        self.assertIn("NO exposed teeth, NO open grinning mouth, NO visible teeth", prompt)
        self.assertNotIn("showing upper teeth", prompt)

    def test_open_mouth_teeth_visible_prompt(self):
        """Verify open mouth with visible teeth properly instructs renderer."""
        avatar_info = {
            "gender": "female",
            "expression": "warm broad smile showing upper teeth",
            "teeth_visible": True,
            "hair_details": "long dark hair",
            "eyewear": None,
            "facial_hair": None,
            "skin_tone_and_complexion": "fair complexion",
            "upper_garment": "navy blue floral dress",
            "distinctive_features": None,
        }
        prompt, halo, doodle = build_avatar_stylized_prompt(avatar_info, style="vector_art")
        self.assertIn("MOUTH & TEETH: The person in <image1> has an open smile showing teeth", prompt)
        self.assertNotIn("STRICT CLOSED-LIP MOUTH LOCK", prompt)
        self.assertNotIn("NO exposed teeth", prompt)

    def test_schema_serialization(self):
        """Verify Pydantic schemas validate correctly."""
        identity = AvatarIdentityFeatures(
            gender="male",
            expression="subtle smile",
            teeth_visible=False,
            hair_details="styled voluminous hair",
            eyewear="wireframe glasses",
            facial_hair="light stubble",
            skin_tone_and_complexion="medium wheatish Indian skin tone",
            upper_garment="black blazer with red tie",
            distinctive_features=None,
        )
        resp = AvatarGenerationResponse(
            status="success",
            success=True,
            job_id="avatar_test123",
            avatar_url="https://example.com/outputs/avatar_test123_avatar.png",
            style="vector_art",
            halo_color="soft_blue",
            doodle_accent="none",
            identity_features=identity,
            resolution="1024x1024",
            processing_time_sec=1.45,
            execution_time_ms=1450.0,
            engine="Qwen/Qwen-Image-2.1-Turbo",
        )
        dumped = resp.model_dump()
        self.assertEqual(dumped["status"], "success")
        self.assertEqual(dumped["identity_features"]["gender"], "male")
        self.assertFalse(dumped["identity_features"]["teeth_visible"])
        self.assertEqual(dumped["identity_features"]["skin_tone_and_complexion"], "medium wheatish Indian skin tone")
        self.assertEqual(dumped["resolution"], "1024x1024")

    @patch("app.core.avatar.avatar_pipeline.analyze_avatar_identity")
    @patch("app.core.avatar.avatar_pipeline.generate_image_via_flux1")
    def test_full_avatar_pipeline_execution(self, mock_gpu, mock_analyze):
        """Verify avatar generation uses a native 2K, lossless-reference render."""
        mock_analyze.return_value = {
            "gender": "male",
            "expression": "subtle smile",
            "hair_details": "styled voluminous dark hair",
            "eyewear": "thin rectangular wireframe eyeglasses",
            "facial_hair": "light stubble",
            "upper_garment": "black suit and red tie",
            "distinctive_features": None,
            "recommended_halo_color": "soft_blue",
            "recommended_doodle": "crown",
            "face_box_2d": [150, 300, 500, 700],
        }
        synthetic_result = Image.new("RGB", (2048, 2048), color=(250, 248, 245))
        mock_gpu.return_value = (synthetic_result, {"engine": "NVIDIA A40 Turbo", "gpu_name": "A40"})

        raw_bytes = _image_to_jpeg_bytes(_create_synthetic_test_photo(500, 600))
        result = process_avatar_pipeline(
            image_bytes=raw_bytes,
            style="vector_art",
            halo_color="soft_blue",
            doodle_accent="crown",
            include_base64=True,
            quality="high",
        )

        self.assertEqual(result["status"], "success")
        self.assertTrue(result["success"])
        self.assertTrue(result["avatar_url"].startswith("/outputs/"))
        self.assertTrue(result["avatar_url"].endswith(".png"))
        self.assertIsNotNone(result["avatar_base64"])
        self.assertTrue(result["avatar_base64"].startswith("data:image/png;base64,"))
        self.assertEqual(result["resolution"], "2048x2048")
        self.assertEqual(mock_gpu.call_args.kwargs["width"], 2048)
        self.assertEqual(result["halo_color"], "soft_blue")
        self.assertEqual(result["doodle_accent"], "none")
        mock_gpu.assert_called_once()

    def test_routes_registered_in_fastapi_openapi(self):
        """Verify endpoints are cleanly registered in FastAPI schema."""
        openapi = main_app.openapi()
        paths = openapi.get("paths", {})
        self.assertIn("/api/generate-avatar", paths)
        post_op = paths["/api/generate-avatar"].get("post", {})
        self.assertEqual(post_op.get("summary"), "Generate Avatar Profile Picture")

    def test_realistic_avatar_retries_only_when_visual_review_rejects_it(self):
        accepted = {"face_rendering": "photographic", "face_and_expression_preserved": True}
        illustrated = {"face_rendering": "illustrated", "face_and_expression_preserved": True}
        changed_expression = {"face_rendering": "photographic", "face_and_expression_preserved": False}
        source = _image_to_jpeg_bytes(_create_synthetic_test_photo())
        for reviews, raises in (
            ([accepted], False),
            ([illustrated, accepted], False),
            ([changed_expression, illustrated], True),
            ([{"face_rendering": "photographic"}], True),
        ):
            with self.subTest(reviews=reviews), TemporaryDirectory() as temp_path:
                output_dir = Path(temp_path)
                candidates = [Image.new("RGB", (1536, 1536), color) for color in ("red", "blue")]
                with (
                    patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"}),
                    patch("app.core.avatar.avatar_pipeline.OUTPUT_DIR", output_dir),
                    patch("app.core.avatar.avatar_pipeline.analyze_avatar_identity", return_value={}),
                    patch("app.core.avatar.avatar_pipeline.generate_image_via_flux1",
                          side_effect=[(candidate, {}) for candidate in candidates]) as generate,
                    patch("app.core.ai_generation.tryon_stylist._call_openai_json", side_effect=reviews) as review,
                ):
                    if raises:
                        with self.assertRaises(RuntimeError):
                            process_avatar_pipeline(source, style="realistic", job_id="review")
                        self.assertEqual(list(output_dir.iterdir()), [])
                    else:
                        result = process_avatar_pipeline(source, style="realistic", job_id="review")
                        self.assertTrue(result["diagnostics"]["portrait_style_verified"])
                        self.assertEqual(result["diagnostics"]["generation_attempts"], len(reviews))
                        with Image.open(output_dir / "review_avatar.png") as saved:
                            self.assertEqual(saved.getpixel((0, 0)), candidates[len(reviews) - 1].getpixel((0, 0)))

                self.assertEqual(generate.call_count, len(reviews))
                self.assertEqual(review.call_count, len(reviews))
                self.assertEqual([part["type"] for part in review.call_args.args[1]],
                                 ["text", "image_url", "text", "image_url"])
                if len(reviews) == 2:
                    first, correction = [call.kwargs for call in generate.call_args_list]
                    self.assertIs(correction["reference_image"], first["reference_image"])
                    self.assertIn("Correction for this render", correction["prompt"])

    def test_frontend_ui_avatar_studio_tab_integration(self):
        """Verify Avatar Studio workspace, controls, and script are integrated into Web UI."""
        index_html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
        self.assertIn("modeBtnAvatar", index_html)
        self.assertIn("avatarWorkspace", index_html)
        self.assertIn("avatarStyleSelect", index_html)
        self.assertIn("avatarHaloSelect", index_html)
        self.assertIn("avatarDoodleSelect", index_html)
        self.assertIn('<option value="none" selected>Clean Halo Only</option>', index_html)
        self.assertNotIn('<option value="crown">', index_html)
        self.assertIn("generateStylizedAvatar()", index_html)
        self.assertIn("/api/generate-avatar", index_html)
        self.assertIn("switchAvatarOutputView", index_html)


if __name__ == "__main__":
    unittest.main()
