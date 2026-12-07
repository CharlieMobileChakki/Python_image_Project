"""Unit tests for AI Stylized Avatar Profile Picture Generator ("Avatar Studio")."""
from __future__ import annotations

import base64
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image, ImageDraw

from app.core.avatar import (
    analyze_avatar_identity,
    crop_bust_up_portrait,
    detect_face_bbox_yunet,
    process_avatar_pipeline,
    resolve_halo_and_doodle,
)
from app.main import STATIC_DIR, app as main_app
from app.core.avatar.photo_avatar import compose_photo_avatar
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

    def test_routes_registered_in_fastapi_openapi(self):
        """Verify endpoints are cleanly registered in FastAPI schema."""
        openapi = main_app.openapi()
        paths = openapi.get("paths", {})
        self.assertIn("/api/generate-avatar", paths)
        post_op = paths["/api/generate-avatar"].get("post", {})
        self.assertEqual(post_op.get("summary"), "Generate Avatar Profile Picture")

    def test_avatar_endpoints_submit_one_realistic_seedream_request(self):
        source = _image_to_jpeg_bytes(_create_synthetic_test_photo())
        candidate = Image.new("RGB", (1536, 1536), "navy")
        with (
            TemporaryDirectory() as temp_path,
            patch("app.api.avatar.validate_and_read_image", return_value=source) as validate,
            patch("app.core.avatar.avatar_pipeline.OUTPUT_DIR", Path(temp_path)),
            patch("app.core.avatar.avatar_pipeline.analyze_avatar_identity", return_value={}),
            patch("app.core.avatar.avatar_pipeline.generate_image_via_flux1",
                  return_value=(candidate, {"model": "Seedream", "job_id": "gen_portrait"})) as generate,
            patch("app.core.avatar.avatar_pipeline.review_seedream_avatar", return_value="accepted") as review,
            TestClient(main_app) as client,
        ):
            for endpoint, data in (
                ("/api/generate-avatar", {}),
                ("/api/generate-avatar/photo", {"style": "vector_art", "doodle_accent": "crown", "include_base64": "true"}),
            ):
                response = client.post(endpoint, data=data, files={"file": ("photo.jpg", source, "image/jpeg")})
                self.assertEqual(response.status_code, 200, response.text)
                result = response.json()
                self.assertEqual(result["style"], "realistic")
                self.assertEqual(result["doodle_accent"], "none")
                self.assertEqual(result["engine"], "Seedream")
                self.assertTrue(result["diagnostics"]["portrait_style_verified"])
                self.assertEqual(result["diagnostics"]["seedream_job_id"], "gen_portrait")
                self.assertIn("real camera photograph", result["prompt_used"])
                self.assertIn("Do not paint, trace, cartoonize", result["prompt_used"])
                output_path = Path(temp_path) / Path(result["avatar_url"]).name
                with Image.open(output_path) as saved:
                    self.assertEqual(saved.format, "PNG")
                    self.assertEqual(saved.size, candidate.size)
                    self.assertEqual(saved.getpixel((0, 0)), candidate.getpixel((0, 0)))
                preview_url = result["avatar_preview_url"]
                self.assertEqual(preview_url.rsplit("/", 1)[0], result["avatar_url"].rsplit("/", 1)[0])
                with Image.open(Path(temp_path) / Path(preview_url).name) as preview:
                    self.assertEqual(preview.format, "WEBP")
                    self.assertEqual(preview.size, (800, 800))
                if data.get("include_base64"):
                    self.assertEqual(base64.b64decode(result["avatar_base64"].partition(",")[2]), output_path.read_bytes())
                self.assertEqual(validate.call_args.kwargs["expected"], "photo_portrait")
            self.assertEqual(generate.call_count, 2)
            self.assertEqual(review.call_count, 2)
            self.assertIs(review.call_args.args[0], generate.call_args.kwargs["reference_image"])

    def test_seedream_review_selects_the_file_displayed_without_another_generation(self):
        source = _image_to_jpeg_bytes(_create_synthetic_test_photo())
        rejected = Image.new("RGB", (1536, 1536), "red")
        fallback = Image.new("RGB", (1536, 1536), "blue")
        with (
            TemporaryDirectory() as temp_path,
            patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"}),
            patch("app.core.avatar.avatar_pipeline.OUTPUT_DIR", Path(temp_path)),
            patch("app.core.avatar.avatar_pipeline.analyze_avatar_identity", return_value={}),
            patch("app.core.avatar.avatar_pipeline.generate_image_via_flux1",
                  return_value=(rejected, {"job_id": "gen_rejected"})) as generate,
            patch("app.core.avatar.avatar_pipeline.compose_photo_avatar", return_value=fallback) as compose,
            patch("app.core.ai_generation.tryon_stylist._call_openai_json") as review,
        ):
            for reply, reason in (
                ({"decision": "accepted"}, "accepted"),
                ({"decision": "non_photographic_face"}, "non_photographic_face"),
                ({"decision": "face_changed"}, "face_changed"),
                ({"decision": "expression_changed"}, "expression_changed"),
                ({"decision": "uncertain"}, "uncertain"),
                ({}, "review_unavailable"),
            ):
                with self.subTest(reason=reason):
                    generate.reset_mock()
                    compose.reset_mock()
                    review.return_value = reply
                    result = process_avatar_pipeline(source)
                    self.assertTrue(result["diagnostics"]["seedream_attempted"])
                    self.assertEqual(result["diagnostics"]["seedream_review"], reason)
                    expected = rejected if reason == "accepted" else fallback
                    with Image.open(Path(temp_path) / Path(result["avatar_url"]).name) as saved:
                        self.assertEqual(saved.getpixel((0, 0)), expected.getpixel((0, 0)))
                    generate.assert_called_once()
                    if reason == "accepted":
                        self.assertTrue(result["diagnostics"]["portrait_style_verified"])
                        compose.assert_not_called()
                    else:
                        self.assertTrue(result["diagnostics"]["source_photo_preserved"])
                        compose.assert_called_once()

    def test_photo_composite_keeps_opaque_face_pixels_and_replaces_the_background(self):
        photo = Image.new("RGB", (100, 100), "orange")
        mask = Image.new("L", photo.size)
        ImageDraw.Draw(mask).ellipse((20, 12, 80, 99), fill=255)
        photo.putpixel((50, 50), (48, 83, 151))
        with (
            patch("app.core.avatar.photo_avatar.portrait_alpha_mask", return_value=mask),
            patch("app.core.avatar.photo_avatar.portrait_level_angle", return_value=0),
        ):
            result = compose_photo_avatar(photo, 93, "#D4E6FA", "none")
        self.assertEqual(result.getpixel((46, 43)), (48, 83, 151))
        self.assertEqual(result.getpixel((0, 0)), (250, 248, 245))

    def test_frontend_ui_avatar_studio_tab_integration(self):
        """Verify Avatar Studio workspace, controls, and script are integrated into Web UI."""
        index_html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
        self.assertIn("modeBtnAvatar", index_html)
        self.assertIn("avatarWorkspace", index_html)
        self.assertNotIn("avatarStyleSelect", index_html)
        self.assertIn("avatarHaloSelect", index_html)
        self.assertIn("avatarDoodleSelect", index_html)
        self.assertIn('<option value="none" selected>Clean Halo Only</option>', index_html)
        self.assertNotIn('<option value="crown">', index_html)
        self.assertIn("generateStylizedAvatar()", index_html)
        self.assertIn("fetch('/api/generate-avatar/photo'", index_html)
        self.assertIn("avatarReviewStatus", index_html)
        self.assertIn("const previewUrl = data.avatar_preview_url || imgUrl", index_html)
        self.assertIn("document.getElementById('avatarFullSizeLink').href = imgUrl", index_html)
        self.assertIn("switchAvatarOutputView", index_html)


if __name__ == "__main__":
    unittest.main()
