"""Unit tests for AI Stylized Avatar Profile Picture Generator ("Avatar Studio")."""
from __future__ import annotations

from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image, ImageDraw

from app.core.avatar import (
    crop_bust_up_portrait,
    resolve_halo_and_doodle,
)
from app.main import STATIC_DIR, app as main_app
from app.core.avatar.photo_avatar import _remove_edge_spill, compose_photo_avatar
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
    """Test Avatar Studio framing, decoration, composition and API."""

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
        for selection in ("auto", "crown"):
            with self.subTest(selection=selection):
                _, retired_doodle = resolve_halo_and_doodle({"recommended_doodle": "crown"}, "auto", selection)
                self.assertEqual(retired_doodle, "")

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
            style="realistic",
            halo_color="soft_blue",
            doodle_accent="none",
            identity_features=identity,
            resolution="1024x1024",
            processing_time_sec=1.45,
            execution_time_ms=1450.0,
            engine="Original Photo Composite",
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

    def test_realistic_endpoints_use_original_photo_without_seedream(self):
        source = _image_to_jpeg_bytes(_create_synthetic_test_photo())
        with (
            TemporaryDirectory() as temp_path,
            patch("app.api.avatar.validate_and_read_image", return_value=source) as validate,
            patch("app.core.avatar.avatar_pipeline.OUTPUT_DIR", Path(temp_path)),
            patch("app.core.avatar.avatar_pipeline.analyze_avatar_identity", return_value={}),
            patch("app.core.avatar.photo_avatar.portrait_alpha_mask",
                  side_effect=lambda photo: Image.new("L", photo.size, 255)),
            patch("app.core.ai_generation.flux1_client.generate_image_via_flux1") as generate,
            TestClient(main_app) as client,
        ):
            for endpoint in ("/api/generate-avatar", "/api/generate-avatar/photo"):
                for style in ("realistic", "vector_art", "digital_illustration", "anime_portrait"):
                    with self.subTest(endpoint=endpoint, style=style):
                        response = client.post(endpoint, data={"style": style, "doodle_accent": "crown"},
                                               files={"file": ("photo.jpg", source, "image/jpeg")})
                        self.assertEqual(response.status_code, 200, response.text)
                        result = response.json()
                        self.assertEqual(result["style"], "realistic")
                        self.assertEqual(result["doodle_accent"], "none")
                        self.assertTrue(result["diagnostics"]["source_photo_preserved"])
                        self.assertNotIn("prompt_used", result)
                        self.assertTrue((Path(temp_path) / Path(result["avatar_url"]).name).exists())
                        self.assertEqual(validate.call_args.kwargs["expected"], "photo_portrait")
            generate.assert_not_called()

    def test_photo_composite_keeps_opaque_face_pixels_and_replaces_the_background(self):
        photo = Image.new("RGB", (100, 100), "orange")
        mask = Image.new("L", photo.size)
        ImageDraw.Draw(mask).ellipse((20, 12, 80, 99), fill=255)
        with (
            patch("app.core.avatar.photo_avatar.portrait_alpha_mask", return_value=mask),
            patch("app.core.avatar.photo_avatar.portrait_level_angle", return_value=0),
        ):
            for source_pixel in ((48, 83, 151), (194, 116, 90), (231, 186, 151)):
                with self.subTest(source_pixel=source_pixel):
                    photo.putpixel((50, 50), source_pixel)
                    result = compose_photo_avatar(photo, 93, "#D4E6FA", "none")
                    self.assertEqual(result.getpixel((46, 43)), source_pixel)
                    self.assertEqual(result.getpixel((0, 0)), (250, 248, 245))

    def test_avatar_frames_head_and_shoulders_after_masking_the_full_source(self):
        photo = Image.new("RGB", (360, 260), "white")
        mask = Image.new("L", photo.size)
        ImageDraw.Draw(mask).rectangle((80, 90, 280, 259), fill=255)
        ImageDraw.Draw(mask).ellipse((135, 10, 205, 100), fill=255)
        photo.paste("navy", (80, 90, 281, 260))
        photo.paste("red", (95, 184, 265, 230))
        with (
            patch("app.core.avatar.photo_avatar.detect_face_bbox_yunet", return_value=(135, 25, 205, 100)),
            patch("app.core.avatar.photo_avatar.portrait_alpha_mask", return_value=mask) as matte,
            patch("app.core.avatar.photo_avatar.portrait_level_angle", return_value=0),
        ):
            result = compose_photo_avatar(photo, 199, "#D4E6FA", "none")
        self.assertEqual(matte.call_args.args[0].size, photo.size)
        self.assertEqual(result.getpixel((198, 198)), (0, 0, 128))
        self.assertFalse(np.any(np.all(np.asarray(result) == (255, 0, 0), axis=2)))

    def test_avatar_keeps_a_source_clipped_shoulder_at_the_canvas_edge(self):
        photo = Image.new("RGB", (160, 250), "navy")
        mask = Image.new("L", photo.size, 255)
        with (
            patch("app.core.avatar.photo_avatar.detect_face_bbox_yunet", return_value=(100, 55, 145, 110)),
            patch("app.core.avatar.photo_avatar.portrait_alpha_mask", return_value=mask),
        ):
            result = compose_photo_avatar(photo, 180, "#D4E6FA", "none")
        self.assertEqual(result.getpixel((179, 125)), (0, 0, 128))

    def test_avatar_removes_white_matte_spill_along_the_foreground_outline(self):
        photo = Image.new("RGB", (9, 5), "white")
        photo.paste("navy", (0, 0, 4, 5))
        alpha = Image.new("L", photo.size)
        alpha.paste(255, (0, 0, 4, 5))
        alpha.paste(128, (4, 0, 5, 5))
        cleaned = _remove_edge_spill(photo, alpha)
        self.assertEqual(cleaned.getpixel((4, 2)), (0, 0, 128))
        self.assertEqual(cleaned.getpixel((2, 2)), photo.getpixel((2, 2)))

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
        self.assertIn("switchAvatarOutputView", index_html)


if __name__ == "__main__":
    unittest.main()
