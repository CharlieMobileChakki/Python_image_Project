"""Unit tests for Multi-Image Virtual Try-On, ChatGPT Vision Stylist, GPU Worker, and UI."""
from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import MagicMock, patch

from PIL import Image


def _make_image_bytes(color=(120, 140, 200), size=(64, 64), fmt="PNG") -> bytes:
    img = Image.new("RGB", size, color)
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


class TestMultiImageGpuWorkerAndClient(unittest.TestCase):
    def test_qwen_client_multi_image_runpod_payload(self):
        from app.core.ai_generation import qwen_client

        out_b64 = base64.b64encode(_make_image_bytes((40, 120, 80), (768, 1024))).decode("ascii")
        mock_resp = MagicMock(status_code=200)
        mock_resp.json.return_value = {
            "id": "rp-tryon-1",
            "status": "COMPLETED",
            "output": {
                "image_base64": out_b64,
                "metadata": {"model": "Qwen/Qwen-Image-2.1-Turbo", "gpu_name": "NVIDIA A40"},
            },
        }
        mock_client = MagicMock()
        mock_client.__enter__.return_value.post.return_value = mock_resp

        refs = [
            Image.new("RGB", (200, 300), (210, 180, 160)),
            Image.new("RGB", (200, 200), (20, 40, 110)),
            Image.new("RGB", (200, 200), (60, 60, 60)),
            Image.new("RGB", (150, 150), (190, 170, 90)),
        ]
        with patch.dict(
            os.environ,
            {"QWEN_REMOTE_URL": "https://api.runpod.ai/v2/ep_tryon", "RUNPOD_API_KEY": "rpa_test"},
            clear=False,
        ), patch("app.core.ai_generation.qwen_client.httpx.Client", return_value=mock_client):
            out_img, meta = qwen_client.generate_garment_via_gpu(
                refs,
                "Portrait of <image1> wearing <image2>, <image3>, and <image4>",
                width=768,
                height=1024,
            )

        self.assertEqual(out_img.size, (768, 1024))
        self.assertEqual(meta["execution_mode"], "runpod_serverless")
        sent_input = mock_client.__enter__.return_value.post.call_args.kwargs["json"]["input"]
        self.assertIn("image_base64", sent_input)
        self.assertIn("images_base64", sent_input)
        self.assertEqual(len(sent_input["images_base64"]), 4)
        self.assertEqual(sent_input["width"], 768)
        self.assertEqual(sent_input["height"], 1024)

    def test_qwen_client_multi_image_http_multipart_files(self):
        from app.core.ai_generation import qwen_client

        out_bytes = _make_image_bytes((80, 80, 190), (768, 1024))
        good_resp = MagicMock(
            status_code=200,
            headers={"content-type": "image/png", "X-GPU-Name": "Node-TryOn", "X-Inference-Time-Sec": "9.1"},
            content=out_bytes,
        )
        client_cm = MagicMock()
        client_cm.__enter__.return_value.post.return_value = good_resp

        refs = [
            Image.new("RGB", (128, 128), (220, 190, 170)),
            Image.new("RGB", (128, 128), (30, 50, 140)),
        ]
        with patch.dict(
            os.environ,
            {"QWEN_REMOTE_URL": "http://gpu-node:8001", "QWEN_API_KEY": "secret"},
            clear=False,
        ), patch("app.core.ai_generation.qwen_client.httpx.Client", return_value=client_cm):
            out_img, meta = qwen_client.generate_garment_via_gpu(refs, "<image1> wearing <image2>")

        self.assertEqual(out_img.size, (768, 1024))
        self.assertEqual(meta["gpu_name"], "Node-TryOn")
        sent_files = client_cm.__enter__.return_value.post.call_args.kwargs["files"]
        self.assertIsInstance(sent_files, list)
        self.assertEqual([field for field, _ in sent_files], ["images", "images"])

    def test_rp_handler_and_engine_multi_image(self):
        worker_dir = str(Path(__file__).resolve().parent.parent / "gpu_worker")
        if worker_dir not in sys.path:
            sys.path.insert(0, worker_dir)

        fake_runpod = types.ModuleType("runpod")
        fake_runpod.serverless = types.SimpleNamespace(start=MagicMock())
        fake_torch = types.ModuleType("torch")
        fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)
        fake_torch.bfloat16 = "bfloat16"
        fake_torch.float16 = "float16"
        fake_torch.float32 = "float32"
        fake_torch.Generator = lambda dev: MagicMock(manual_seed=lambda s: "gen")
        fake_torch.inference_mode = MagicMock

        with patch.dict(sys.modules, {"runpod": fake_runpod, "torch": fake_torch}):
            import engine
            import rp_handler

            raw_imgs = [_make_image_bytes((i * 40, 100, 150), (1000, 1000)) for i in range(3)]
            prepared = engine.prepare_ref_images(raw_imgs, max_in=768)
            self.assertEqual(len(prepared), 3)
            self.assertEqual(prepared[0].size, (768, 768))

            raw_five = [_make_image_bytes((i * 30, 110, 140), (1000, 1000)) for i in range(5)]
            adaptive_five = engine.prepare_ref_images(raw_five)
            self.assertEqual(adaptive_five[0].size, (896, 896))
            self.assertEqual(adaptive_five[1].size, (448, 448))
            adaptive_ten = engine.prepare_ref_images(raw_five + raw_five)
            self.assertEqual(adaptive_ten[0].size, (896, 896))
            self.assertEqual(adaptive_ten[-1].size, (384, 384))

            fake_pipe = MagicMock(
                return_value=types.SimpleNamespace(images=[Image.new("RGB", (768, 1024), (250, 250, 250))])
            )
            fake_pipe.__call__ = fake_pipe
            with patch.object(engine, "load_qwen21_pipeline", return_value=fake_pipe):
                png_bytes, _, _ = engine.run_inference_sync(prepared, "<image1> tries <image2>", width=768, height=1024)
            self.assertGreater(len(png_bytes), 100)
            self.assertIsInstance(fake_pipe.call_args.kwargs["image"], list)
            self.assertEqual(len(fake_pipe.call_args.kwargs["image"]), 3)
            self.assertEqual(fake_pipe.call_args.kwargs["image"][0].size, (768, 768))
            self.assertEqual(fake_pipe.call_args.kwargs["image"][1].size, (512, 512))
            self.assertFalse(fake_pipe.call_args.kwargs["use_kv_cache"])

            # Verify automatic OOM rescue downscales to 384px, slices attention, and retries cleanly
            oom_pipe = MagicMock(
                side_effect=[
                    RuntimeError("CUDA out of memory. Tried to allocate 568.00 MiB"),
                    types.SimpleNamespace(images=[Image.new("RGB", (768, 1024), (245, 245, 245))]),
                ]
            )
            oom_pipe.__call__ = oom_pipe
            oom_pipe.enable_attention_slicing = MagicMock()
            oom_pipe.disable_attention_slicing = MagicMock()
            with patch.object(engine, "load_qwen21_pipeline", return_value=oom_pipe):
                rescued_bytes, _, _ = engine.run_inference_sync(adaptive_five, "<image1> + 4 refs", width=768, height=1024)
            self.assertGreater(len(rescued_bytes), 100)
            self.assertEqual(oom_pipe.call_count, 2)
            oom_pipe.enable_attention_slicing.assert_called_once_with("max")
            oom_pipe.disable_attention_slicing.assert_called_once()
            self.assertEqual(oom_pipe.call_args.kwargs["image"][0].size, (384, 384))

            b64_list = [base64.b64encode(_make_image_bytes((10, 20, 30), (64, 64))).decode("ascii") for _ in range(3)]
            out_bytes = _make_image_bytes((200, 210, 220), (768, 1024))
            with patch.object(rp_handler, "run_inference_sync", return_value=(out_bytes, {}, {"gpu_name": "A40"})) as mock_inf:
                res = rp_handler.handler(
                    {"input": {"action": "generate", "images_base64": b64_list, "prompt": "tryon look", "width": 768, "height": 1024}}
                )

            self.assertIn("image_base64", res)
            passed_ref = mock_inf.call_args.kwargs["ref_img"]
            self.assertIsInstance(passed_ref, list)
            self.assertEqual(len(passed_ref), 3)


class TestTryonStylistAndPipeline(unittest.TestCase):
    def test_stylist_fallback_pairs_shirts_pants_and_includes_accessories(self):
        from app.core.ai_generation.tryon_stylist import analyze_wardrobe_and_plan_tryon, build_qwen_tryon_prompt

        avatar = Image.new("RGB", (256, 384), (215, 185, 165))
        garments = [
            {"index": 0, "image": Image.new("RGB", (200, 200), (240, 240, 250)), "role_hint": "top", "filename": "white_floral_shirt.jpg"},
            {"index": 1, "image": Image.new("RGB", (200, 200), (20, 50, 90)), "role_hint": "top", "filename": "navy_linen_shirt.jpg"},
            {"index": 2, "image": Image.new("RGB", (200, 200), (190, 175, 150)), "role_hint": "bottom", "filename": "beige_chinos.jpg"},
            {"index": 3, "image": Image.new("RGB", (200, 200), (35, 45, 70)), "role_hint": "bottom", "filename": "dark_denim_jeans.jpg"},
        ]
        accessories = [
            {"index": 0, "image": Image.new("RGB", (120, 120), (160, 130, 80)), "filename": "gold_chronograph_watch.jpg"},
            {"index": 1, "image": Image.new("RGB", (120, 120), (235, 235, 235)), "filename": "white_leather_sneakers.jpg"},
        ]

        with patch.dict(os.environ, {"OPENAI_API_KEY": ""}, clear=False):
            plan = analyze_wardrobe_and_plan_tryon(
                avatar_img=avatar,
                garments=garments,
                accessories=accessories,
                max_combinations=2,
                occasion="smart_casual",
            )

        self.assertEqual(len(plan["combinations"]), 2)
        c1, c2 = plan["combinations"]
        self.assertEqual(c1["selected_garment_indices"], [0, 2])
        self.assertEqual(c2["selected_garment_indices"], [1, 3])
        self.assertEqual(c1["selected_accessory_indices"], [0, 1])
        self.assertEqual(c2["selected_accessory_indices"], [0, 1])

        prompt, total_refs = build_qwen_tryon_prompt(
            plan["avatar_summary"],
            [plan["garments"][0], plan["garments"][2]],
            plan["accessories"],
            occasion="smart_casual",
        )
        self.assertEqual(total_refs, 5)
        for tag in ("<image1>", "<image2>", "<image3>", "<image4>", "<image5>"):
            self.assertIn(tag, prompt)
        self.assertIn("STRICT FACE & IDENTITY PRESERVATION", prompt)
        self.assertIn("COMPLETE GARMENT DRESSING", prompt)
        self.assertNotIn("DEFAULT LOWER GARMENT", prompt)

        # When NO top shirt is uploaded (pants/jeans ONLY!), never generate shirtless — add modest complement top
        bottom_only_prompt, bottom_only_refs = build_qwen_tryon_prompt(
            plan["avatar_summary"],
            [plan["garments"][2]],
            [],
            occasion="casual",
            avatar_gender="male",
        )
        self.assertEqual(bottom_only_refs, 2)
        self.assertIn("Fill the missing top slot with this unbranded base layer: plain black shirt", bottom_only_prompt)
        self.assertIn("Fill the portrait from hair to the lowest outfit hem", bottom_only_prompt)
        self.assertNotIn("NO SHIRTLESS TORSO", bottom_only_prompt)

        # A top-only upload keeps its reference and receives black trousers.
        top_only_prompt, top_only_refs = build_qwen_tryon_prompt(
            plan["avatar_summary"],
            [plan["garments"][0]],
            [],
            occasion="smart_casual",
            avatar_gender="male",
        )
        self.assertEqual(top_only_refs, 2)
        self.assertIn("Fill the missing bottom slot with this unbranded base layer: plain black straight-leg trousers", top_only_prompt)
        self.assertIn("same male person", top_only_prompt)

    def test_complete_salwar_suit_consumes_both_slots_even_with_an_incorrect_top_label(self):
        from app.core.ai_generation import tryon_stylist

        with patch.object(tryon_stylist, "_call_openai_json", return_value={
            "role": "top",
            "title": "Blue embroidered kurta",
            "included_components": ["embroidered kurta", "salwar trousers", "sheer dupatta"],
        }):
            suit = tryon_stylist._analyze_garment_single(
                {"image": Image.new("RGB", (128, 128)), "index": 0,
                 "filename": "catalog.png", "role_hint": "auto"},
                1, "key", "model", "https://example.test",
            )
        self.assertEqual(suit["role"], "full_outfit")
        self.assertEqual(tryon_stylist.plan_tryon_base_layers([suit], "female"), {})
        self.assertEqual(tryon_stylist.plan_tryon_base_layers(
            [{"role": "bottom", "title": "Traditional salwar"}], "female",
        ), {"top": "plain black kurti"})

    def test_dress_uses_only_uploaded_wardrobe_and_ignores_unprovided_bag(self):
        from app.core.ai_generation import tryon_stylist

        dress = {
            "garment_index": 0,
            "role": "full_outfit",
            "title": "Sleeveless Wrap Dress",
            "colors": "green",
            "patterns_and_design": "sleeveless wrap bodice and midi hem",
        }
        fake_pose = {
            "stance": "Relaxed stance",
            "arms_and_hands": "Hold a black handbag in the right hand.",
            "head_and_expression": "Look ahead",
            "camera_and_light": "Keep the source perspective and soft lighting.",
            "garment_drape": "Let the fabric hang naturally",
            "rationale": "Editorial styling",
            "requires_face_reconstruction": False,
            "scores": dict.fromkeys(("identity", "face_angle", "head_alignment", "outfit_suitability",
                                     "garment_visibility", "anatomy", "professional_appearance", "diversity"), 5),
        }
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test"}), patch.object(
            tryon_stylist, "_call_openai_json", return_value={"candidates": [fake_pose]}
        ):
            pose = tryon_stylist.plan_outfit_pose([dress], [])
        self.assertEqual(pose["source"], "deterministic_fallback")
        prompt, total_refs = tryon_stylist.build_qwen_tryon_prompt(
            "Same person", [dress], [], pose_direction=pose["direction"], custom_prompt="Add a leather handbag."
        )
        self.assertEqual(total_refs, 2)
        self.assertIn("Sleeveless Wrap Dress", prompt)
        self.assertIn("Keep both hands empty", prompt)
        self.assertNotIn("handbag", prompt.lower())
        self.assertNotIn("layer the selected", prompt.lower())

        bag = {
            "title": "Tan Crossbody Bag",
            "accessory_type": "handbag",
            "body_placement": "at the hip",
            "design_details": "tan leather with a narrow strap",
        }
        with_bag, refs = tryon_stylist.build_qwen_tryon_prompt("Same person", [dress], [bag])
        self.assertEqual(refs, 3)
        self.assertIn("Carry the exact Tan Crossbody Bag from <image3>", with_bag)

    def test_combination_rejects_dress_with_separates_and_uses_uploaded_matching_drape(self):
        from app.core.ai_generation.tryon_stylist import _sanitize_combinations

        garments = [
            {"garment_index": 0, "role": "full_outfit", "title": "Wrap Dress"},
            {"garment_index": 1, "role": "top", "title": "Short Kurti"},
            {"garment_index": 2, "role": "bottom", "title": "Palazzo"},
            {"garment_index": 3, "role": "drape", "title": "Dupatta"},
        ]
        looks = _sanitize_combinations(
            [
                {"selected_garment_indices": [0, 1], "selected_accessory_indices": [9]},
                {"selected_garment_indices": [1, 2], "selected_accessory_indices": [9],
                 "complement_top": "Add an Oxford shirt and a black handbag."},
            ],
            garments, [], 2, "festive",
        )
        self.assertEqual(len(looks), 1)
        self.assertEqual(set(looks[0]["selected_garment_indices"]), {1, 2, 3})
        self.assertEqual(looks[0]["selected_accessory_indices"], [])
        self.assertNotIn("complement_top", looks[0])

    def test_stylist_isolated_parallel_vision_and_gender_accessory_filtering(self):
        from app.core.ai_generation.tryon_stylist import analyze_wardrobe_and_plan_tryon
        from app.core.pipeline.virtual_tryon import prepare_face_identity_ref

        seen_sys_prompts = []

        def fake_post(url, **kwargs):
            body = kwargs["json"]
            sys_txt = body["messages"][0]["content"]
            user_content = body["messages"][1]["content"]
            seen_sys_prompts.append((sys_txt, user_content))

            # Guarantee garment analysis calls ONLY ever see 1 image and NEVER see [AVATAR]
            if "ONE standalone garment" in sys_txt:
                self.assertEqual(sum(1 for p in user_content if p["type"] == "image_url"), 1)
                tag_text = user_content[0]["text"]
                if "[GARMENT_0]" in tag_text:
                    res = {"role": "top", "target_gender": "unisex", "title": "White Crimson-Stripe Football Jersey T-Shirt", "colors": "optic white, crimson red, dark navy", "patterns_and_design": "crew-neck jersey, right-chest Adidas 3-bar logo, left-chest gold club crest, red shoulder 3-stripes, zero buttons"}
                else:
                    res = {"role": "bottom", "target_gender": "unisex", "title": "Sand Cotton Twill Chinos", "colors": "warm sand beige", "patterns_and_design": "slim tapered fit, slant pockets"}
            elif "forensic facial & portrait biometric analyst" in sys_txt:
                self.assertEqual(sum(1 for p in user_content if p["type"] == "image_url"), 1)
                res = {
                    "avatar_gender": "male",
                    "avatar_summary": "50s Indian man with warm wheatish skin tone and average build",
                    "forensic_face_details": "receding salt-and-pepper grey-black hair, soft under-eye contour, broad nose bridge, no glasses worn on face",
                    "original_worn_clothes": "light blue tropical floral collared shirt",
                    "avatar_face_box_2d": [100, 350, 380, 650],
                }
            elif "ONE standalone fashion accessory" in sys_txt:
                tag_text = user_content[0]["text"]
                if "[ACCESSORY_0]" in tag_text:
                    res = {"accessory_type": "wristwatch", "target_gender": "unisex", "body_placement": "left wrist", "title": "Silver Steel Dress Watch", "design_details": "white dial, black leather strap"}
                elif "[ACCESSORY_1]" in tag_text:
                    res = {"accessory_type": "jhumkas", "target_gender": "women", "body_placement": "both earlobes", "title": "Gold Bridal Jhumka Earrings", "design_details": "22K yellow gold bell drops with pearl fringe"}
                else:
                    res = {"accessory_type": "sneakers", "target_gender": "unisex", "body_placement": "worn on both feet", "title": "White Low-Top Sneakers", "design_details": "matte white leather upper, grey sole"}
            else:
                res = {"combinations": [{"title": "Sporty Crisp Look", "occasion": "smart_casual", "style_reason": "Clean jersey + beige chinos.", "selected_garment_indices": [1, 0, 99], "selected_accessory_indices": [0, 1]}]}

            mock_resp = MagicMock()
            mock_resp.raise_for_status = MagicMock()
            mock_resp.json.return_value = {"choices": [{"message": {"content": json.dumps(res)}}]}
            return mock_resp

        mock_client = MagicMock()
        mock_client.__enter__.return_value.post.side_effect = fake_post

        # Upper head warm skin (100..380), lower torso black shirt (500..999)
        avatar = Image.new("RGB", (400, 600), (15, 15, 18))
        for x in range(140, 260):
            for y in range(60, 228):
                avatar.putpixel((x, y), (205, 170, 145))

        garments = [
            {"index": 0, "image": Image.new("RGB", (150, 150), (245, 245, 245)), "role_hint": "auto", "filename": "white_jersey.jpg"},
            {"index": 1, "image": Image.new("RGB", (150, 150), (200, 190, 160)), "role_hint": "auto", "filename": "beige_chinos.jpg"},
        ]
        accessories = [
            {"index": 0, "image": Image.new("RGB", (100, 100), (180, 180, 190)), "filename": "watch.jpg"},
            {"index": 1, "image": Image.new("RGB", (100, 100), (210, 180, 70)), "filename": "gold_jhumka.jpg"},
            {"index": 2, "image": Image.new("RGB", (100, 100), (245, 245, 245)), "filename": "shoes.jpg"},
        ]

        with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test"}, clear=False), patch(
            "app.core.ai_generation.tryon_stylist.httpx.Client", return_value=mock_client
        ):
            plan = analyze_wardrobe_and_plan_tryon(avatar, garments, accessories, max_combinations=2)

        combo = plan["combinations"][0]
        self.assertEqual(plan["avatar_gender"], "male")
        self.assertEqual(combo["selected_garment_indices"], [0, 1])
        # Women-only jhumka earrings (1) excluded automatically for male avatar; watch (0) and sneakers (2) kept!
        self.assertEqual(sorted(combo["selected_accessory_indices"]), [0, 2])
        self.assertEqual([a["title"] for a in plan["excluded_accessories"]], ["Gold Bridal Jhumka Earrings"])
        self.assertEqual(plan["avatar_face_box_2d"], [100, 350, 380, 650])
        self.assertEqual(plan["original_worn_clothes"], "light blue tropical floral collared shirt")
        self.assertIn("Adidas 3-bar logo", plan["garments"][0]["patterns_and_design"])

        # High-fill face identity crop (90% of 576px card) retains sharp face detail and pads cleanly around corners
        id_ref = prepare_face_identity_ref(avatar, plan["avatar_face_box_2d"], canvas_size=576)
        self.assertEqual(id_ref.width, id_ref.height)
        self.assertLessEqual(id_ref.width, 576)
        self.assertEqual(id_ref.getpixel((5, 5)), (244, 241, 236))
        self.assertGreater(id_ref.getpixel((id_ref.width // 2, id_ref.height // 2))[0], 150)

    def test_full_virtual_tryon_pipeline_saves_pngs_and_preserves_routes_and_ui(self):
        from app.core.pipeline import virtual_tryon
        from app.main import app as main_app

        captured_calls = []

        def fake_gpu(reference_image, prompt, width=None, height=None, seed=None, **kwargs):
            captured_calls.append((reference_image, prompt, width, height))
            return Image.new("RGB", (width or 768, height or 1024), (230, 232, 238)), {
                "model": "Qwen/Qwen-Image-2.1-Turbo",
                "gpu_name": "NVIDIA A40",
            }

        with tempfile.TemporaryDirectory() as tmpdir, patch.object(
            virtual_tryon, "OUTPUT_DIR", Path(tmpdir)
        ), patch.object(
            virtual_tryon, "is_flux1_configured", return_value=True
        ), patch.object(
            virtual_tryon, "generate_image_via_flux1", side_effect=fake_gpu
        ), patch.object(
            virtual_tryon, "review_tryon_face", return_value="accepted"
        ) as review, patch.object(
            virtual_tryon, "review_tryon_outfit", return_value={"status": "accepted"}
        ), patch.dict(
            os.environ, {"OPENAI_API_KEY": ""}, clear=False
        ):
            res = virtual_tryon.process_virtual_tryon_pipeline(
                avatar_bytes=_make_image_bytes((210, 180, 160), (256, 384)),
                garment_entries=[
                    {"bytes": _make_image_bytes((240, 240, 255)), "role_hint": "top", "filename": "shirt_a.jpg"},
                    {"bytes": _make_image_bytes((20, 40, 90)), "role_hint": "top", "filename": "shirt_b.jpg"},
                    {"bytes": _make_image_bytes((190, 175, 145)), "role_hint": "bottom", "filename": "pant_a.jpg"},
                    {"bytes": _make_image_bytes((40, 40, 50)), "role_hint": "bottom", "filename": "pant_b.jpg"},
                ],
                accessory_entries=[
                    {"bytes": _make_image_bytes((180, 160, 100)), "role_hint": "accessory", "filename": "watch.jpg"},
                ],
                max_combinations=2,
                occasion="smart_casual",
                base_url="https://bg.arangtik.com",
            )

            self.assertEqual(res["total_combinations"], 2)
            self.assertEqual(len(captured_calls), 2)
            self.assertEqual(review.call_count, 2)
            self.assertTrue(all(call.args[1].size == (1536, 2048) for call in review.call_args_list))
            for refs, prompt, w, h in captured_calls:
                self.assertEqual((w, h), (1536, 2048))
                self.assertEqual(len(refs), 4)  # avatar + top + bottom + watch
                self.assertIn("<image4>", prompt)
            for look in res["combinations"]:
                self.assertTrue(look["url"].startswith("https://bg.arangtik.com/api/outputs/"))
                self.assertEqual(look["resolution"], "1536x2048")
                saved_name = look["url"].rsplit("/", 1)[-1]
                self.assertTrue((Path(tmpdir) / saved_name).exists())

            # Top-only upload does not invent an unselected bottom.
            top_only_res = virtual_tryon.process_virtual_tryon_pipeline(
                avatar_bytes=_make_image_bytes((210, 180, 160), (256, 384)),
                garment_entries=[
                    {"bytes": _make_image_bytes((240, 240, 255)), "role_hint": "top", "filename": "polo_shirt.jpg"},
                ],
                max_combinations=1,
            )
            top_only = top_only_res["combinations"][0]
            self.assertEqual([item["role"] for item in top_only["garment_details"]], ["top"])
            self.assertEqual(top_only["selected_garment_indices"], [0])
            self.assertNotIn("plain black straight-leg trousers", top_only["prompt_used"])

            # Bottom-only uploads preserve compatible source clothing when visible.
            jeans_only_res = virtual_tryon.process_virtual_tryon_pipeline(
                avatar_bytes=_make_image_bytes((210, 180, 160), (256, 384)),
                garment_entries=[
                    {"bytes": _make_image_bytes((40, 70, 130)), "role_hint": "bottom", "filename": "blue_denim_jeans.jpg"},
                ],
                max_combinations=1,
            )
            jeans_only = jeans_only_res["combinations"][0]
            self.assertEqual([item["role"] for item in jeans_only["garment_details"]], ["bottom"])
            self.assertEqual(jeans_only["selected_garment_indices"], [0])
            self.assertNotIn("plain black shirt", jeans_only["prompt_used"])

            # High-definition preset requests native 1536x2048 resolution.
            high_q_res = virtual_tryon.process_virtual_tryon_pipeline(
                avatar_bytes=_make_image_bytes((210, 180, 160), (256, 384)),
                garment_entries=[
                    {"bytes": _make_image_bytes((240, 240, 255)), "role_hint": "top", "filename": "shirt.jpg"},
                ],
                max_combinations=1,
                quality_preset="high",
            )
            self.assertEqual(high_q_res["combinations"][0]["resolution"], "1536x2048")

            review.side_effect = ["face_not_clear", "accepted"]
            garment_entries = [
                {"bytes": _make_image_bytes((240, 240, 255)), "role_hint": "top", "filename": "shirt_a.jpg"},
                {"bytes": _make_image_bytes((20, 40, 90)), "role_hint": "top", "filename": "shirt_b.jpg"},
            ]
            partial = virtual_tryon.process_virtual_tryon_pipeline(
                avatar_bytes=_make_image_bytes((210, 180, 160), (256, 384)),
                garment_entries=garment_entries,
                max_combinations=2,
            )
            self.assertEqual(partial["total_combinations"], 1)
            self.assertEqual(partial["diagnostics"]["face_review_rejections"][0]["reason"], "face_not_clear")
            outputs = list(Path(tmpdir).glob(f"{partial['job_id']}_look_*.png"))
            self.assertEqual(len(outputs), 1)
            self.assertEqual(outputs[0].name, Path(partial["combinations"][0]["url"]).name)

            review.side_effect = None
            review.return_value = "non_photographic_face"
            existing_outputs = set(Path(tmpdir).glob("*.png"))
            with self.assertRaisesRegex(RuntimeError, "clear photographic face"):
                virtual_tryon.process_virtual_tryon_pipeline(
                    avatar_bytes=_make_image_bytes((210, 180, 160), (256, 384)),
                    garment_entries=garment_entries,
                    max_combinations=1,
                )
            self.assertEqual(set(Path(tmpdir).glob("*.png")), existing_outputs)

        from app.api.studio_routes import router as api_router
        from app.api.virtual_tryon import virtual_tryon_router

        openapi_paths = set(main_app.openapi()["paths"].keys())
        self.assertTrue(
            {
                "/api/virtual-tryon",
                "/api/generate-cloth",
                "/api/generate-jewelry",
                "/api/qwen-image",
                "/api/forward-downstream",
                "/api/outputs/{filename}",
            }.issubset(openapi_paths)
        )
        self.assertNotIn("/api/background-removal", openapi_paths)
        self.assertNotIn("/api/jewelry-studio", openapi_paths)
        self.assertIn("/virtual-tryon", {getattr(r, "path", None) for r in virtual_tryon_router.routes})

        index_html = (Path(__file__).resolve().parent.parent / "app" / "static" / "index.html").read_text(encoding="utf-8")
        self.assertIn("/api/generate-cloth", index_html)
        self.assertIn("/api/generate-jewelry", index_html)
        self.assertIn("/api/virtual-tryon", index_html)
        self.assertIn("tryonAvatarInput", index_html)
        self.assertIn("tryonGarmentsInput", index_html)
        self.assertIn("tryonAccessoriesInput", index_html)
        self.assertIn("tryonPhotographyStyle", index_html)
        self.assertIn("tryonPosePreference", index_html)

    def test_dynamic_poses_biometrics_and_photography_styles(self):
        from app.core.ai_generation.tryon_stylist import (
            _determine_dynamic_pose,
            _determine_photography_style,
            build_qwen_tryon_prompt,
        )

        garments = [{"role": "top", "title": "White T-Shirt", "colors": "white", "patterns_and_design": "crew-neck"}]
        accessories = [{"accessory_type": "wristwatch", "title": "Black Chrono Watch", "body_placement": "left wrist", "design_details": "black leather strap"}]
        pose_casual = _determine_dynamic_pose("male", "smart_casual", garments, accessories, pose_preference="auto")
        self.assertIn("weight gently shifted", pose_casual.lower())
        self.assertIn("black chrono watch", pose_casual.lower())

        pose_formal = _determine_dynamic_pose("male", "formal", garments, accessories, pose_preference="confident_executive")
        self.assertIn("executive", pose_formal.lower())

        garment_kurta = [{"role": "full_outfit", "title": "White Silk Kurta", "colors": "white", "patterns_and_design": "mandarin collar"}]
        pose_trad = _determine_dynamic_pose("male", "festive", garment_kurta, [], pose_preference="auto")
        self.assertIn("white silk kurta", pose_trad.lower())

        label_ed, photo_ed = _determine_photography_style("editorial_lookbook", "formal")
        self.assertIn("Hasselblad", photo_ed)
        label_st, photo_st = _determine_photography_style("premium_studio", "smart_casual")
        self.assertIn("softbox", photo_st.lower())

        avatar_summary = "early-20s Indian young man, slim build, wheatish complexion"
        forensic_face = "styled forward messy fringe hair, thin rectangular wireframe glasses with clear lenses, neat mustache"
        prompt, refs = build_qwen_tryon_prompt(
            avatar_summary=avatar_summary,
            selected_garments=garments,
            selected_accessories=accessories,
            occasion="smart_casual",
            avatar_gender="male",
            forensic_face_details=forensic_face,
            photography_style="premium_studio",
            pose_preference="relaxed_casual",
        )
        self.assertIn("messy fringe", prompt)
        self.assertIn("MANDATORY EYEWEAR LOCK", prompt)
        self.assertIn("contrapposto", prompt.lower())
        self.assertNotIn("0-degree direct front-facing studio lookbook photograph", prompt)

    def test_exact_fabric_texture_and_logo_preservation(self):
        from app.core.ai_generation.tryon_stylist import build_qwen_tryon_prompt

        plain_shirt = {
            "role": "top",
            "title": "Solid Matte Black Button-Down Shirt",
            "colors": "solid pitch black",
            "fabric_texture": "fine 80s poplin cotton with crisp smooth weave",
            "surface_finish": "matte",
            "has_logo": False,
            "logo_and_graphics": "STRICTLY NONE: 100% plain unbranded solid fabric with zero logos",
            "stitching_and_hardware": "tonal single-needle stitching, black resin buttons",
            "patterns_and_design": "classic spread collar, long sleeves with buttoned cuffs",
        }
        denim_jeans = {
            "role": "bottom",
            "title": "Raw Indigo Denim Jeans",
            "colors": "deep raw indigo blue",
            "fabric_texture": "heavy 14oz rigid 3x1 diagonal twill denim with visible slub grain",
            "surface_finish": "raw unwashed denim finish",
            "has_logo": False,
            "logo_and_graphics": "",
            "stitching_and_hardware": "contrast golden-tan heavy topstitching along seams, copper rivets",
            "patterns_and_design": "straight-leg fit, 5-pocket construction",
        }
        prompt, _ = build_qwen_tryon_prompt(
            avatar_summary="Young Indian male",
            selected_garments=[plain_shirt, denim_jeans],
            selected_accessories=[],
        )
        self.assertIn("EXACT FABRIC TEXTURE LOCK", prompt)
        self.assertIn("poplin cotton", prompt)
        self.assertIn("heavy 14oz rigid 3x1 diagonal twill denim", prompt)
        self.assertIn("contrast golden-tan heavy topstitching", prompt)
        self.assertIn("STRICTLY ZERO LOGOS / UNBRANDED", prompt)
        self.assertIn("Do NOT add, invent, or hallucinate any logo", prompt)

        branded_jersey = {
            "role": "top",
            "title": "White Madrid Football Jersey",
            "colors": "optic white, gold, dark navy",
            "fabric_texture": "breathable athletic performance polyester jersey knit with honeycomb micro-mesh",
            "surface_finish": "subtle athletic sheen",
            "has_logo": True,
            "logo_and_graphics": "left chest: gold embroidered Madrid club crest with crown, right chest: dark navy Adidas 3-bar logo",
            "stitching_and_hardware": "crew-neck ribbed collar, reinforced shoulder seams with red 3-stripes",
            "patterns_and_design": "short-sleeve athletic cut with ribbed cuffs",
        }
        branded_prompt, _ = build_qwen_tryon_prompt(
            avatar_summary="Young Indian male",
            selected_garments=[branded_jersey],
            selected_accessories=[],
        )
        self.assertIn("EXACT LOGO / GRAPHIC LOCK", branded_prompt)
        self.assertIn("gold embroidered Madrid club crest", branded_prompt)
        self.assertIn("Adidas 3-bar logo", branded_prompt)
        self.assertIn("without altering, mutating, moving, or redesigning", branded_prompt)

    def test_studio_dress_and_garment_fabric_texture_and_logo_preservation(self):
        from app.core.ai_generation.prompt_generator import (
            _build_final_prompt,
            _fallback_garment_plan,
            analyze_garment_and_build_prompts,
        )

        # 1. Dress with silk fabric texture and zero logos
        dress_prompt = _build_final_prompt(
            garment_description="Anarkali maxi dress with embroidered neckline and long sleeves",
            category="dress",
            recognized_label="Mulberry Silk Anarkali Dress",
            fabric_texture="lustrous mulberry silk with fluid liquid drape and microscopic satin sheen",
            surface_finish="subtle radiant silk luster",
            has_logo=False,
            logo_and_graphics="none (plain unbranded fabric with traditional thread embroidery)",
        )
        self.assertIn("EXACT FABRIC TEXTURE LOCK", dress_prompt)
        self.assertIn("lustrous mulberry silk with fluid liquid drape", dress_prompt)
        self.assertIn("STRICTLY ZERO ADDED LOGOS / UNBRANDED", dress_prompt)
        self.assertIn("ABSOLUTELY DO NOT add, invent, or hallucinate any brand logo", dress_prompt)
        self.assertIn("MANDATORY FABRIC TEXTURE & WEAVE LOCK", dress_prompt)
        self.assertIn("MANDATORY E-COMMERCE POSE STRAIGHTENING", dress_prompt)

        # 2. Dress / Saree with authentic logo / graphics
        branded_dress_prompt = _build_final_prompt(
            garment_description="Contemporary designer tunic dress with signature metallic logo brooch",
            category="dress",
            recognized_label="Designer Tunic Dress",
            fabric_texture="crisp organic linen with natural slub grain",
            surface_finish="matte",
            has_logo=True,
            logo_and_graphics="polished golden monogram emblem on left chest lapel",
        )
        self.assertIn("EXACT LOGO & GRAPHICS LOCK", branded_dress_prompt)
        self.assertIn("polished golden monogram emblem on left chest lapel", branded_dress_prompt)
        self.assertIn("organic linen with natural slub grain", branded_dress_prompt)

        # 3. Fallback garment plan verification across all apparel categories
        for cat in ("dress", "saree", "lehenga", "upper_clothes", "pants", "skirt"):
            plan = _fallback_garment_plan(cat)
            self.assertEqual(len(plan), 1)
            item = plan[0]
            self.assertIn("fabric_texture", item)
            self.assertTrue(len(item["fabric_texture"]) > 0)
            self.assertIn("EXACT FABRIC TEXTURE LOCK", item["prompt"])
            self.assertIn("STRICTLY ZERO ADDED LOGOS / UNBRANDED", item["prompt"])

        # 4. Mocked Vision API response parsing for studio dress
        mock_vision_data = {
            "garments": [
                {
                    "category": "dress",
                    "recognized_label": "Emerald Green Mulberry Silk Anarkali Dress",
                    "fabric_texture": "lustrous mulberry silk with fluid drape and satin sheen",
                    "surface_finish": "subtle silk luster",
                    "has_logo": False,
                    "logo_and_graphics": "none (plain unbranded fabric with traditional gold zari border)",
                    "box_2d": [100, 200, 900, 800],
                    "garment_description": "Emerald green silk dress with gold zari embroidery along the neckline and cuffs.",
                }
            ]
        }
        mock_resp = MagicMock(status_code=200)
        mock_resp.json.return_value = {
            "choices": [{"message": {"content": json.dumps(mock_vision_data)}}]
        }
        mock_client = MagicMock()
        mock_client.__enter__.return_value.post.return_value = mock_resp

        with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-mock-key"}, clear=False), patch(
            "app.core.ai_generation.prompt_generator.httpx.Client", return_value=mock_client
        ):
            img = Image.new("RGB", (256, 256), (30, 120, 60))
            plans = analyze_garment_and_build_prompts(img, target_garment="dress")

        self.assertEqual(len(plans), 1)
        p = plans[0]
        self.assertEqual(p["category"], "dress")
        self.assertIn("lustrous mulberry silk", p["fabric_texture"])
        self.assertFalse(p["has_logo"])
        self.assertIn("EXACT FABRIC TEXTURE LOCK", p["prompt"])
        self.assertIn("STRICTLY ZERO ADDED LOGOS / UNBRANDED", p["prompt"])

    def test_studio_incidental_jewelry_suppressed_when_apparel_present(self):
        """Verify that incidental jewelry (<85% prominence / small box area) is completely suppressed when apparel is present."""
        from app.core.ai_generation.prompt_generator import analyze_garment_and_build_prompts

        mock_vision_data = {
            "garments": [
                {
                    "category": "dress",
                    "recognized_label": "Light Blue Embroidered Chiffon Suit",
                    "fabric_texture": "sheer translucent georgette chiffon with delicate thread embroidery",
                    "surface_finish": "matte",
                    "has_logo": False,
                    "logo_and_graphics": "none",
                    "prominence_score": 96,
                    "is_primary_subject": True,
                    "box_2d": [100, 150, 920, 850],
                    "garment_description": "A light blue embroidered chiffon suit with translucent full sleeves.",
                },
                {
                    "category": "earrings",
                    "recognized_label": "Incidental Gold Dangle Earrings",
                    "metal_type": "yellow gold",
                    "gemstone_type": "crystals",
                    "prominence_score": 35,
                    "is_primary_subject": False,
                    "box_2d": [280, 480, 340, 520],
                    "garment_description": "Small gold drop earrings visible near earlobe.",
                },
                {
                    "category": "ring",
                    "recognized_label": "Incidental Diamond Ring",
                    "metal_type": "silver",
                    "gemstone_type": "diamond",
                    "prominence_score": 25,
                    "is_primary_subject": False,
                    "box_2d": [820, 680, 860, 720],
                    "garment_description": "A tiny solitaire ring on the model's hand.",
                },
            ]
        }
        mock_resp = MagicMock(status_code=200)
        mock_resp.json.return_value = {
            "choices": [{"message": {"content": json.dumps(mock_vision_data)}}]
        }
        mock_client = MagicMock()
        mock_client.__enter__.return_value.post.return_value = mock_resp

        with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-mock-key"}, clear=False), patch(
            "app.core.ai_generation.prompt_generator.httpx.Client", return_value=mock_client
        ):
            img = Image.new("RGB", (256, 256), (180, 210, 240))
            # When target_garment is "all", incidental jewelry must be filtered out in favor of the primary dress
            plans = analyze_garment_and_build_prompts(img, target_garment="all")

        self.assertEqual(len(plans), 1)
        self.assertEqual(plans[0]["category"], "dress")
        self.assertEqual(plans[0]["recognized_label"], "Light Blue Embroidered Chiffon Suit")

    def test_dynamic_pose_eliminates_stiff_soldier_mannequin_posture(self):
        """Verify dynamic asymmetric pose generation completely bans stiff soldier mannequin posture and straight glued arms."""
        from app.core.ai_generation.tryon_stylist import _determine_dynamic_pose, build_qwen_tryon_prompt

        # 1. Male traditional (Kurta)
        kurta_garments = [
            {"title": "White Embroidered Kurta with Churidar", "colors": "pure white", "patterns_and_design": "long white ethnic kurta", "role": "full_outfit"}
        ]
        pose_kurta = _determine_dynamic_pose(
            avatar_gender="male",
            occasion="smart_casual",
            selected_garments=kurta_garments,
            selected_accessories=[],
            pose_preference="auto",
        )
        self.assertIn("avoid stiff soldier stance", pose_kurta)
        self.assertIn("Weight gently shifted", pose_kurta)
        self.assertIn("pocket", pose_kurta)
        self.assertIn("Use a pocket only if visibly present", pose_kurta)

        # 2. Watch clause with natural elbow bend
        accessories_with_watch = [
            {
                "title": "Classic Wristwatch",
                "accessory_type": "wristwatch",
                "body_placement": "left wrist",
                "design_details": "black leather strap with silver round dial",
            }
        ]
        pose_watch = _determine_dynamic_pose(
            avatar_gender="male",
            occasion="smart_casual",
            selected_garments=kurta_garments,
            selected_accessories=accessories_with_watch,
            pose_preference="auto",
        )
        self.assertIn("one elbow softly bent", pose_watch)
        self.assertNotIn("arm with the wristwatch is positioned with the wrist exposed", pose_watch)

        # 3. Overall try-on prompt includes posture mandate and eyewear precision
        prompt, _ = build_qwen_tryon_prompt(
            avatar_summary="Young man with wireframe glasses and textured side fringe",
            selected_garments=kurta_garments,
            selected_accessories=accessories_with_watch,
            forensic_face_details="thin wireframe rectangular glasses, slight mustache and chin stubble",
            avatar_gender="male",
        )
        without_eyewear, _ = build_qwen_tryon_prompt(
            avatar_summary="Young man with eyewear hanging from his collar",
            selected_garments=kurta_garments,
            selected_accessories=accessories_with_watch,
            eyewear_on_face=False,
        )
        self.assertIn("unobstructed eyes and a bare nose bridge", without_eyewear)
        self.assertNotIn("MANDATORY EYEWEAR LOCK", without_eyewear)
        self.assertIn("Natural relaxed joints", prompt)
        self.assertIn("MANDATORY EYEWEAR LOCK", prompt)
        self.assertIn("exact shape, frame color and lens tint", prompt)
        self.assertIn("FLAWLESS SEAMLESS STUDIO BACKDROP & ZERO ARTIFACT GUARANTEE", prompt)
        self.assertIn("crisp optical focus at full resolution", prompt)

    def test_studio_backdrop_cleaning_and_facial_clarity_refinement(self):
        """Verify seamless cyclorama background streak removal and facial micro-clarity anti-tearing."""
        from app.core.pipeline.virtual_tryon import clean_studio_backdrop, refine_facial_micro_clarity
        import numpy as np

        # 1. Create a 500x500 image with warm alabaster background (244, 241, 236) and a vertical stripe at x=400
        arr = np.full((500, 500, 3), [244, 241, 236], dtype=np.uint8)
        # Introduce a vertical stripe artifact (intensity dip to 230)
        arr[:, 395:405] = [230, 228, 222]
        test_img = Image.fromarray(arr)

        cleaned_img = clean_studio_backdrop(test_img)
        cleaned_arr = np.array(cleaned_img)

        # The vertical stripe at x=400 should be homogenized significantly closer to 244
        orig_dip = arr[200, 400, 0]
        cleaned_val = cleaned_arr[200, 400, 0]
        self.assertEqual(orig_dip, 230)
        self.assertGreater(cleaned_val, orig_dip)
        self.assertGreaterEqual(cleaned_val, 235)

        # 2. Facial micro-clarity refinement executes without error and preserves resolution
        refined_img = refine_facial_micro_clarity(cleaned_img)
        self.assertEqual(refined_img.size, (500, 500))

    def test_outerwear_and_shirt_layering_tryon(self):
        """Verify outerwear blazer + shirt are paired together in Look 1 and Qwen prompt enforces layering."""
        from app.core.ai_generation.tryon_stylist import analyze_wardrobe_and_plan_tryon, build_qwen_tryon_prompt

        avatar = Image.new("RGB", (256, 384), (215, 185, 165))
        garments = [
            {"index": 0, "image": Image.new("RGB", (200, 200), (20, 20, 20)), "role_hint": "auto", "filename": "black_suit_blazer.jpg"},
            {"index": 1, "image": Image.new("RGB", (200, 200), (250, 250, 250)), "role_hint": "auto", "filename": "white_dress_shirt.jpg"},
        ]

        with patch.dict(os.environ, {"OPENAI_API_KEY": ""}, clear=False):
            plan = analyze_wardrobe_and_plan_tryon(
                avatar_img=avatar,
                garments=garments,
                accessories=[],
                max_combinations=2,
                occasion="smart_casual",
            )

        self.assertGreaterEqual(len(plan["combinations"]), 1)
        combo1 = plan["combinations"][0]
        # Verify both blazer (0) and shirt (1) are paired together in Look 1
        self.assertEqual(combo1["selected_garment_indices"], [0, 1])

        # Verify Qwen prompt enforces multi-layer styling architecture
        prompt, total_refs = build_qwen_tryon_prompt(
            avatar_summary=plan["avatar_summary"],
            selected_garments=[plan["garments"][0], plan["garments"][1]],
            selected_accessories=[],
            occasion="smart_casual",
            avatar_gender="male",
        )
        self.assertEqual(total_refs, 3)
        self.assertIn("Layer the selected", prompt)
        self.assertIn("over the selected", prompt)
        self.assertIn("Reproduce only the selected layers from their designated references", prompt)

    def test_standalone_outerwear_studio_hollow_aperture(self):
        """Verify outerwear blazer in studio ghost mannequin extractor strictly forbids fused inner shirt."""
        from app.core.ai_generation.prompt_generator import _build_final_prompt

        prompt = _build_final_prompt(
            garment_description="tailored black two-button wool blazer with notch lapels and structured shoulders",
            category="upper_clothes",
            recognized_label="Studio Blazer",
            fabric_texture="fine wool blend twill",
            surface_finish="matte natural finish",
            has_logo=False,
            logo_and_graphics="none",
        )
        self.assertIn("CRITICAL HOLLOW APERTURE MANDATE", prompt)
        self.assertIn("ZERO FUSED INNER SHIRT", prompt)
        self.assertIn("ABSOLUTELY DO NOT generate, paint, or add any inner shirt", prompt)
        self.assertIn("DO NOT fill or color the chest opening in the jacket's own color", prompt)

    def test_standalone_necktie_studio_isolation(self):
        """Verify red tie or necktie category strictly generates standalone tie and forbids shirt/jacket."""
        from app.core.ai_generation.prompt_generator import _build_final_prompt

        prompt = _build_final_prompt(
            garment_description="vibrant silk necktie in crimson red with subtle woven micro-texture",
            category="upper_clothes",
            recognized_label="Red Tie",
            fabric_texture="smooth woven silk satin",
            surface_finish="subtle satin sheen",
            has_logo=False,
            logo_and_graphics="none",
        )
        self.assertIn("EXCLUSIVELY THE STANDALONE FORMAL NECKTIE", prompt)
        self.assertIn("CRITICAL ISOLATION RULE (ABSOLUTELY ZERO SHIRT", prompt)
        self.assertIn("ABSOLUTELY DO NOT generate, paint, or add any shirt, button-down collar", prompt)
        self.assertNotIn("upper-body shirt / top / kurta floating upright", prompt)
        self.assertIn("sharp pointed triangular arrowhead blade tip at the bottom", prompt)

    def test_outerwear_with_tie_phrase_retains_coat_and_does_not_become_tie(self):
        """Verify label 'Black Suit Jacket with Red Tie' generates tailored suit jacket with integrated tie."""
        from app.core.ai_generation.prompt_generator import _build_final_prompt

        prompt = _build_final_prompt(
            garment_description="tailored black suit jacket worn over collared shirt with red tie, featuring satin shawl lapels and welt breast pocket with pocket square",
            category="upper_clothes",
            recognized_label="Black Suit Jacket with Red Tie",
            fabric_texture="structured wool suiting with subtle satin lapel sheen",
            surface_finish="matte wool with contrast satin lapels",
            has_logo=False,
            logo_and_graphics="none",
        )
        self.assertIn("tailored suit jacket layered over the crisp collared dress shirt and matching formal necktie", prompt)
        self.assertIn("CRITICAL TIE & COLLAR INTEGRATION", prompt)
        self.assertIn("STRICT COAT/JACKET TAILORING FIDELITY", prompt)
        self.assertNotIn("EXCLUSIVELY THE STANDALONE FORMAL NECKTIE", prompt)

    def test_outerwear_standalone_jacket_enforces_hollow_aperture(self):
        """Verify label 'Formal Black Suit Jacket' generates standalone jacket with hollow aperture and zero tie/shirt."""
        from app.core.ai_generation.prompt_generator import _build_final_prompt

        prompt = _build_final_prompt(
            garment_description="tailored formal black suit jacket featuring satin shawl lapels and welt breast pocket with pocket square",
            category="upper_clothes",
            recognized_label="Formal Black Suit Jacket",
            fabric_texture="structured wool suiting with subtle satin lapel sheen",
            surface_finish="matte wool with contrast satin lapels",
            has_logo=False,
            logo_and_graphics="none",
        )
        self.assertIn("EXCLUSIVELY the standalone outerwear blazer / suit jacket / coat", prompt)
        self.assertIn("CRITICAL HOLLOW APERTURE MANDATE", prompt)
        self.assertIn("ZERO FUSED INNER SHIRT / ZERO T-SHIRT / ZERO TIE", prompt)
        self.assertIn("STRICT COAT/JACKET TAILORING FIDELITY", prompt)

    def test_outerwear_shirt_and_tie_layering_tryon(self):
        """Verify Virtual Try-On prompt seamlessly layers jacket over shirt with necktie fastened at collar."""
        from app.core.ai_generation.tryon_stylist import build_qwen_tryon_prompt

        jacket = {
            "garment_index": 0,
            "role": "outerwear",
            "title": "Classic Black Tailored Blazer",
            "colors": "solid jet black",
            "fabric_texture": "fine wool blend suiting",
            "surface_finish": "matte with subtle satin lapel sheen",
            "has_logo": False,
            "logo_and_graphics": "",
            "patterns_and_design": "single-breasted black blazer with tailored notch lapels",
        }
        shirt = {
            "garment_index": 1,
            "role": "top",
            "title": "Crisp White Button-Up Dress Shirt",
            "colors": "optic white",
            "fabric_texture": "smooth combed cotton poplin",
            "surface_finish": "crisp matte finish",
            "has_logo": False,
            "logo_and_graphics": "",
            "patterns_and_design": "classic spread collar with full button placket and long sleeves",
        }
        tie = {
            "garment_index": 2,
            "role": "neckwear",
            "title": "Vibrant Red Silk Necktie",
            "colors": "crimson red",
            "fabric_texture": "smooth woven silk satin",
            "surface_finish": "subtle silk luster",
            "has_logo": False,
            "logo_and_graphics": "",
            "patterns_and_design": "tailored necktie with top knot and vertical blade drape",
        }

        prompt, cond_count = build_qwen_tryon_prompt(
            avatar_summary="Man in his 50s with spectacles and greyish hair",
            selected_garments=[jacket, shirt, tie],
            selected_accessories=[],
            avatar_gender="male",
        )

        self.assertIn("Layer the selected Classic Black Tailored Blazer from <image2>", prompt)
        self.assertIn("over the selected Crisp White Button-Up Dress Shirt from <image3>", prompt)
        self.assertIn("Style the selected Vibrant Red Silk Necktie from <image4>", prompt)
        self.assertIn("Vibrant Red Silk Necktie", prompt)

    def test_female_avatar_preserves_original_proportions(self):
        """Preserve identity without imposing runway body measurements."""
        from app.core.ai_generation.tryon_stylist import build_qwen_tryon_prompt

        garment = {
            "garment_index": 0,
            "role": "top",
            "title": "Maroon Cable-Knit Bow Sweater",
            "colors": "deep maroon",
            "fabric_texture": "fine cable-knit wool",
            "surface_finish": "soft matte",
            "has_logo": False,
            "logo_and_graphics": "",
            "patterns_and_design": "ribbed neckline and cuffs with front bow motif",
        }
        prompt, _ = build_qwen_tryon_prompt(
            avatar_summary="Young Indian woman with long dark wavy hair and fair complexion",
            selected_garments=[garment],
            selected_accessories=[],
            avatar_gender="female",
            occasion="smart_casual",
        )

        self.assertIn("SOURCE PROPORTIONS", prompt)
        self.assertNotIn("1:7.5", prompt)
        self.assertIn("observed build", prompt)
        self.assertNotIn("55-60%", prompt)
        self.assertIn("Do not slim, elongate, muscularize", prompt)
        self.assertIn("portrait alone does not establish actual height", prompt)
        self.assertIn("same female person with her original build", prompt)

    def test_indian_ethnic_suit_three_piece_ensemble_with_dupatta(self):
        """Verify Indian ethnic suit: Kurta + Salwar/Palazzo + Dupatta/Odhni 3-piece pairing and prompt lock."""
        from app.core.ai_generation.tryon_stylist import (
            _generate_diverse_garment_pairs,
            _infer_garment_role,
            _normalize_role,
            build_qwen_tryon_prompt,
        )

        # 1. Verify role inference for dupatta/odhni
        self.assertEqual(_infer_garment_role({"filename": "purple_floral_dupatta.jpg"}, 0, 3), "drape")
        self.assertEqual(_infer_garment_role({"filename": "embroidered_odhni.png"}, 0, 3), "drape")
        self.assertEqual(_infer_garment_role({"filename": "zari_chunni.jpg"}, 0, 3), "drape")
        self.assertEqual(_normalize_role("dupatta", "top"), "drape")
        self.assertEqual(_normalize_role("odhni", "top"), "drape")

        # 2. Verify 3-piece combination pairing
        catalog = [
            {"garment_index": 0, "role": "drape", "title": "Floral Printed Purple Dupatta with Silver Border"},
            {"garment_index": 1, "role": "top", "title": "Purple Anarkali Kurta with Gold Embroidery"},
            {"garment_index": 2, "role": "bottom", "title": "Purple Relaxed Ethnic Salwar / Palazzo Pants"},
        ]
        combos = _generate_diverse_garment_pairs(catalog, max_combinations=2)
        self.assertGreaterEqual(len(combos), 1)
        # Look 1 must include ALL 3 items: Kurta, Dupatta, Salwar!
        self.assertEqual(combos[0], [1, 0, 2])

        # 3. Verify Qwen prompt includes strict ethnic suit, kurta length, fluid bottom, and dupatta draping directives
        prompt, total_refs = build_qwen_tryon_prompt(
            avatar_summary="Young Indian woman with warm complexion and graceful smile",
            selected_garments=[catalog[1], catalog[0], catalog[2]],
            selected_accessories=[],
            avatar_gender="female",
            occasion="festive",
        )
        self.assertEqual(total_refs, 4)  # <image1> avatar, <image2> kurta, <image3> dupatta, <image4> salwar
        self.assertIn("Preserve each garment's hem length", prompt)
        self.assertIn("Use exactly the wardrobe items listed here", prompt)
        self.assertIn("Drape the authentic Floral Printed Purple Dupatta with Silver Border from <image3> gracefully across the model's shoulder and cascading down over the arm and side", prompt)

    def test_female_ethnic_pose_avoids_awkward_hand_in_waistband(self):
        """Verify traditional ethnic wear uses graceful fabric-guiding arm pose instead of forced pockets/waistband."""
        from app.core.ai_generation.tryon_stylist import build_qwen_tryon_prompt

        kurta = {
            "garment_index": 0,
            "role": "top",
            "title": "Black Embroidered Knee-Length Kurta",
            "colors": "jet black with beige embroidery",
            "fabric_texture": "fine silk cotton",
            "surface_finish": "matte",
            "has_logo": False,
            "patterns_and_design": "mandarin slit neckline with yoke embroidery and side slits",
        }
        dupatta = {
            "garment_index": 1,
            "role": "drape",
            "title": "Black Sheer Embroidered Dupatta",
            "colors": "black and gold",
            "fabric_texture": "sheer georgette",
            "surface_finish": "delicate shimmer",
            "has_logo": False,
            "patterns_and_design": "embroidered border with floral motifs",
        }
        palazzo = {
            "garment_index": 2,
            "role": "bottom",
            "title": "Black Wide-Leg Palazzo Pants",
            "colors": "solid jet black",
            "fabric_texture": "fluid rayon crepe",
            "surface_finish": "matte",
            "has_logo": False,
            "patterns_and_design": "wide straight leg extending fluidly to ankles",
        }

        prompt, _ = build_qwen_tryon_prompt(
            avatar_summary="Indian woman with poised expression",
            selected_garments=[kurta, dupatta, palazzo],
            selected_accessories=[],
            avatar_gender="female",
            occasion="traditional",
        )

        self.assertIn("Black Embroidered Knee-Length Kurta", prompt)
        self.assertIn("Keep both hands empty", prompt)
        self.assertIn("Use a pocket only if visibly present", prompt)
        # For ethnic wear, the rigid mandate "At least one hand MUST be in a pocket or hooked at the waistband" must NOT appear
        self.assertNotIn("At least one hand MUST be in a pocket or hooked at the waistband", prompt)


if __name__ == "__main__":
    unittest.main()
