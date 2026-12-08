"""Verification tests for RunPod Serverless, provider-agnostic GPU routing, and direct 2048x2048 studio flow."""
from __future__ import annotations

import base64
from contextlib import nullcontext
import io
import os
import sys
import tempfile
import types
import unittest
import weakref
from pathlib import Path
from unittest.mock import MagicMock, patch

from PIL import Image


def _make_png_bytes(color=(255, 255, 255), size=(64, 64)) -> bytes:
    img = Image.new("RGB", size, color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class TestProviderAgnosticQwenClient(unittest.TestCase):
    def test_runpod_url_normalization_and_detection(self):
        from app.core.ai_generation import qwen_client

        with patch.dict(
            os.environ,
            {"QWEN_REMOTE_URL": "https://api.runpod.ai/v2/abc123xyz/runsync"},
            clear=False,
        ):
            ok, url = qwen_client.is_gpu_worker_configured()
            self.assertTrue(ok)
            self.assertEqual(url, "https://api.runpod.ai/v2/abc123xyz")
            self.assertTrue(qwen_client._is_runpod_url(url))

    def test_runpod_endpoint_id_fallback(self):
        from app.core.ai_generation import qwen_client

        with patch.dict(
            os.environ,
            {"QWEN_REMOTE_URL": "", "QWEN_GPU_URL": "", "RUNPOD_ENDPOINT_ID": "ep_999"},
            clear=False,
        ):
            ok, url = qwen_client.is_gpu_worker_configured()
            self.assertTrue(ok)
            self.assertEqual(url, "https://api.runpod.ai/v2/ep_999")

    def test_runpod_generate_completed_runsync(self):
        from app.core.ai_generation import qwen_client

        out_b64 = base64.b64encode(_make_png_bytes((20, 180, 40), (128, 128))).decode("ascii")
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "id": "rp-job-1",
            "status": "COMPLETED",
            "delayTime": 0,
            "executionTime": 7650,
            "output": {
                "image_base64": out_b64,
                "metadata": {
                    "model": "Qwen/Qwen-Image-2.1-Turbo",
                    "precision": "int8_bitsandbytes",
                    "gpu_name": "NVIDIA RTX A6000",
                    "vram_total_gb": 48.0,
                    "inference_time_sec": "7.65",
                    "seed": "42",
                },
            },
        }
        mock_client = MagicMock()
        mock_client.__enter__.return_value.post.return_value = mock_resp

        with patch.dict(
            os.environ,
            {"QWEN_REMOTE_URL": "https://api.runpod.ai/v2/ep_test", "RUNPOD_API_KEY": "rpa_test_key"},
            clear=False,
        ), patch("app.core.ai_generation.qwen_client.httpx.Client", return_value=mock_client):
            ref = Image.new("RGB", (256, 256), (255, 255, 255))
            img, meta = qwen_client.generate_garment_via_gpu(
                ref, "studio kurta prompt", width=2048, height=2048, vae_tiling=True
            )

        self.assertEqual(img.size, (128, 128))
        self.assertEqual(img.mode, "RGB")
        self.assertEqual(meta["execution_mode"], "runpod_serverless")
        self.assertEqual(meta["gpu_name"], "NVIDIA RTX A6000")
        self.assertEqual(meta["precision"], "int8_bitsandbytes")
        self.assertEqual(meta["runpod_queue_time_ms"], 0)
        self.assertEqual(meta["runpod_execution_time_ms"], 7650)

        sent_input = mock_client.__enter__.return_value.post.call_args.kwargs["json"]["input"]
        self.assertNotIn("transparent", sent_input)
        self.assertNotIn("pre_clean", sent_input)
        self.assertEqual(sent_input["width"], 2048)
        self.assertEqual(sent_input["height"], 2048)
        self.assertIs(sent_input["vae_tiling"], True)

    def test_tryon_sends_primary_in_lossless_png_with_secondary_jpeg(self):
        from app.core.ai_generation import qwen_client

        face = Image.new("RGB", (1280, 1280), (161, 117, 95))
        garment = Image.new("RGB", (1000, 800), (24, 50, 72))
        response = {
            "image_base64": base64.b64encode(_make_png_bytes()).decode("ascii"),
            "metadata": {"reference_detail_preserved": True},
        }
        endpoint = "https://api.runpod.ai/v2/test"
        with patch.object(qwen_client, "is_gpu_worker_configured", return_value=(True, endpoint)), patch.object(
            qwen_client, "_ordered_urls_for_request", return_value=[endpoint]
        ), patch.object(qwen_client, "_call_runpod_endpoint", return_value=response) as send:
            qwen_client.generate_garment_via_gpu([face, garment], "Try-on", preserve_reference=True)

        payload = send.call_args.args[1]
        self.assertNotIn("vae_tiling", payload)
        raw_face, raw_garment = (base64.b64decode(raw) for raw in payload["images_base64"])
        with Image.open(io.BytesIO(raw_face)) as primary, Image.open(io.BytesIO(raw_garment)) as secondary:
            self.assertEqual((primary.format, primary.size), ("PNG", face.size))
            self.assertEqual(primary.tobytes(), face.tobytes())
            self.assertEqual(secondary.format, "JPEG")
        files = qwen_client._build_http_files_payload([raw_face, raw_garment])
        self.assertEqual([payload[2] for _, payload in files], ["image/png", "image/jpeg"])

    def test_runpod_in_queue_polls_same_job_id_without_duplicate_run(self):
        from app.core.ai_generation import qwen_client

        out_b64 = base64.b64encode(_make_png_bytes((30, 30, 200))).decode("ascii")
        sync_resp = MagicMock(status_code=200)
        sync_resp.json.return_value = {"id": "rp-cold-77", "status": "IN_QUEUE"}

        status_resp = MagicMock(status_code=200)
        status_resp.json.return_value = {
            "id": "rp-cold-77",
            "status": "COMPLETED",
            "delayTime": 92492,
            "executionTime": 86089,
            "output": {"image_base64": out_b64, "metadata": {"gpu_name": "NVIDIA A40"}},
        }

        single_client = MagicMock()
        single_client.__enter__.return_value.post.return_value = sync_resp
        single_client.__enter__.return_value.get.return_value = status_resp

        with patch.dict(
            os.environ,
            {"QWEN_REMOTE_URL": "https://api.runpod.ai/v2/ep_test", "RUNPOD_API_KEY": "rpa_test"},
            clear=False,
        ), patch("app.core.ai_generation.qwen_client.httpx.Client", return_value=single_client), patch(
            "app.core.ai_generation.qwen_client.time.sleep"
        ):
            ref = Image.new("RGB", (128, 128), (255, 255, 255))
            img, meta = qwen_client.generate_garment_via_gpu(ref, "studio saree prompt")

        single_client.__enter__.return_value.post.assert_called_once()
        single_client.__enter__.return_value.get.assert_called_once()
        called_url = single_client.__enter__.return_value.get.call_args[0][0]
        self.assertTrue(called_url.endswith("/status/rp-cold-77"))
        self.assertEqual(img.mode, "RGB")
        self.assertEqual(meta["gpu_name"], "NVIDIA A40")
        self.assertEqual(meta["runpod_job_id"], "rp-cold-77")
        self.assertEqual(meta["runpod_queue_time_ms"], 92492)
        self.assertEqual(meta["runpod_execution_time_ms"], 86089)

    def test_multi_http_round_robin_failover(self):
        from app.core.ai_generation import qwen_client

        png_bytes = _make_png_bytes((90, 90, 90))
        good_resp = MagicMock(
            status_code=200,
            headers={"content-type": "image/png", "X-GPU-Name": "Node-B", "X-Inference-Time-Sec": "6.5"},
            content=png_bytes,
        )

        call_urls = []

        def fake_post(url, **kwargs):
            call_urls.append(url)
            if "node1" in url:
                raise qwen_client.httpx.ConnectError("node1 down")
            return good_resp

        client_cm = MagicMock()
        client_cm.__enter__.return_value.post.side_effect = fake_post

        with patch.dict(
            os.environ,
            {"QWEN_REMOTE_URL": "http://node1:8001,http://node2:8001", "QWEN_API_KEY": "secret"},
            clear=False,
        ), patch("app.core.ai_generation.qwen_client._rr_counter", 0), patch(
            "app.core.ai_generation.qwen_client.httpx.Client", return_value=client_cm
        ), patch("app.core.ai_generation.qwen_client.time.sleep"):
            ref = Image.new("RGB", (128, 128), (255, 255, 255))
            img, meta = qwen_client.generate_garment_via_gpu(ref, "shirt")

        self.assertIn("http://node1:8001/generate", call_urls)
        self.assertIn("http://node2:8001/generate", call_urls)
        self.assertEqual(meta["gpu_name"], "Node-B")
        self.assertEqual(img.size, (64, 64))
        self.assertEqual(img.mode, "RGB")

    def test_flux1_auto_concurrency_is_independent_of_runpod(self):
        from app.api import studio_routes

        with patch.dict(
            os.environ,
            {
                "MAX_CONCURRENT_JOBS": "auto",
                "QWEN_REMOTE_URL": "https://api.runpod.ai/v2/ep_scale",
                "RUNPOD_MAX_WORKERS": "8",
            },
            clear=False,
        ):
            self.assertEqual(studio_routes._resolve_concurrency_limit(), 2)


class TestGpuWorkerAndStudioPipeline(unittest.TestCase):
    def test_direct_cloth_route_uses_native_2k_for_plain_and_embroidered_garments(self):
        from app.api import direct_cloth

        source = Image.new("RGB", (256, 384), "navy")
        route = types.SimpleNamespace(route=direct_cloth.ProcessingRoute.ROUTE_C_HUMAN_WORN)
        plans = [
            {"prompt": "Studio dress", "pattern_and_embroidery": {"has_embroidery": False}},
            {"prompt": "Studio dress", "pattern_and_embroidery": {"has_embroidery": True}},
        ]
        with patch("app.core.image_processing.content_validation.validate_image_subject"), patch.object(
            direct_cloth, "classify_image_processing_route", return_value=route
        ), patch.object(
            direct_cloth, "analyze_garment_and_build_prompts", side_effect=[[plan] for plan in plans]
        ), patch(
            "app.core.pipeline.studio_pipeline.get_optimal_item_reference_crop", return_value=source
        ), patch(
            "app.core.image_processing.validate_product_output", return_value={}
        ), patch.object(
            direct_cloth, "generate_image_via_flux1",
            side_effect=lambda **kwargs: (Image.new("RGB", (kwargs["width"], kwargs["height"]), "teal"), {}),
        ) as generate:
            for has_embroidery in (False, True):
                with self.subTest(has_embroidery=has_embroidery):
                    png, _ = direct_cloth._run_qwen_pipeline_sync(source, "dress", None, 8, 1.0, 42)
                    self.assertEqual(generate.call_args.kwargs["width"], 2048)
                    self.assertEqual(generate.call_args.kwargs["height"], 2048)
                    self.assertTrue(generate.call_args.kwargs["require_native_size"])
                    self.assertIs(generate.call_args.kwargs["reference_image"], source)
                    with Image.open(io.BytesIO(png)) as result:
                        self.assertEqual(result.size, (2048, 2048))
                        self.assertEqual(result.getpixel((1024, 1024)), (0, 128, 128))

    def test_worker_loads_both_qwen_components_in_int8(self):
        class DiffusersInt8:
            def __init__(self, *, load_in_8bit):
                self.load_in_8bit = load_in_8bit

        class TransformersInt8(DiffusersInt8):
            pass

        pipe = MagicMock()
        pipe.components = {
            name: types.SimpleNamespace(is_loaded_in_8bit=True)
            for name in ("transformer", "text_encoder")
        }
        loader = MagicMock(return_value=pipe)
        torch_stub = MagicMock()
        torch_stub.cuda.is_available.return_value = True
        torch_stub.cuda.is_bf16_supported.return_value = True
        torch_stub.cuda.get_device_properties.return_value.total_memory = 24 * 1024**3
        with patch.dict(sys.modules, {"torch": torch_stub}):
            from gpu_worker import engine

        diffusers = types.SimpleNamespace(
            QwenImage21Pipeline=types.SimpleNamespace(from_pretrained=loader),
            PipelineQuantizationConfig=types.SimpleNamespace,
            BitsAndBytesConfig=DiffusersInt8,
        )
        transformers = types.SimpleNamespace(BitsAndBytesConfig=TransformersInt8)

        for force_offload in (False, True):
            with self.subTest(force_offload=force_offload), patch.dict(
                sys.modules, {"diffusers": diffusers, "transformers": transformers}
            ), patch.multiple(engine, _pipeline=None, torch=torch_stub, FORCE_CPU_OFFLOAD=force_offload), patch.object(
                engine, "resolve_model_source", return_value=("cached-model", True)
            ):
                loader.reset_mock()
                pipe.reset_mock()
                self.assertIs(engine.load_qwen21_pipeline(), pipe)
                self.assertIs(engine.load_qwen21_pipeline(), pipe)
                loader.assert_called_once()
                self.assertEqual(loader.call_args.args, ("cached-model",))
                kwargs = loader.call_args.kwargs
                self.assertEqual(kwargs["device_map"], None if force_offload else "cuda")
                self.assertIs(kwargs["dtype"], torch_stub.bfloat16)
                quant_mapping = kwargs["quantization_config"].quant_mapping
                self.assertIs(type(quant_mapping["transformer"]), DiffusersInt8)
                self.assertIs(type(quant_mapping["text_encoder"]), TransformersInt8)
                self.assertTrue(all(config.load_in_8bit for config in quant_mapping.values()))
                self.assertEqual(pipe.enable_model_cpu_offload.call_count, int(force_offload))
                pipe.to.assert_not_called()

        pipe.components["text_encoder"].is_loaded_in_8bit = False
        with patch.dict(sys.modules, {"diffusers": diffusers, "transformers": transformers}), patch.multiple(
            engine, _pipeline=None, torch=torch_stub, FORCE_CPU_OFFLOAD=False
        ):
            with self.assertRaisesRegex(RuntimeError, "text_encoder did not load in INT8"):
                engine.load_qwen21_pipeline()
            self.assertFalse(engine.is_pipeline_loaded())

    def test_runpod_cached_model_snapshot_resolution(self):
        worker_dir = str(Path(__file__).resolve().parent.parent / "gpu_worker")
        if worker_dir not in sys.path:
            sys.path.insert(0, worker_dir)

        fake_torch = types.ModuleType("torch")
        fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)
        fake_torch.bfloat16 = "bfloat16"
        fake_torch.float16 = "float16"
        fake_torch.float32 = "float32"

        with tempfile.TemporaryDirectory() as tmpdir:
            snap = Path(tmpdir) / "models--Qwen--Qwen-Image-2.1-Turbo" / "snapshots" / "rev123"
            snap.mkdir(parents=True)
            (snap / "model_index.json").write_text("{}", encoding="utf-8")

            with patch.dict(sys.modules, {"torch": fake_torch}):
                import engine
                self.assertEqual(engine.OUTPUT_WIDTH, 1024)
                self.assertEqual(engine.OUTPUT_HEIGHT, 1024)
                with patch.object(engine, "_hub_cache_roots", return_value=[tmpdir]):
                    src, cached = engine.resolve_model_source("Qwen/Qwen-Image-2.1-Turbo", "model_index.json")
                    self.assertTrue(cached)
                    self.assertEqual(Path(src), snap)

    def test_rp_handler_generate_and_health(self):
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

        with patch.dict(sys.modules, {"runpod": fake_runpod, "torch": fake_torch}):
            import rp_handler

            health_out = rp_handler.handler({"input": {"action": "health"}})
            self.assertEqual(health_out["status"], "ok")
            self.assertEqual(health_out["precision"], "int8_bitsandbytes")
            self.assertEqual(health_out["output_size"], "1024x1024")
            self.assertNotIn("rmbg_loaded", health_out)

            in_b64 = base64.b64encode(_make_png_bytes((255, 255, 255), (32, 32))).decode("ascii")
            out_bytes = _make_png_bytes((240, 240, 240), (1024, 1024))
            fake_meta = {"model": "Qwen/Qwen-Image-2.1-Turbo", "gpu_name": "RTX A6000", "inference_time_sec": "12.5"}

            with patch.object(rp_handler, "run_inference_sync", return_value=(out_bytes, {}, fake_meta)):
                res = rp_handler.handler(
                    {"input": {"action": "generate", "image_base64": in_b64, "prompt": "kurta"}}
                )

            self.assertIn("image_base64", res)
            self.assertEqual(res["metadata"]["gpu_name"], "RTX A6000")

            detail_source = base64.b64encode(_make_png_bytes(size=(1536, 1100))).decode("ascii")
            with patch.object(rp_handler, "run_inference_sync", return_value=(out_bytes, {}, fake_meta)) as infer:
                result = rp_handler.handler({"input": {
                    "image_base64": detail_source,
                    "prompt": "Stage the matching jewelry set",
                    "width": 2048,
                    "height": 2048,
                    "preserve_reference": True,
                    "vae_tiling": True,
                }})
            self.assertIn("image_base64", result)
            self.assertEqual(infer.call_args.kwargs["ref_img"].size, (1536, 1100))
            self.assertTrue(infer.call_args.kwargs["preserve_reference"])
            self.assertTrue(infer.call_args.kwargs["vae_tiling"])

            garment = base64.b64encode(_make_png_bytes(size=(800, 600))).decode("ascii")
            with patch.object(rp_handler, "run_inference_sync", return_value=(out_bytes, {}, fake_meta)) as infer:
                result = rp_handler.handler({"input": {
                    "images_base64": [detail_source, garment],
                    "prompt": "Try on the requested garment.",
                    "preserve_reference": True,
                }})
            self.assertIn("image_base64", result)
            refs = infer.call_args.kwargs["ref_img"]
            self.assertEqual([image.size for image in refs], [(1536, 1100), (512, 384)])

    def test_http_worker_and_backend_routes_clean(self):
        worker_dir = str(Path(__file__).resolve().parent.parent / "gpu_worker")
        if worker_dir not in sys.path:
            sys.path.insert(0, worker_dir)

        fake_torch = types.ModuleType("torch")
        fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)
        fake_torch.bfloat16 = "bfloat16"
        fake_torch.float16 = "float16"
        fake_torch.float32 = "float32"

        with patch.dict(sys.modules, {"torch": fake_torch}):
            import server
            route_paths = {r.path for r in server.app.routes}
            self.assertTrue({"/health", "/generate", "/jobs"}.issubset(route_paths))
            self.assertNotIn("/remove-background", route_paths)

        from app.main import app as main_app
        main_paths = {getattr(r, "path", None) for r in main_app.routes}
        self.assertTrue({"/health", "/api/health"}.issubset(main_paths))

        from app.api.studio_routes import router as api_router
        from app.api.direct_cloth import reconstruction_router
        api_paths = {getattr(r, "path", None) for r in api_router.routes}
        recon_paths = {getattr(r, "path", None) for r in reconstruction_router.routes}
        self.assertTrue({"/generate-cloth", "/generate-jewelry", "/forward-downstream", "/set-gpu-url"}.issubset(api_paths))
        self.assertNotIn("/background-removal", api_paths)
        self.assertNotIn("/generate-garment", api_paths)
        self.assertNotIn("/jewelry-studio", api_paths)
        self.assertIn("/qwen-image", recon_paths)

    def test_cloth_first_attempt_tiles_vae_without_changing_inference_inputs(self):
        fake_torch = types.ModuleType("torch")
        fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)
        fake_torch.Generator = MagicMock()
        fake_torch.inference_mode = nullcontext

        class FakePipeline:
            def __init__(self):
                self.tiled = False
                self.vae = types.SimpleNamespace(
                    enable_tiling=lambda: setattr(self, "tiled", True),
                    disable_tiling=lambda: setattr(self, "tiled", False),
                )
                self.calls = []

            def __call__(
                self, *, image, width, height, output_resolution, use_kv_cache, num_inference_steps,
                true_cfg_scale, negative_prompt, **kwargs
            ):
                self.calls.append((
                    self.tiled, image, width, height, output_resolution, use_kv_cache,
                    num_inference_steps, true_cfg_scale, negative_prompt,
                ))
                return types.SimpleNamespace(images=[Image.new("RGB", (width, height))])

        reference = Image.new("RGB", (1536, 1536))
        pipe = FakePipeline()
        with patch.dict(sys.modules, {"torch": fake_torch}):
            from gpu_worker import engine

        with patch.object(engine, "torch", fake_torch), patch.object(engine, "load_qwen21_pipeline", return_value=pipe):
            _, _, metadata = engine.run_inference_sync(
                reference, "Studio dress", steps=8, guidance_scale=1.5, seed=42, width=2048, height=2048,
                negative_prompt="person", preserve_reference=True, vae_tiling=True,
            )

        self.assertEqual(pipe.calls, [(True, reference, 2048, 2048, 1536, True, 8, 1.5, "person")])
        self.assertFalse(pipe.tiled)
        self.assertFalse(metadata["cuda_oom_retry"])
        fake_torch.Generator.return_value.manual_seed.assert_called_once_with(42)

    def test_jewelry_oom_retry_releases_failed_attempt_and_keeps_reference(self):
        worker_dir = str(Path(__file__).resolve().parent.parent / "gpu_worker")
        if worker_dir not in sys.path:
            sys.path.insert(0, worker_dir)

        class Allocation:
            pass

        class FakePipeline:
            vae = MagicMock()

            def __init__(self):
                self.calls = []
                self.failed_allocation = None

            def __call__(self, *, image, width, height, output_resolution, use_kv_cache, **kwargs):
                self.calls.append((image, width, height, output_resolution, use_kv_cache))
                if len(self.calls) == 1:
                    activation = Allocation()
                    self.failed_allocation = weakref.ref(activation)
                    raise RuntimeError("CUDA out of memory.")
                return types.SimpleNamespace(images=[Image.new("RGB", (width, height))])

        pipe = FakePipeline()
        gib = 1024 ** 3

        def empty_cache():
            if pipe.failed_allocation is not None:
                self.assertIsNone(pipe.failed_allocation())

        fake_torch = types.ModuleType("torch")
        fake_torch.cuda = types.SimpleNamespace(
            is_available=lambda: True,
            mem_get_info=lambda _: (60 * gib, 96 * gib),
            empty_cache=MagicMock(side_effect=empty_cache),
            reset_peak_memory_stats=MagicMock(),
            max_memory_allocated=lambda _: 22 * gib,
            max_memory_reserved=lambda _: 24 * gib,
        )
        fake_torch.Generator = MagicMock()
        fake_torch.inference_mode = nullcontext

        with patch.dict(sys.modules, {"torch": fake_torch}):
            import engine

            with patch.object(engine, "torch", fake_torch), patch.object(
                engine, "load_qwen21_pipeline", return_value=pipe
            ), patch.object(engine, "get_gpu_info", return_value={"gpu_name": "test", "vram_total_gb": 96}):
                reference = Image.new("RGB", (1536, 1536))
                data, headers, metadata = engine.run_inference_sync(
                    reference, "Stage this jewelry set", width=2048, height=2048, preserve_reference=True
                )

        self.assertEqual(pipe.calls, [
            (reference, 2048, 2048, 1536, True),
            (reference, 2048, 2048, 1536, False),
        ])
        self.assertEqual(fake_torch.cuda.empty_cache.call_count, 2)
        fake_torch.cuda.reset_peak_memory_stats.assert_called_once_with(0)
        self.assertEqual(metadata["peak_vram_allocated_gib"], 22.0)
        self.assertEqual(metadata["peak_vram_reserved_gib"], 24.0)
        self.assertTrue(metadata["cuda_oom_retry"])
        self.assertEqual(headers["X-Model-Precision"], "int8_bitsandbytes")
        pipe.vae.enable_tiling.assert_called_once()
        pipe.vae.disable_tiling.assert_called_once()
        self.assertTrue(metadata["reference_detail_preserved"])
        with Image.open(io.BytesIO(data)) as output:
            self.assertEqual(output.size, (2048, 2048))

    def test_direct_2048_studio_endpoint_and_ui(self):
        from app.core.pipeline import studio_pipeline
        from app.main import STATIC_DIR, app as main_app

        openapi = main_app.openapi()
        paths = openapi["paths"]
        self.assertIn("/api/generate-cloth", paths)
        self.assertIn("/api/generate-jewelry", paths)
        self.assertNotIn("/api/background-removal", paths)
        self.assertNotIn("/api/generate-garment", paths)
        self.assertNotIn("/api/jewelry-studio", paths)
        self.assertIn("/api/qwen-image", paths)
        self.assertIn("/api/forward-downstream", paths)

        ui_html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
        self.assertIn("/api/generate-cloth", ui_html)
        self.assertIn("/api/generate-jewelry", ui_html)
        self.assertIn("modeBtnJewelry", ui_html)
        self.assertIn("jewelryWorkspace", ui_html)
        jewelry_html = ui_html.split('id="jewelryWorkspace"', 1)[1].split('id="tryonWorkspace"', 1)[0]
        self.assertEqual(jewelry_html.count('type="file"'), 1)
        self.assertEqual(jewelry_html.count("<button "), 1)
        self.assertNotIn("<select", jewelry_html)
        self.assertIn("generateJewelry(event)", jewelry_html)
        self.assertIn("trackerStep2", ui_html)
        self.assertNotIn("trackerStep3", ui_html)
        self.assertNotIn("/api/background-removal", ui_html)
        self.assertNotIn("/api/generate-garment", ui_html)
        self.assertNotIn("/api/jewelry-studio", ui_html)
        self.assertNotIn("checkerboard", ui_html)

        style_css = (STATIC_DIR / "style.css").read_text(encoding="utf-8")
        self.assertIn(".studio-output-bg", style_css)
        self.assertNotIn(".checkerboard-bg", style_css)

        root_dir = Path(__file__).resolve().parent.parent
        dockerfile_text = (root_dir / "gpu_worker" / "Dockerfile").read_text(encoding="utf-8")
        reqs_gpu_text = (root_dir / "gpu_worker" / "requirements-gpu.txt").read_text(encoding="utf-8")
        self.assertIn("cuda12.4-cudnn9-runtime", dockerfile_text)
        self.assertIn("ENTRYPOINT []", dockerfile_text)
        self.assertIn("3, 1, 6", dockerfile_text)
        self.assertNotIn("torchaudio", dockerfile_text)
        self.assertNotIn("RMBG", dockerfile_text)
        self.assertIn("jinja2>=3.1.6", reqs_gpu_text)
        self.assertIn("runpod>=1.11.0", reqs_gpu_text)
        self.assertNotIn("scikit-image", reqs_gpu_text)

        fake_plan = [{
            "category": "upper_clothes",
            "recognized_label": "Studio Shirt",
            "prompt": "Clean white studio shirt",
            "box_2d": None,
            "item_count": 1,
        }]
        fake_generated = Image.new("RGB", (2048, 2048), (255, 255, 255))
        fake_generated.putpixel((1025, 1025), (17, 42, 71))

        with patch.object(studio_pipeline, "analyze_garment_and_build_prompts", return_value=fake_plan), patch.object(
            studio_pipeline,
            "generate_image_via_flux1",
            return_value=(fake_generated, {"model": "Qwen/Qwen-Image-2.1-Turbo", "gpu_name": "RTX A6000"}),
        ) as mock_gpu:
            res = studio_pipeline.process_garment_pipeline(
                image_bytes=_make_png_bytes((220, 220, 220), (512, 512)),
                target_garment="upper_clothes",
            )

        self.assertEqual(res["status"], "success")
        self.assertEqual(res["total_garments"], 1)
        self.assertEqual(res["mode"], "studio_generation")
        self.assertNotIn("background_removal_status", res["garments"][0])
        self.assertEqual(mock_gpu.call_args.kwargs["width"], 2048)
        self.assertEqual(mock_gpu.call_args.kwargs["height"], 2048)
        self.assertTrue(mock_gpu.call_args.kwargs["require_native_size"])
        self.assertEqual(res["garments"][0]["resolution"], "2048x2048")
        self.assertEqual(res["garments"][0]["trace"]["generation_dimensions"], [2048, 2048])

        out_path = studio_pipeline.OUTPUT_DIR / res["garments"][0]["image"]
        try:
            with Image.open(out_path) as saved:
                self.assertEqual(saved.size, (2048, 2048))
                self.assertEqual(saved.mode, "RGB")
                self.assertEqual(saved.getpixel((1025, 1025)), (17, 42, 71))
        finally:
            if out_path.exists():
                out_path.unlink()


if __name__ == "__main__":
    unittest.main()
