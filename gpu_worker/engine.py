"""Shared GPU Inference Core for Arangtik Studio (Qwen/Qwen-Image-2.1-Turbo).

Used by both:
- RunPod Serverless Queue Handler (`rp_handler.py`)
- FastAPI HTTP Microservice (`server.py` for Pods / Dedicated / Multi-GPU nodes)

Zero duplicated model loading or inference logic.
"""
from __future__ import annotations

import gc
import glob
import inspect
import io
import logging
import os
import threading
import time
from typing import Any, Optional

# Lazy CUDA module loading speeds up cold start; expandable_segments reduces multi-image fragmentation on 44-48GB GPUs
os.environ.setdefault("CUDA_MODULE_LOADING", "LAZY")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from dotenv import load_dotenv
from PIL import Image, ImageOps
import torch

load_dotenv()

# Avoid probing optional Hub kernels on cold start. PyTorch provides the reference implementations.
os.environ.setdefault("USE_HUB_KERNELS", "0")

logger = logging.getLogger("qwen21-gpu-worker")

MODEL_ID = os.getenv("QWEN_MODEL_ID", "Qwen/Qwen-Image-2.1-Turbo").strip()
MODEL_PRECISION = "int8_bitsandbytes"
WORKER_VERSION = os.getenv("ARANGTIK_WORKER_VERSION", "4.2.2-qwen21-int8").strip()
API_KEY = os.getenv("QWEN_API_KEY", "").strip()
PRELOAD_MODEL = os.getenv("PRELOAD_MODEL", "false").strip().lower() in ("1", "true", "yes")
AUTO_WARMUP_QWEN = os.getenv("AUTO_WARMUP_QWEN", "true").strip().lower() in ("1", "true", "yes")
FORCE_CPU_OFFLOAD = os.getenv("QWEN_FORCE_CPU_OFFLOAD", "false").strip().lower() in ("1", "true", "yes")
OUTPUT_WIDTH = int(os.getenv("QWEN_OUTPUT_WIDTH", "1024"))
OUTPUT_HEIGHT = int(os.getenv("QWEN_OUTPUT_HEIGHT", "1024"))
DETAIL_REFERENCE_EDGE = 1536

_pipeline = None
_pipeline_warming = False
_pipe_lock = threading.Lock()


def _hub_cache_roots() -> list[str]:
    """Return candidate HuggingFace hub cache directories across RunPod, Pod, and local hosts."""
    roots: list[str] = [
        "/runpod-volume/huggingface-cache/hub",
    ]
    hf_home = os.getenv("HF_HOME", "").strip()
    if hf_home:
        roots.append(os.path.join(hf_home, "hub"))
    roots.append(os.path.expanduser("~/.cache/huggingface/hub"))
    seen: set[str] = set()
    unique: list[str] = []
    for root in roots:
        norm = os.path.normpath(root)
        if norm not in seen:
            seen.add(norm)
            unique.append(root)
    return unique


def resolve_model_source(
    model_id: str,
    required_file: str,
    explicit_env_var: str = "",
) -> tuple[str, bool]:
    """Resolve a HuggingFace model ID to a local cached snapshot directory when available.

    Supports:
    - RunPod Serverless Cached Models (`/runpod-volume/huggingface-cache/hub/models--org--repo/snapshots/...`)
    - Custom mounted directories (`QWEN_LOCAL_MODEL_DIR`)
    - Standard HuggingFace hub cache (`~/.cache/huggingface/hub`)
    """
    if explicit_env_var:
        explicit_dir = os.getenv(explicit_env_var, "").strip()
        if explicit_dir and os.path.exists(os.path.join(explicit_dir, required_file)):
            return explicit_dir, True

    hf_folder_name = f"models--{model_id.replace('/', '--')}"
    for hub_root in _hub_cache_roots():
        snapshots_glob = os.path.join(hub_root, hf_folder_name, "snapshots", "*")
        for snap_dir in sorted(glob.glob(snapshots_glob), reverse=True):
            if os.path.exists(os.path.join(snap_dir, required_file)):
                return snap_dir, True

    return model_id, False


def has_local_qwen_cache() -> bool:
    """Return True if Qwen model weights are already present on disk."""
    _, has_local = resolve_model_source(MODEL_ID, "model_index.json", "QWEN_LOCAL_MODEL_DIR")
    return has_local


def get_gpu_info() -> dict[str, Any]:
    """Return CUDA device telemetry (name, total VRAM, allocated VRAM)."""
    if not torch.cuda.is_available():
        return {"cuda_available": False, "gpu_name": "CPU (No CUDA)", "vram_total_gb": 0.0, "vram_used_gb": 0.0}
    props = torch.cuda.get_device_properties(0)
    total_gb = round(props.total_memory / (1024 ** 3), 2)
    used_gb = round(torch.cuda.memory_allocated(0) / (1024 ** 3), 2)
    return {
        "cuda_available": True,
        "gpu_name": props.name,
        "vram_total_gb": total_gb,
        "vram_used_gb": used_gb,
    }


def is_pipeline_loaded() -> bool:
    return _pipeline is not None


def is_pipeline_warming() -> bool:
    return _pipeline_warming


def load_qwen21_pipeline():
    """Load the Turbo transformer and Qwen3-VL encoder in INT8."""
    global _pipeline
    if _pipeline is not None:
        return _pipeline

    with _pipe_lock:
        if _pipeline is not None:
            return _pipeline

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU not detected on this server.")

        from diffusers import BitsAndBytesConfig as DiffusersBitsAndBytesConfig
        from diffusers import PipelineQuantizationConfig, QwenImage21Pipeline
        from transformers import BitsAndBytesConfig as TransformersBitsAndBytesConfig

        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        quantization = PipelineQuantizationConfig(
            quant_mapping={
                "transformer": DiffusersBitsAndBytesConfig(load_in_8bit=True),
                "text_encoder": TransformersBitsAndBytesConfig(load_in_8bit=True),
            }
        )
        model_source, has_local = resolve_model_source(MODEL_ID, "model_index.json", "QWEN_LOCAL_MODEL_DIR")
        total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        logger.info(
            "Loading %s from '%s' (cached=%s, precision=%s, other layers=%s, VRAM=%.1f GiB, USE_HUB_KERNELS=%s)...",
            MODEL_ID,
            model_source,
            has_local,
            MODEL_PRECISION,
            dtype,
            total_vram_gb,
            os.environ["USE_HUB_KERNELS"],
        )
        t0 = time.perf_counter()

        pipe = QwenImage21Pipeline.from_pretrained(
            model_source,
            dtype=dtype,
            quantization_config=quantization,
            device_map=None if FORCE_CPU_OFFLOAD else "cuda",
            low_cpu_mem_usage=True,
            local_files_only=has_local,
        )
        for component_name in ("transformer", "text_encoder"):
            if not getattr(pipe.components[component_name], "is_loaded_in_8bit", False):
                raise RuntimeError(f"Qwen {component_name} did not load in INT8.")

        if FORCE_CPU_OFFLOAD:
            pipe.enable_model_cpu_offload()
            logger.info("Enabled model CPU offload (forced=True, VRAM=%.1f GiB).", total_vram_gb)

        # Tensor Core TF32 acceleration & cuDNN auto-tuner
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

        if hasattr(pipe, "disable_attention_slicing"):
            pipe.disable_attention_slicing()

        if hasattr(pipe, "vae"):
            if hasattr(pipe.vae, "disable_slicing"):
                pipe.vae.disable_slicing()
            if hasattr(pipe.vae, "disable_tiling"):
                pipe.vae.disable_tiling()

        _pipeline = pipe
        logger.info("Model %s ready in %.2fs.", MODEL_ID, time.perf_counter() - t0)
        return _pipeline


def preload_models(background_qwen: bool = False) -> None:
    """Preload the Qwen pipeline (blocking or background warmup)."""
    if not background_qwen:
        load_qwen21_pipeline()
        return

    should_warmup = PRELOAD_MODEL or (AUTO_WARMUP_QWEN and has_local_qwen_cache())
    if should_warmup:
        def _bg():
            global _pipeline_warming
            _pipeline_warming = True
            try:
                logger.info("Background Qwen warmup thread started...")
                load_qwen21_pipeline()
                logger.info("Background Qwen warmup complete.")
            except Exception as exc:
                logger.error("Background Qwen warmup failed (will retry on first request): %s", exc)
            finally:
                _pipeline_warming = False

        threading.Thread(target=_bg, daemon=True, name="qwen-warmup").start()


def _cap_pil_edge(img: Image.Image, max_in: int) -> Image.Image:
    """Resize RGB image cleanly with LANCZOS if its longest edge exceeds ``max_in``."""
    w, h = img.size
    if max(w, h) > max_in:
        scale = max_in / float(max(w, h))
        return img.resize((max(64, int(w * scale)), max(64, int(h * scale))), Image.Resampling.LANCZOS)
    return img


def prepare_ref_image(raw_bytes: bytes, max_in: int = 896) -> Image.Image:
    """Decode EXIF-corrected RGB reference image capped cleanly to ``max_in`` max edge."""
    ref_img = ImageOps.exif_transpose(Image.open(io.BytesIO(raw_bytes))).convert("RGB")
    return _cap_pil_edge(ref_img, max_in)


def _adaptive_multi_edge(idx: int, total_refs: int) -> int:
    """Choose VRAM-safe reference image resolution budget while prioritizing <image1> face detail."""
    if total_refs <= 1 or idx == 0:
        return 896
    if total_refs <= 3:
        return 512
    if total_refs <= 5:
        return 448
    return 384


def prepare_ref_images(
    raw_bytes_list: list[bytes], max_in: int | None = None, *, preserve_reference: bool = False
) -> list[Image.Image]:
    """Decode up to 10 EXIF-corrected RGB condition images with adaptive VRAM-safe resolution scaling."""
    if not raw_bytes_list:
        raise ValueError("At least one reference image is required.")
    capped = raw_bytes_list[:10]
    total = len(capped)
    return [
        prepare_ref_image(raw, max_in=(
            DETAIL_REFERENCE_EDGE if preserve_reference and idx == 0
            else (max_in if max_in is not None else _adaptive_multi_edge(idx, total))
        ))
        for idx, raw in enumerate(capped)
    ]


def _set_low_vram_mode(pipe: Any, enabled: bool, slice_attention: bool = False) -> None:
    """Toggle reversible VAE slicing/tiling and optional attention slicing without penalizing fast single-image mode."""
    if hasattr(pipe, "vae"):
        if enabled:
            if hasattr(pipe.vae, "enable_tiling"):
                pipe.vae.enable_tiling()
            if hasattr(pipe.vae, "enable_slicing"):
                pipe.vae.enable_slicing()
        else:
            if hasattr(pipe.vae, "disable_tiling"):
                pipe.vae.disable_tiling()
            if hasattr(pipe.vae, "disable_slicing"):
                pipe.vae.disable_slicing()
    if slice_attention and hasattr(pipe, "enable_attention_slicing"):
        pipe.enable_attention_slicing("max")
    elif not enabled and hasattr(pipe, "disable_attention_slicing"):
        pipe.disable_attention_slicing()


def _is_cuda_oom(exc: BaseException) -> bool:
    """Detect PyTorch CUDA OutOfMemoryError safely across mock/real environments."""
    return "out of memory" in str(exc).lower()


def run_inference_sync(
    ref_img: Image.Image | list[Image.Image],
    prompt: str,
    steps: int = 12,
    guidance_scale: float = 1.4,
    seed: Optional[int] = None,
    width: Optional[int] = None,
    height: Optional[int] = None,
    negative_prompt: Optional[str] = None,
    preserve_reference: bool = False,
    vae_tiling: bool = False,
) -> tuple[bytes, dict[str, str], dict[str, Any]]:
    """Run direct Qwen-Image-2.1-Turbo single or multi-image generation and encode RGB PNG bytes."""
    pipe = load_qwen21_pipeline()
    used_seed = seed if seed is not None else int(time.time()) % 1000000
    generator = torch.Generator("cpu").manual_seed(used_seed)

    ref_list = [ref_img] if isinstance(ref_img, Image.Image) else list(ref_img)[:10]
    if not ref_list:
        raise ValueError("No reference images provided for Qwen-Image-2.1-Turbo inference.")

    is_multi = len(ref_list) > 1
    if is_multi:
        ref_list = [
            img if preserve_reference and idx == 0 else _cap_pil_edge(img, _adaptive_multi_edge(idx, len(ref_list)))
            for idx, img in enumerate(ref_list)
        ]
    pipe_image: Image.Image | list[Image.Image] = ref_list[0] if len(ref_list) == 1 else ref_list

    target_w = int(width) if width and int(width) > 0 else OUTPUT_WIDTH
    target_h = int(height) if height and int(height) > 0 else OUTPUT_HEIGHT

    t0 = time.perf_counter()

    in_sizes = ref_list[0].size if len(ref_list) == 1 else [img.size for img in ref_list]
    logger.info(
        "Running Qwen-Image-2.1-Turbo (size=%dx%d, refs=%d, in=%s) | prompt: %.200s...",
        target_w,
        target_h,
        len(ref_list),
        in_sizes,
        prompt,
    )

    call_params = inspect.signature(pipe.__call__).parameters
    if preserve_reference and ("image" not in call_params or "output_resolution" not in call_params):
        raise RuntimeError("The installed Qwen pipeline does not support detailed image conditioning.")

    vae = getattr(pipe, "vae", None)
    tile_first_attempt = vae_tiling and not is_multi and callable(getattr(vae, "enable_tiling", None)) and callable(
        getattr(vae, "disable_tiling", None)
    )
    peak_vram_allocated_gib = None
    peak_vram_reserved_gib = None
    with _pipe_lock, torch.inference_mode():
        cuda_available = torch.cuda.is_available()
        if cuda_available:
            free_vram, total_vram = torch.cuda.mem_get_info(0)
            logger.info("CUDA VRAM before inference: %.2f GiB free / %.2f GiB total.",
                        free_vram / (1024 ** 3), total_vram / (1024 ** 3))
            if is_multi or free_vram < total_vram * 0.15:
                gc.collect()
                torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(0)

        if is_multi:
            _set_low_vram_mode(pipe, enabled=True, slice_attention=False)

        pipe_kwargs: dict[str, Any] = {
            "prompt": prompt,
            "image": pipe_image,
            "width": target_w,
            "height": target_h,
            "use_kv_cache": len(ref_list) <= 2,
            "generator": generator,
        }
        if preserve_reference and not is_multi:
            ref_width, ref_height = ref_list[0].size
            # Qwen uses this value for its internal reference resize even with explicit output dimensions.
            pipe_kwargs["output_resolution"] = max(1024, round((ref_width * ref_height) ** 0.5))
        if "num_inference_steps" in call_params and steps and steps > 0:
            pipe_kwargs["num_inference_steps"] = int(steps)
        if "true_cfg_scale" in call_params and guidance_scale and guidance_scale > 0:
            pipe_kwargs["true_cfg_scale"] = float(guidance_scale)
        elif "guidance_scale" in call_params and guidance_scale and guidance_scale > 0:
            pipe_kwargs["guidance_scale"] = float(guidance_scale)
        if "negative_prompt" in call_params and negative_prompt:
            pipe_kwargs["negative_prompt"] = str(negative_prompt)

        t_pipe = time.perf_counter()
        retry_after_oom = False
        try:
            if tile_first_attempt:
                vae.enable_tiling()
                logger.info("VAE tiling enabled before first Qwen attempt (%dx%d).", target_w, target_h)

            try:
                result = pipe(**pipe_kwargs)
            except Exception as oom_exc:
                if not _is_cuda_oom(oom_exc):
                    raise
                retry_after_oom = True
                logger.warning(
                    "Qwen CUDA OOM at %dx%d with %d reference(s). Retrying with VAE tiling and sliced "
                    "attention where supported (preserve_reference=%s): %s",
                    target_w,
                    target_h,
                    len(ref_list),
                    preserve_reference,
                    str(oom_exc),
                )

            if retry_after_oom:
                # A live exception traceback can still hold tensors from the failed attempt.
                gc.collect()
                if cuda_available:
                    torch.cuda.empty_cache()
                _set_low_vram_mode(pipe, enabled=True, slice_attention=True)
                if is_multi or not preserve_reference:
                    compact_refs = [
                        img if preserve_reference and idx == 0 else _cap_pil_edge(img, 384)
                        for idx, img in enumerate(ref_list)
                    ]
                    pipe_kwargs["image"] = compact_refs[0] if len(compact_refs) == 1 else compact_refs
                pipe_kwargs["use_kv_cache"] = False
                pipe_kwargs["generator"] = torch.Generator("cpu").manual_seed(used_seed)
                result = pipe(**pipe_kwargs)

            out_img = result.images[0].convert("RGB")
            del result
            logger.info("Qwen pipe execution finished in %.2fs", time.perf_counter() - t_pipe)
        finally:
            if cuda_available:
                peak_vram_allocated_gib = round(torch.cuda.max_memory_allocated(0) / (1024 ** 3), 2)
                peak_vram_reserved_gib = round(torch.cuda.max_memory_reserved(0) / (1024 ** 3), 2)
                logger.info(
                    "CUDA memory for %s inference: peak allocated=%.2f GiB, peak reserved=%.2f GiB, OOM retry=%s.",
                    MODEL_PRECISION,
                    peak_vram_allocated_gib,
                    peak_vram_reserved_gib,
                    retry_after_oom,
                )
            if is_multi or retry_after_oom:
                _set_low_vram_mode(pipe, enabled=False, slice_attention=False)
            elif tile_first_attempt:
                vae.disable_tiling()
            if (is_multi or retry_after_oom) and cuda_available:
                gc.collect()
                torch.cuda.empty_cache()

    t_save = time.perf_counter()
    buf = io.BytesIO()
    compression = 6 if target_w * target_h >= 3_000_000 else 1
    out_img.save(buf, format="PNG", compress_level=compression)
    logger.info("PNG encode finished in %.2fs", time.perf_counter() - t_save)

    elapsed = round(time.perf_counter() - t0, 2)
    gpu_info = get_gpu_info()

    headers = {
        "X-Model-Name": MODEL_ID,
        "X-Model-Precision": MODEL_PRECISION,
        "X-Worker-Version": WORKER_VERSION,
        "X-Pipeline-Class": type(pipe).__name__,
        "X-Conditioning-Applied": str("image" in pipe_kwargs and pipe_image is not None).lower(),
        "X-Reference-Detail-Preserved": str(preserve_reference).lower(),
        "X-GPU-Name": str(gpu_info["gpu_name"]),
        "X-VRAM-GB": str(gpu_info["vram_total_gb"]),
        "X-CUDA-OOM-Retry": str(retry_after_oom).lower(),
        "X-Inference-Time-Sec": str(elapsed),
        "X-Seed": str(used_seed),
    }
    metadata = {
        "model": MODEL_ID,
        "precision": MODEL_PRECISION,
        "worker_version": WORKER_VERSION,
        "pipeline_class": type(pipe).__name__,
        "conditioning_supported": "image" in call_params,
        "conditioning_applied": bool("image" in pipe_kwargs and pipe_image is not None),
        "reference_detail_preserved": preserve_reference,
        "conditioning_mode": "image_and_prompt" if ("image" in call_params) else "text_to_image_only",
        "gpu_name": gpu_info["gpu_name"],
        "vram_total_gb": gpu_info["vram_total_gb"],
        "peak_vram_allocated_gib": peak_vram_allocated_gib,
        "peak_vram_reserved_gib": peak_vram_reserved_gib,
        "cuda_oom_retry": retry_after_oom,
        "inference_time_sec": str(elapsed),
        "seed": str(used_seed),
    }
    if peak_vram_allocated_gib is not None:
        headers["X-Peak-VRAM-Allocated-GiB"] = str(peak_vram_allocated_gib)
        headers["X-Peak-VRAM-Reserved-GiB"] = str(peak_vram_reserved_gib)
    return buf.getvalue(), headers, metadata
