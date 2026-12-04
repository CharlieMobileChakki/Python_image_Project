# RunPod Serverless Deployment Guide
## Pure Qwen/Qwen-Image-2.1-Turbo (Direct White-BG Studio Worker)

This guide explains how to deploy `gpu_worker/` cleanly onto **RunPod Serverless** directly from GitHub—with zero Google Cloud dependencies, zero background-removal model overhead, pay-per-second billing (`$0.00` when idle), and instant provider switching via `.env`.

---

## 1. Architecture Overview

- **`gpu_worker/engine.py`**: Shared inference core for `Qwen/Qwen-Image-2.1-Turbo`. Diffusers uses bitsandbytes to quantize the denoiser and Qwen3-VL encoder when loading the official cached checkpoint. The VAE and other unquantized layers use the worker's usual BF16 or FP16 dtype. Cloth requests use `2048×2048` inference for detected embroidery and `1024×1024` otherwise. Both export a `2048×2048` canvas. The jewelry studio uses native `2048×2048` generation.
- **`gpu_worker/rp_handler.py`**: RunPod Serverless Queue worker (`runpod.serverless.start`). Handles `generate` and `health` jobs safely without cold-start connection drops (also supports `WORKER_MODE=http` fallback to Uvicorn).
- **`gpu_worker/server.py`**: FastAPI HTTP server (`/generate`, `/jobs`, `/health`) sharing `engine.py` for dedicated HTTP Pods/nodes.
- **`app/core/ai_generation/qwen_client.py`**: Backend client that auto-detects **RunPod Serverless** (`https://api.runpod.ai/v2/<ENDPOINT_ID>`) vs **HTTP GPU Server(s)** purely from `.env` with zero code changes.

---

## 2. Deploy on RunPod Console (via GitHub Integration)

1. **Add Wallet Credits:** Load `$10–$25` via **Load credits** in the RunPod dashboard.
2. **Connect GitHub:** Open **RunPod Settings → Connections → Connect GitHub** and authorize access to your repository (`CharlieMobileChakki/Python_image_Project`).
3. **Create Serverless Endpoint:**
   - Go to **Serverless → + New Endpoint → GitHub Repo**.
   - **Repository / Branch:** Select `Python_image_Project` (`main`).
   - **Dockerfile Path:** `gpu_worker/Dockerfile`
   - **Endpoint Type:** **`Queue`**
   - **GPU Configuration:**
     - Select **`Previous generation -> 48 GB`** (`A6000 / A40`, `$1.22/hr`) and optionally **`Latest generation -> 48 GB`** (`L40S / 6000 Ada`) with `Worker priority: Cost`.
     - Start the comparison on the same GPU type as your BF16 baseline. Test a smaller GPU after checking peak VRAM and first-attempt completion on representative jobs.
   - **Workers Scaling:**
     - **Active Workers (Min):** `0` *(no idle cost)*
     - **Max Workers:** `1` (or scale up to `5–10` when needed)
     - **Idle Timeout:** `10` seconds
     - **Initialization / Execution Timeout:** `600` seconds
     - **CUDA Version:** Set the minimum to `12.8` for the default worker image.
   - **Container Disk:** `30 GB` minimum *(Qwen cached weights sit on `/runpod-volume/huggingface-cache`)*.
   - **Cached Models (Important!):** Add **`Qwen/Qwen-Image-2.1-Turbo`** in the **Model** field so RunPod mounts the weights from host NVMe cache.
4. Click **Deploy Endpoint** and wait for the build to complete.

---

## 3. Connect Backend Server (`bg.arangtik.com`)

Copy your **Endpoint ID** and **RunPod API Key** (**Settings → API Keys**) into `.env`:

```env
MAX_CONCURRENT_JOBS=auto
QWEN_REMOTE_URL="https://api.runpod.ai/v2/<YOUR_ENDPOINT_ID>"
RUNPOD_API_KEY="rpa_xxxxxxxxxxxxxxxxxxxx"
RUNPOD_MAX_WORKERS=1
QWEN_TIMEOUT_SECONDS=600
```

Verify health after restart:
```bash
curl -s http://127.0.0.1:8000/health
```

---

## 4. Switching Providers Anytime (Zero Code Edits)

- **Dedicated Pod / Single HTTP Server (`port 8001`):**
  ```env
  QWEN_REMOTE_URL="http://<SERVER_IP>:8001"
  QWEN_API_KEY="your-worker-key"
  ```
- **Multi-Server HTTP Cluster (Automatic Round-Robin + Failover):**
  ```env
  QWEN_REMOTE_URL="http://<IP_1>:8001,http://<IP_2>:8001"
  ```
- **Blackwell GPUs (`B200`, `RTX PRO 6000`, `RTX 5090`):** Use the default PyTorch 2.7.1 / CUDA 12.8 worker image. Rebuild and redeploy if the endpoint still uses the older CUDA 12.4 image. The RTX PRO 6000 requires a PyTorch build that supports `sm_120`. A worker with the older build can load model weights and still fail the CUDA fitness check with `no kernel image is available for execution on the device`.
- **Pre-Blackwell hosts limited to CUDA 12.4:** Build with `--build-arg BASE_IMAGE=pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime`.

## Comparing INT8 with the previous BF16 build

Build the updated worker on a test endpoint. Keep the current RunPod **Model** field pointing to the official Turbo weights. The worker quantizes them at load time, so it still uses the existing checkpoint cache and disk space. This build has no BF16-only loading path.

Submit the same reference, prompt, seed, steps, guidance, and output dimensions to both worker builds. Check the garment details at full size alongside inference time, CUDA OOM retry status, and peak CUDA memory. The INT8 worker reports `int8_bitsandbytes` as its precision and logs PyTorch peak allocated and reserved GiB for each inference, including any retry. If the previous BF16 build only has an OOM snapshot, treat it as an OOM measurement rather than a successful-run peak.

## Checking cold-start and generation time

Optional Hub kernels default to off in this worker to skip repeated probes when the GPU uses PyTorch's reference implementations. Set `USE_HUB_KERNELS=1` on a test endpoint if compatible kernels are available and compare both startup and inference times.

Run the same 2K request twice on the same worker to compare a cold request with a warm one. The garment UI's **Time** tooltip shows RunPod queue and execution times. If the next request usually arrives just after the worker scales down, a longer idle timeout can reuse that worker. An active worker avoids scale-to-zero cold starts and incurs running charges during idle periods.

## Testing model CPU offload for 2K CUDA out-of-memory errors

Set `QWEN_FORCE_CPU_OFFLOAD=true` in the **GPU worker's** environment and restart the worker on a test deployment. This moves components between host RAM and GPU as needed. Offloading may increase generation time and host RAM usage.

Compare the same reference, prompt, seed, and generation settings with and without offload. Check that the offloaded runs complete on the first attempt and compare garment details at full size before enabling it in production. Remove the variable or set it to `false` and restart to load the INT8 pipeline directly on CUDA.

## Troubleshooting a missing C compiler

If a job fails with `Failed to find C compiler`, rebuild and redeploy the GPU worker from the updated `gpu_worker/Dockerfile`. The image installs GCC and the C development headers used by Triton during inference and sets `CC=/usr/bin/gcc`. After the new worker is active, submit a new generation job to verify inference.
