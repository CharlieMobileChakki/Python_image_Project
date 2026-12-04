# Arangtik Garment AI — Direct 2048×2048 Studio Generator

Lightweight FastAPI orchestrator and web UI that pairs **ChatGPT Vision** with a remote **Qwen/Qwen-Image-2.1-Turbo** GPU worker (RunPod Serverless or HTTP GPU servers) for apparel catalog photos. The jewelry endpoint uses OpenAI Vision for prompt preparation and Qwen for generation, returning native **`2048×2048` PNGs** with matching sets kept together.

## Stack

- **API & Web UI:** Python 3.12 + FastAPI + Uvicorn + HTTPX + OpenCV/Pillow
- **Prompt Generation:** OpenAI Vision (`gpt-4o-mini` / `gpt-4o`)
- **GPU Synthesis:** `Qwen/Qwen-Image-2.1-Turbo` (`bfloat16`) via RunPod Serverless Queue or FastAPI HTTP worker (`gpu_worker/`)

## Quick Setup (Windows / Linux)

```bash
pip install -r requirements.txt
cp .env.example .env
# Set OPENAI_API_KEY, QWEN_REMOTE_URL, RUNPOD_API_KEY in .env
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Open `http://127.0.0.1:8000/` for the Studio UI or `http://127.0.0.1:8000/docs` for Swagger API docs.

## Core Endpoints

Generation uploads are checked by OpenAI Vision before processing. Unsupported or
unclear subjects return HTTP 422 with a JSON `detail` message; recognition outages
return HTTP 503 without generating an image. Portrait inputs require a visible face.
Loose wrist threads are excluded from fashion jewelry; designed bracelets remain
eligible. This check adds one recognition request per uploaded image, including
custom-prompt and direct catalogue requests, and requires OPENAI_API_KEY.

- `POST /api/generate-cloth` — **Cloth-only** 2048×2048 studio generator (`json` response with `url`, or `response_format=image_direct` binary PNG; strictly rejects jewelry uploads with HTTP 422)
- `POST /api/generate-jewelry` — **Jewelry-only** batch jewelry boutique stand generator with one output per photo and matching sets kept together (`2048×2048`; strictly rejects clothing uploads with HTTP 422)
- `POST /api/virtual-tryon` — Multi-garment & accessory virtual try-on (`avatar` + `garments`/`tops`/`bottoms` + optional `accessories` ➔ curated outfit combinations on user avatar)
- `POST /api/qwen-image` — Direct single-image **Cloth-only** PNG response endpoint
- `POST /api/forward-downstream` — Forward generated job PNGs in a single multipart request to an external API
- `GET /api/outputs/{filename}` — Retrieve generated studio PNG
- `GET /health` — Backend and remote GPU cluster health telemetry

Cloth Studio requests native 2048×2048 when the garment analysis identifies embroidery. Other generated garments render at 1024×1024 and are resampled to a 2048×2048 PNG. Both use a lossless reference. Photos already isolated on a catalog background keep the direct processing path and are fitted onto the same canvas. The older `QWEN_APPAREL_SIZE` setting no longer controls these endpoints.

Try-On pairs the uploaded garments first. A selected look missing a top or bottom gets a plain black base layer in that slot. A complete dress or salwar suit already covers both slots. Generated base layers appear in `garment_details` with `is_complementary: true` and `index: null`.

## GPU Worker Deployment

Try-On plans each look's pose with an additional OpenAI request using the existing
Vision-derived garment and accessory descriptions. Explicit pose preferences guide
the planner; Auto lets it choose. Each combination exposes `pose_plan` with its
direction, source and optional rationale. Missing configuration, invalid responses
or planner failures use the existing deterministic pose fallback. This adds request
latency and API cost per look; identity and garment fidelity still require visual QA.

Virtual Try-On defaults to native 1024x1344 generation with a face-reference canvas
of up to 896x896 pixels. The worker preserves the first reference at up to 896 pixels
even with multiple garment references. Restart the API and redeploy the GPU worker
to apply both changes. Existing TRYON_OUTPUT_WIDTH/TRYON_OUTPUT_HEIGHT environment
settings override the default. Use standard quality for a lower-memory preview.
Higher resolution increases GPU memory use and latency; validate on the deployed GPU.
These settings preserve available detail, but cannot recover missing source detail or
guarantee identity similarity at arbitrary zoom levels.

See [docs/runpod_deployment.md](docs/runpod_deployment.md) for RunPod Serverless GitHub deployment and HTTP GPU worker setup.

See [docs/nodejs_integration.md](docs/nodejs_integration.md) for the Jewelry Studio API contract and a Node.js integration example.
