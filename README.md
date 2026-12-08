# Arangtik Garment AI — Direct 2048×2048 Studio Generator

FastAPI and web UI that use **ChatGPT Vision** for photo analysis and **Seedream 5.0 Flash via Flux1.ai** for image generation. Jewelry defaults to a local cutout and offers Seedream as a separate option.

## Stack

- **API & Web UI:** Python 3.12 + FastAPI + Uvicorn + HTTPX + OpenCV/Pillow
- **Prompt Generation:** OpenAI Vision (`gpt-4o-mini` / `gpt-4o`)
- **Image Synthesis:** Seedream 5.0 Flash (`seedream-5-0-flash`) via the hosted Flux1.ai API

## Quick Setup (Windows / Linux)

```bash
pip install -r requirements.txt
cp .env.example .env
# Set OPENAI_API_KEY and FLUX1_API_KEY in .env on the app server.
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Open `http://127.0.0.1:8000/` for the Studio UI or `http://127.0.0.1:8000/docs` for Swagger API docs.

## Core Endpoints

Generation uploads are checked by OpenAI Vision before processing. Unsupported or
unclear subjects return HTTP 422 with a JSON `detail` message; recognition outages
return HTTP 503 without generating an image. Portrait inputs require a visible face.
For a photo of someone wearing both clothing and jewelry, Cloth Studio extracts the
clothing and Jewelry Studio extracts the jewelry.
Loose wrist threads are excluded from fashion jewelry; designed bracelets remain
eligible. This check adds one recognition request per uploaded image, including
custom-prompt and direct catalogue requests, and requires OPENAI_API_KEY.

- `POST /api/generate-cloth` — **Cloth-only** 2048×2048 studio generator (`json` response with `url`, or `response_format=image_direct` binary PNG; strictly rejects jewelry uploads with HTTP 422)
- `POST /api/generate-jewelry` — **Jewelry-only** white-background cutouts with one `2048×2048` image per visible product. A matching earring pair shares one image and its matching necklace gets a separate image. Use `same_product_views` for one hero image from several angles of the same product.
- `POST /api/virtual-tryon` — Multi-garment & accessory virtual try-on (`avatar` + `garments`/`tops`/`bottoms` + optional `accessories` ➔ curated outfit combinations on user avatar)
- `POST /api/qwen-image` — Direct single-image **Cloth-only** PNG response endpoint
- `POST /api/forward-downstream` — Forward generated job PNGs in a single multipart request to an external API
- `GET /api/outputs/{filename}` — Retrieve generated studio PNG
- `GET /health` — Backend health and Flux1.ai configuration status

Cloth Studio requests native 2048×2048 from Seedream for every generated garment, using a lossless reference. Photos already isolated on a catalog background use the direct processing path and are fitted onto the same 2048×2048 canvas.

Seedream 5.0 Flash charges 3 credits per generated image. Two separate generated outputs require two jobs and cost 6 credits. Several pieces rendered together as one outfit require one job. Cloth Studio does not automatically buy a second image when the first output fails a quality check. Network retries reuse the original generation key.

Try-On pairs the uploaded garments first. A selected look missing a top or bottom gets a plain black base layer in that slot. A complete dress or salwar suit already covers both slots. Generated base layers appear in `garment_details` with `is_complementary: true` and `index: null`.

## Hosted generation

Try-On plans each look's pose with an additional OpenAI request using the existing
Vision-derived garment and accessory descriptions. Explicit pose preferences guide
the planner; Auto lets it choose. Each combination exposes `pose_plan` with its
direction, source and optional rationale. Missing configuration, invalid responses
or planner failures use the existing deterministic pose fallback. This adds request
latency and API cost per look; identity and garment fidelity still require visual QA.

Try-On sends the portrait first, followed by the selected garments and accessories. Seedream generates at the closest supported aspect ratio and up to 2K. The backend fits the result to the requested canvas so the existing output dimensions still apply. Seed, step count and guidance fields remain accepted on legacy routes for compatibility. The Seedream API accepts reference photos and prompt text rather than these inference controls.

See [docs/nodejs_integration.md](docs/nodejs_integration.md) for the Jewelry Studio API contract and a Node.js integration example.
