# Arangtik Garment AI — Direct 2048×2048 Studio Generator

FastAPI and web UI that use **ChatGPT Vision** for photo analysis and **Seedream 5.0 Flash via Flux1.ai** for image generation. Jewelry defaults to a local cutout and offers Seedream as a separate option.

## Stack

- **API & Web UI:** Python 3.12 + FastAPI + Uvicorn + HTTPX + OpenCV/Pillow
- **Prompt Generation:** OpenAI Vision (`gpt-4o-mini` by default)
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

Try-On builds a look from compatible uploaded garments and preserves compatible clothing visible in the original photo. If the source does not show a missing slot, the pipeline favors framing around that area. It uses discreet neutral coverage only when needed. One look is generated when `max_combinations` is omitted. Explicit requests can still specify up to four alternatives.

Upload jewelry in the Try-On `accessories` field for any portrait. Try-On checks the supplied design and wearing position, including each component of a set. Necklaces should sit around the neck, earrings should attach at the earlobes, and bangles should encircle visible wrists. A missing or incorrectly worn item can use the configured correction budget.

## Hosted generation

Try-On uses one OpenAI planning request per look to inspect the portrait and selected
product photos and propose a pose, photography and footwear. Poses that require
substantial facial reconstruction or score poorly on alignment, anatomy or garment
visibility are filtered before rendering. The variation index can select among
similarly scored compatible poses. Each combination exposes `pose_plan` with its
direction, source and optional rationale.

Try-On sends the full original portrait first, then the selected garments and accessories.
When useful and within the model's reference limit, it adds an unmodified crop that
includes the head and visible neck and shoulder context. The generated image must pass
a likeness review and an outfit review that checks pose, anatomy, and face-to-body
continuity. A failed review can use the configured correction budget. Try-On saves
accepted model output without replacing facial pixels. The in-memory garment cache
saves repeat analysis calls for unchanged garment images. Seedream generates at the
closest supported aspect ratio and up to 2K. The backend fits the result to the requested canvas.

`TRYON_QUALITY_RETRIES` defaults to `0` and accepts up to `2` targeted correction attempts per look. A correction attempt is another hosted generation job. Turn it on only when the provider budget allows. Seedream can still miss small logos, deform patterns, change a face, or ignore a pose. Face and outfit reviews are qualitative visual checks.

## Local Try-On dashboard

Run these commands with the project environment active and the existing OpenAI and Flux1 credentials configured.

```powershell
uv pip install -r scripts/requirements-tryon-dashboard.txt
python -m scripts.tryon_dashboard
```

Open the access URL printed in the terminal. Flask listens on loopback port 5051 and defaults to the production Try-On pipeline. The dashboard shows the face angle, chosen pose study, footwear, photography, provider-transmitted prompt, expected and observed pose, quality checks, elapsed time, model calls and provider credits. Use **Try another pose** with the current uploads to test variation. The dashboard retains the latest candidate in memory, including rejected candidates.

Upload an optional **Pose reference** to set the visible stance, hand gestures, head orientation, and framing. Try-On uses the avatar portrait for facial identity and expression. It checks the head turn, tilt and chin angle against the pose reference and reviews the avatar likeness separately. The pose can include essential support, such as a chair or a block. A head-to-floor reference requires a complete figure. Cropped frames and pose mismatches can use the configured correction budget. When local landmarks and a reference slot are available, a pose correction can include a joint-placement guide.

For local body landmark diagnostics, configure `TRYON_POSE_LANDMARKER_MODEL` with a local MediaPipe Pose Landmarker task file in an environment that has MediaPipe installed. Choose **Model benchmark** to test one explicit model or compare multiple models with a shared outfit plan. [Model contracts, setup and live benchmark results](docs/tryon_model_testing.md)

See [docs/nodejs_integration.md](docs/nodejs_integration.md) for the Jewelry Studio API contract and a Node.js integration example.
