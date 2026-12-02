# Node.js Integration Guide — Arangtik Garment & Jewelry AI

Complete backend integration reference for connecting a **Node.js / Express / NestJS** server to the Arangtik Python FastAPI service.

> **Important Architecture Rule (Strict Separation)**  
> Cloth and Jewelry have **2 strictly separate APIs** with fail-closed AI validation:
> - **Cloth API** (`POST /api/generate-cloth`) accepts **only clothing/garments** and returns **HTTP 422** if jewelry is uploaded.
> - **Jewelry API** (`POST /api/generate-jewelry`) accepts **only jewelry** and returns **HTTP 422** if clothing is uploaded.

---

## 1. Base URL, Limits & Health Check

- **Base URL:** `http://<PYTHON_HOST>:8000` (local dev: `http://127.0.0.1:8000`)
- **Supported Image Formats:** `image/jpeg`, `image/png`, `image/webp`
- **Max Upload Size:** `15 MB` per file (`MAX_UPLOAD_BYTES` env, default `15 * 1024 * 1024`; `/api/qwen-image` allows `25 MB`)
- **Timeouts:** Generation calls typically take **5–30 seconds** (or longer on cold GPU start), so allow **60–120 seconds** for cloth and a longer per-photo budget for jewelry GPU generation.

### Health Check
- `GET /health` (or `GET /api/health`)

```json
{
  "status": "ok",
  "service": "arangtik-garment-ai",
  "version": "4.1.0",
  "model": "Qwen/Qwen-Image-2.1-Turbo",
  "models_loaded": {
    "openai_vision_configured": true,
    "qwen_gpu_worker_online": true
  },
  "hardware": {
    "gpu_name": "NVIDIA RTX A6000",
    "vram_gb": 48.0,
    "workers_live": 1,
    "workers_total": 1,
    "batch_concurrency": 1
  }
}
```

---

## 2. Cloth API (Clothing / Garments Only)

### `POST /api/generate-cloth`
Generates `1024x1024` white-background studio catalog PNGs from a clothing photo. When `target_garment=all` detects a coordinated outfit such as kurta, salwar and dupatta, it returns one assembled outfit PNG in `garments` with an invisible mannequin presentation. If a wearer is detected in the generated image, Cloth Studio retries once and returns HTTP 503 if the second image still contains a detected wearer. The `outfit_group` lists the physical pieces and points to the same PNG through `complete_outfit_preview`. Assembled outfits are marked for visual review of the pieces, colors and borders.

- **Content-Type:** `multipart/form-data`
- **Strictly Rejects:** Jewelry uploads (`subject === "jewelry"`), non-clothing accessories, portraits without garments, and jewelry `target_garment` values (`necklace`, `ring`, `earrings`, `bangles`) with **HTTP 422**.

#### Form Fields
| Field | Type | Required | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `file` | File | **Yes** | — | Clothing image (`JPG`, `PNG`, `WEBP`, max `15 MB`). **Single file only.** |
| `target_garment` | string | No | `"all"` | `"all"`, `"upper_clothes"`, `"tie"`, `"pants"`, `"dress"`, `"skirt"`, `"saree"`, `"lehenga"` |
| `include_base64` | boolean | No | `false` | If `true`, includes `output_png_base64` data URI in each item |
| `response_format` | string | No | `"json"` | `"json"` (default) or `"image_direct"` (binary PNG stream when 1 item is generated) |
| `custom_prompt` | string | No | `null` | Optional prompt override |
| `item_count_override` | integer | No | `null` | Optional manual quantity override |

#### Success Response (`200 OK`, `response_format="json"`)
```json
{
  "status": "success",
  "success": true,
  "job_id": "a1b2c3d4e5",
  "mode": "studio_generation",
  "processing_route": "route_c_human_worn",
  "total_garments": 1,
  "processing_time_sec": 11.4,
  "execution_time_ms": 11420.5,
  "garments": [
    {
      "garment_id": "garment_001",
      "category": "upper_clothes",
      "title": "Olive Cotton Shirt",
      "recognized_label": "Olive Cotton Shirt",
      "url": "http://127.0.0.1:8000/api/outputs/a1b2c3d4e5_garment_001.png",
      "output_png_url": "http://127.0.0.1:8000/api/outputs/a1b2c3d4e5_garment_001.png",
      "resolution": "1024x1024",
      "presentation_mode": "ghost_mannequin",
      "detected_item_count": 1,
      "output_png_base64": null,
      "validation_metrics": {
        "verified": true,
        "quality_tier": "gold",
        "delta_e": 2.4
      }
    }
  ],
  "outfit_group": null,
  "diagnostics": {}
}
```

#### Wrong-Upload Rejection (`422 Unprocessable Entity`)
If a user uploads a necklace/ring/earrings/bangle to the Cloth feature:
```json
{
  "detail": "Jewelry detected. Please upload clothing/garment photos only to the Cloth API; use /api/generate-jewelry for jewelry."
}
```

---

## 3. Jewelry API (Jewelry Only)

### `POST /api/generate-jewelry`
Generates **one native `2048x2048` studio PNG per uploaded photo**. The backend prepares a detailed prompt from the source photo with OpenAI Vision, then sends that prompt and a lossless PNG reference to the Qwen GPU worker. The prompt adapts the display to the pieces shown and requests a soft white background, visible fine details, and faithful material colors.

The server uses `OPENAI_API_KEY` for prompt preparation and `QWEN_REMOTE_URL` for generation. Deploy the updated HTTP or RunPod GPU worker for the higher-resolution reference path. The default Qwen-Image-2.1-Turbo checkpoint uses its saved 8-step schedule. For a worker configured with the Qwen-Image-2.1 base checkpoint, set `QWEN_JEWELRY_STEPS=40` on the API server.

Native 2K generation may take several minutes per photo. Match client and proxy timeouts to your worker timeout and batch size.

A necklace and matching earrings visible together in one photo appear together in one output. Upload separate photos for separate outputs. Each photo is processed independently.

- **Content-Type:** `multipart/form-data`
- **Strictly Rejects:** Clothing/garment uploads (`subject === "garment"`), non-jewelry accessories (`watch`, `shoes`, `bag`), loose wrist threads, and clothing `jewelry_type` values (`dress`, `shirt`, `pants`, etc.) with **HTTP 422**.

#### Form Fields
| Field | Type | Required | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `files` | File[] | Yes* | — | Repeat `files` for each jewelry photo (`JPG`, `PNG`, `WEBP`, max `15 MB` per photo). |
| `file` | File | No* | — | Single-photo upload field. When sent with `files`, this photo is processed first. |
| `jewelry_type` | string | No | `"auto"` | Category hint shared by the request. Use `"auto"` for a mixed batch. Accepted hints include `"necklace"`, `"ring"`, `"earrings"`, `"bangles"`, `"jhumkas"`, `"kada"`, `"pendant"`, `"choker"`, and `"bracelet"`. |
| `item_count_override` | integer | No | `null` | Manual expected piece count in single-result diagnostics. Matching sets use the count from the source photo. Leave this unset for a batch with varying piece counts. |
| `include_base64` | boolean | No | `false` | Adds `output_png_base64` to each result. |
| `response_format` | string | No | `"json"` | Use `"json"` for batches. `"image_direct"` returns a binary PNG for a single photo. |
| `custom_prompt` | string | No | `null` | Optional studio styling instructions shared by all uploads. |

\* Send at least one photo using either field. Use the exact multipart key `files` for repeated uploads. The API validates every upload before starting generation. If any upload fails validation, the request returns its HTTP error.

#### Success Response (`200 OK`, `response_format="json"`)

`garments[i]` corresponds to upload `i`, starting with `file` if provided, then the repeated `files` parts in order. `total_garments` counts output images. A matching necklace and earring set occupies one entry, with `category: "jewelry_set"`.

```json
{
  "status": "success",
  "success": true,
  "job_id": "f6e5d4c3b2",
  "mode": "jewelry_studio",
  "total_garments": 2,
  "processing_time_sec": 29.6,
  "execution_time_ms": 29620.4,
  "garments": [
    {
      "garment_id": "jewelry_001",
      "category": "jewelry_set",
      "title": "Gold Necklace and Matching Earrings",
      "url": "http://127.0.0.1:8000/api/outputs/f6e5d4c3b2_001_jewelry_jewelry_set.png",
      "output_png_url": "http://127.0.0.1:8000/api/outputs/f6e5d4c3b2_001_jewelry_jewelry_set.png",
      "resolution": "2048x2048",
      "stand_type": "matte_ivory_set_display",
      "detected_item_count": 3
    },
    {
      "garment_id": "jewelry_002",
      "category": "ring",
      "title": "Gold Solitaire Ring",
      "url": "http://127.0.0.1:8000/api/outputs/f6e5d4c3b2_002_jewelry_ring.png",
      "output_png_url": "http://127.0.0.1:8000/api/outputs/f6e5d4c3b2_002_jewelry_ring.png",
      "resolution": "2048x2048",
      "stand_type": "matte_ivory_ring_block",
      "detected_item_count": 1
    }
  ]
}
```

#### Wrong-Upload Rejection (`422 Unprocessable Entity`)
If a user goes into the Jewelry feature and uploads a shirt/dress/jeans:
```json
{
  "detail": "Clothing/garment detected. Please upload jewelry photos only to the Jewelry API; use /api/generate-cloth for clothing."
}
```

---

## 4. Other Available Endpoints

| Endpoint | Method | Purpose | Key Form Fields |
| :--- | :--- | :--- | :--- |
| `/api/qwen-image` | `POST` | Direct **Cloth-only** binary PNG response (`image/png`) | `original_image` (File, max 25 MB), `target_garment`, `prompt`, `steps` (`8`), `guidance_scale` (`1.0`), `seed` |
| `/api/virtual-tryon` | `POST` | Combines compatible uploaded garments and accessories only. Partial looks are framed around the supplied garment. | `avatar` (File), `garments`/`tops`/`bottoms`/`outerwears`/`neckwears`/`drapes` (File[]), `accessories` (File[]), `max_combinations` (`1..4`), `occasion`, `photography_style`, `pose_preference`, `quality` (`auto` / `high` 1536x2048 by default, `ultra` 1696x2528, `standard` 832x1152) |
| `/api/generate-avatar` | `POST` | Realistic or illustrated avatar PNG | `file` (File), `style` (`realistic` / `vector_art` / `digital_illustration` / `anime_portrait`), `quality` (`standard` 1536x1536, `high` 2048x2048), `halo_color`, `doodle_accent`, `response_format` |
| `/api/outputs/{filename}` | `GET` | Download generated PNG image | Path param: `filename` |
| `/api/download-batch-zip/{job_id}` | `GET` | Download all generated PNGs for a `job_id` as `.zip` | Path param: `job_id` |

---

## 5. HTTP Status Codes to Handle in Node.js

| Status | Meaning | Recommended Node.js Handling |
| :--- | :--- | :--- |
| `200` | Success | Return `garments` array / image URL to client |
| `400` | Missing or empty file, or direct PNG requested for a jewelry batch | Return 400 validation message to frontend |
| `413` | File exceeds 15 MB limit | Reject file size on client/API |
| `415` | Unsupported file type (must be JPG/PNG/WEBP) | Reject file format |
| `422` | Wrong item type (e.g., cloth uploaded to jewelry API or jewelry uploaded to cloth API) or invalid category | Pass `detail` directly to frontend user so they upload in the right feature |
| `503` | Prompt preparation or Qwen worker unavailable, or worker lacks support for detailed jewelry generation | Retry or show temporary service unavailable |
| `500` | Unexpected pipeline failure | Log & return generic error |

---

## 6. Node.js Integration Code Examples

### Option A: Native Node.js (Node 18+ / 20+ — Zero Extra Dependencies)

Create a reusable client module `arangtikClient.js`:

```js
import fs from "node:fs/promises";

const AI_BASE_URL = process.env.ARANGTIK_AI_URL || "http://127.0.0.1:8000";

class ArangtikApiError extends Error {
  constructor(status, detail) {
    super(detail || `AI API error (${status})`);
    this.status = status;
    this.detail = detail;
  }
}

async function postFormData(endpoint, formData, timeoutMs = 120_000) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);

  try {
    const res = await fetch(`${AI_BASE_URL}${endpoint}`, {
      method: "POST",
      body: formData,
      signal: controller.signal,
    });

    const contentType = res.headers.get("content-type") || "";
    const payload = contentType.includes("application/json")
      ? await res.json()
      : await res.text();

    if (!res.ok) {
      const detail = typeof payload === "object" ? payload.detail : payload;
      throw new ArangtikApiError(res.status, detail);
    }

    return payload;
  } finally {
    clearTimeout(timer);
  }
}

/**
 * Cloth Studio API (POST /api/generate-cloth)
 * Accepts ONLY clothing/garment images. Rejects jewelry with HTTP 422.
 */
export async function processClothImage({
  buffer,
  filename = "cloth.jpg",
  mimeType = "image/jpeg",
  targetGarment = "all",
  includeBase64 = false,
}) {
  const form = new FormData();
  form.append("file", new Blob([buffer], { type: mimeType }), filename);
  form.append("target_garment", targetGarment);
  form.append("include_base64", String(includeBase64));
  form.append("response_format", "json");

  return postFormData("/api/generate-cloth", form);
}

/**
 * Jewelry Studio API (POST /api/generate-jewelry)
 * Returns one result per jewelry photo, in upload order.
 */
export async function processJewelryImages({
  images, // Array of { buffer, filename, mimeType }
  jewelryType = "auto",
  itemCountOverride = null,
  includeBase64 = false,
}) {
  if (!images || images.length === 0) {
    throw new Error("At least one jewelry image is required.");
  }

  const form = new FormData();
  for (const [index, image] of images.entries()) {
    form.append(
      "files",
      new Blob([image.buffer], { type: image.mimeType || "image/jpeg" }),
      image.filename || `jewelry_${index + 1}.jpg`
    );
  }

  form.append("jewelry_type", jewelryType);
  if (itemCountOverride !== null && itemCountOverride !== undefined) {
    form.append("item_count_override", String(itemCountOverride));
  }
  form.append("include_base64", String(includeBase64));
  form.append("response_format", "json");

  return postFormData("/api/generate-jewelry", form, 900_000 * images.length);
}

/**
 * Download generated studio PNG from output_png_url into a Buffer (e.g. to save to S3/disk)
 */
export async function downloadStudioPng(outputPngUrl) {
  const res = await fetch(outputPngUrl);
  if (!res.ok) {
    throw new Error(`Failed to download studio PNG: HTTP ${res.status}`);
  }
  const arrayBuffer = await res.arrayBuffer();
  return Buffer.from(arrayBuffer);
}

// --- Example usage ---
// const clothBuf = await fs.readFile("./shirt.jpg");
// const clothResult = await processClothImage({ buffer: clothBuf, filename: "shirt.jpg", mimeType: "image/jpeg" });
// console.log(clothResult.garments[0].output_png_url);
//
// const jewelryResult = await processJewelryImages({
//   images: [
//     { buffer: await fs.readFile("./necklace_set.jpg"), filename: "necklace_set.jpg" },
//     { buffer: await fs.readFile("./ring.jpg"), filename: "ring.jpg" },
//   ],
// });
// console.log(jewelryResult.garments.map(item => item.output_png_url));
```

---

### Option B: Express.js Backend Router Example (`multer` + `axios`)

Install dependencies:
```bash
npm install express multer axios form-data
```

```js
import express from "express";
import multer from "multer";
import axios from "axios";
import FormData from "form-data";

const router = express.Router();
const upload = multer({
  storage: multer.memoryStorage(),
  limits: { fileSize: 15 * 1024 * 1024 }, // 15 MB
});

const AI_BASE_URL = process.env.ARANGTIK_AI_URL || "http://127.0.0.1:8000";

function forwardAxiosError(res, err) {
  if (err.response) {
    return res.status(err.response.status).json(err.response.data);
  }
  return res.status(503).json({ detail: "AI service unreachable." });
}

// 1. Express route for Cloth Feature -> calls Python Cloth API
router.post("/studio/cloth", upload.single("image"), async (req, res) => {
  if (!req.file) {
    return res.status(400).json({ detail: "Cloth image is required." });
  }

  try {
    const form = new FormData();
    form.append("file", req.file.buffer, {
      filename: req.file.originalname,
      contentType: req.file.mimetype,
    });
    form.append("target_garment", req.body.target_garment || "all");
    form.append("response_format", "json");

    const { data } = await axios.post(`${AI_BASE_URL}/api/generate-cloth`, form, {
      headers: form.getHeaders(),
      timeout: 120_000,
    });

    return res.json(data);
  } catch (err) {
    return forwardAxiosError(res, err);
  }
});

// 2. Express route for Jewelry Feature -> calls Python Jewelry API
router.post("/studio/jewelry", upload.array("images"), async (req, res) => {
  const files = req.files || [];
  if (!files.length) {
    return res.status(400).json({ detail: "At least one jewelry image is required." });
  }

  try {
    const form = new FormData();
    for (const file of files) {
      form.append("files", file.buffer, {
        filename: file.originalname,
        contentType: file.mimetype,
      });
    }

    form.append("jewelry_type", req.body.jewelry_type || "auto");
    if (req.body.item_count_override) {
      form.append("item_count_override", String(req.body.item_count_override));
    }
    form.append("response_format", "json");

    const { data } = await axios.post(`${AI_BASE_URL}/api/generate-jewelry`, form, {
      headers: form.getHeaders(),
      timeout: 900_000 * files.length,
    });

    return res.json(data);
  } catch (err) {
    return forwardAxiosError(res, err);
  }
});

export default router;
```

---

## 7. Quick cURL Verification Commands

Test Cloth API:
```bash
curl -X POST http://127.0.0.1:8000/api/generate-cloth \
  -F "file=@shirt.jpg;type=image/jpeg" \
  -F "target_garment=all"
```

Test Jewelry API with a matching set and a separate ring:
```bash
curl -X POST http://127.0.0.1:8000/api/generate-jewelry \
  -F "files=@necklace_set.jpg;type=image/jpeg" \
  -F "files=@ring.jpg;type=image/jpeg" \
  -F "jewelry_type=auto"
```
