# Arangtik Garment AI — API & Node.js Integration Guide

All generation endpoints use `POST` with `multipart/form-data` and are mounted under `/api`.

---

## 1. Cloth Studio — `POST /api/generate-cloth`

Generates a `2048×2048` white-background studio PNG for clothing/garments (rejects jewelry with HTTP `422`).

### Request (`multipart/form-data`)
| Field | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `file` | File | **Required** | Input clothing/garment image (model-worn or flat-lay). |
| `target_garment` | string | `"all"` | Filter: `"all"`, `"upper_clothes"`, `"tie"`, `"pants"`, `"dress"`, `"skirt"`, `"saree"`, `"lehenga"`. |
| `include_base64` | boolean | `true` | Include Base64 data URI in JSON response. |
| `response_format` | string | `"json"` | `"json"` or `"image_direct"` (returns raw `image/png` binary if 1 garment). |
| `custom_prompt` | string | `null` | Optional custom prompt override. |
| `item_count_override` | integer | `null` | Optional manual quantity override. |

### Response (`200 OK` JSON)
```json
{
  "status": "success",
  "success": true,
  "job_id": "a1b2c3d4e5",
  "total_garments": 1,
  "mode": "studio_generation",
  "processing_route": "seedream",
  "processing_time_sec": 12.4,
  "execution_time_ms": 12400,
  "garments": [
    {
      "category": "upper_clothes",
      "recognized_label": "shirt",
      "url": "http://127.0.0.1:8000/api/outputs/cloth_xyz.png",
      "output_png_url": "http://127.0.0.1:8000/api/outputs/cloth_xyz.png",
      "resolution": "2048x2048",
      "base64": "data:image/png;base64,..." 
    }
  ],
  "diagnostics": {}
}
```
*(Note: `base64` is only present when `include_base64=true`.)*

---

## 2. Jewelry Studio — `POST /api/generate-jewelry`

Generates `2048×2048` white-background studio images for jewelry (via Seedream by default, or local cutout).

### Request (`multipart/form-data`)
| Field | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `file` | File | Optional* | Single jewelry photo (or first photo). |
| `files` | File[] | Optional* | Repeat this field for multiple product photos or angles. (*At least one of `file` or `files` is required.) |
| `upload_mode` | string | `"source_angles"` | `"source_angles"`, `"separate_products"`, `"catalog_stand"`, or `"same_product_views"` (2–6 angles of 1 product). |
| `generation_mode` | string | `"seedream"` | `"seedream"` (studio generation) or `"cutout"` (local background removal). |
| `jewelry_type` | string | `"auto"` | Hint: `"auto"`, `"necklace"`, `"ring"`, `"earrings"`, `"bracelet"`, etc. |
| `include_base64` | boolean | `true` | Include Base64 in JSON. |
| `response_format` | string | `"json"` | `"json"`, `"image_direct"` (single image only), or `"stream_json"` (NDJSON progress stream). |
| `item_count_override` | integer | `null` | Optional expected piece count per photo (`>= 1`). |
| `custom_prompt` | string | `null` | Legacy field (jewelry uses a fixed white background). |

### Response (`200 OK` JSON)
Same `ProcessGarmentResponse` structure as Cloth Studio:
- `garments[]` contains `url`, `output_png_url`, `category`, `recognized_label`, `resolution`, and `base64` (if requested).
- `job_id`, `total_garments`, `execution_time_ms`, `status`, `success`.

The API returns completed Seedream images directly. For these images, `validation_metrics.jewelry_fidelity_review` reports `skipped`. The `cutout` mode still checks the extracted jewelry against the source photo.

---

## 3. Avatar Studio — `POST /api/generate-avatar`

Generates a realistic Seedream profile picture with a pastel halo from a user portrait/selfie.

### Request (`multipart/form-data`)
| Field | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `file` | File | **Required** | User photo (portrait, selfie, or full photo with visible face). |
| `style` | string | `"realistic"` | Photo avatar style (legacy values resolve to `"realistic"`). |
| `halo_color` | string | `"auto"` | `"auto"`, `"soft_blue"`, `"periwinkle"`, `"lavender"`, `"blush_pink"`, `"mint_green"`, `"warm_amber"`. |
| `doodle_accent` | string | `"none"` | `"none"`, `"auto"`, `"heart"`, `"sparks"`, `"stars"`. |
| `quality` | string | `"standard"` | `"standard"` (`1536×1536`) or `"high"` (`2048×2048`). |
| `response_format` | string | `"json"` | `"json"` or `"image_direct"` (binary PNG stream). |
| `include_base64` | boolean | `true` | Include Base64 data URI in JSON. |
| `custom_prompt` | string | `null` | Legacy compatibility field. |

### Response (`200 OK` JSON)
Returns `AvatarGenerationResponse` with `status`, `success`, `job_id`, `url` / `output_png_url`, `execution_time_ms`, and `base64` (when `include_base64=true`).

---

## 4. Virtual Try-On — `POST /api/virtual-tryon`

Curates compatible outfit combinations from uploaded garments and accessories and renders them on the user's avatar. Without an explicit `max_combinations`, it generates one look. A candidate must pass both face and outfit review before it can be returned.

### Request (`multipart/form-data`)
| Field | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `avatar` | File | **Required** | User portrait/avatar image (face must be visible). |
| `garments` | File[] | `null` | General wardrobe garments (up to 8). |
| `tops` | File[] | `null` | Upper-body garments (up to 6). |
| `bottoms` | File[] | `null` | Lower-body garments (up to 6). |
| `outerwears` | File[] | `null` | Blazers, jackets, coats (up to 4). |
| `neckwears` | File[] | `null` | Neckties, bowties (up to 4). |
| `drapes` | File[] | `null` | Dupatta, stole, shawl, scarf (up to 4). |
| `accessories` | File[] | `null` | Watch, shoes, sunglasses, bag, jewelry (up to 6). |
| `pose` | File | `null` | Optional pose reference image whose exact body posture, stance, and framing will be matched. If omitted, defaults to a normal straight-facing standing pose. |
| `max_combinations` | integer | `1` when omitted | Upper limit on outfit combinations (`1` to `4`). The published multipart schema retains its previous default annotation (`2`). |
| `occasion` | string | `"smart_casual"` | Target styling occasion. |
| `photography_style` | string | `"auto"` | `"auto"`, `"premium_studio"`, `"editorial_lookbook"`, `"natural_casual"`, `"traditional_royal"`, `"streetwear_lifestyle"`. |
| `pose_preference` | string | `"auto"` | `"auto"`, `"relaxed_casual"`, `"confident_executive"`, `"traditional_graceful"`, `"classic_catalog"`. |
| `quality` | string | `"auto"` | `"auto"` (`1536×2048`), `"high"` (`1536×2048`), `"ultra"` (`1696×2528`), `"standard"` (`832×1152`). |
| `custom_prompt` | string | `null` | Optional extra styling note. |
| `include_base64` | boolean | `true` | Include Base64 in each combination. |
| `seed` | integer | `null` | Optional seed. |

### Response (`200 OK` JSON)
```json
{
  "status": "success",
  "job_id": "f9e8d7c6b5",
  "total_combinations": 2,
  "execution_time_ms": 24500,
  "image_url": "http://127.0.0.1:8000/api/outputs/tryon_1.png",
  "output_png_url": "http://127.0.0.1:8000/api/outputs/tryon_1.png",
  "combinations": [
    {
      "url": "http://127.0.0.1:8000/api/outputs/tryon_1.png",
      "output_png_url": "http://127.0.0.1:8000/api/outputs/tryon_1.png",
      "pose_plan": { "direction": "...", "source": "..." },
      "garment_details": [ ... ],
      "base64": "data:image/png;base64,..."
    }
  ]
}
```
Also sets response headers: `X-Job-Id`, `X-Total-Combinations`, `X-Execution-Time-Ms`.

---

## Why Seedream Generates the Image but It Doesn't Show Up / Return

If Seedream succeeds on the Python server (you see the PNG in `outputs/`) but your Node.js / frontend client doesn't display or receive the image, it is almost always one of these 4 causes:

1. **`include_base64` is `false` by default**:
   - By default, the API only returns a `url` (e.g. `http://127.0.0.1:8000/api/outputs/xyz.png`), **not** the image data itself.
   - **Fix**: Send `include_base64=true` in your `FormData` if you want the image data directly in JSON, **or** fetch the binary PNG from `url` (`GET /api/outputs/{filename}`).
2. **Host / Proxy URL mismatch in `url`**:
   - Python builds `url` using the incoming request's `Host` header. If Node.js calls Python over an internal address (e.g. `http://127.0.0.1:8000` or Docker service name `http://ai-api:8000`) and forwards that `url` to a user's browser, the browser cannot reach `127.0.0.1:8000` or `ai-api:8000`.
   - **Fix**: Either use `include_base64=true`, or have Node.js download the image from `url` and serve/upload it from Node.js, or pass `response_format=image_direct` for single-image endpoints.
3. **`response_format` mismatch**:
   - Default is `"json"`. If your Node.js code expects raw PNG bytes (`arrayBuffer` / `Buffer`), you must send `response_format=image_direct` (supported on `/generate-cloth`, `/generate-jewelry` single image, and `/generate-avatar`).
4. **Jewelry `stream_json` mode**:
   - If `response_format=stream_json` is sent to `/api/generate-jewelry`, the response is an NDJSON stream (`application/x-ndjson`), not a single JSON object. Calling `await res.json()` in Node.js will fail. Use `response_format=json` for standard `res.json()`.

---

## Node.js Integration Example (`fetch` + `FormData`)

```js
import fs from "fs";

const form = new FormData();
const blob = new Blob([fs.readFileSync("./shirt.jpg")], { type: "image/jpeg" });
form.append("file", blob, "shirt.jpg");
form.append("include_base64", "true"); // Ensures image data is returned in JSON
form.append("response_format", "json");

const res = await fetch("https://bg.arangtik.com/api/generate-cloth", {
  method: "POST",
  body: form,
});

if (!res.ok) {
  const err = await res.json();
  throw new Error(err.detail || `HTTP ${res.status}`);
}

const data = await res.json();
// Image URL: data.garments[0].url
// Base64 URI: data.garments[0].base64
console.log(data.garments[0].url);
```
