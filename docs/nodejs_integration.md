# Jewelry Studio API

## Endpoint

`POST /api/generate-jewelry`

Local URL `http://127.0.0.1:8000/api/generate-jewelry`. In production, replace the local origin with the deployed FastAPI origin.

## Description

Generates one **2048 × 2048 studio PNG** per jewelry photo. Matching pieces in one photo, such as a necklace and earrings, appear together in one output. The API validates all photos before generation and processes batch photos in upload order.

For two to five angles of the same piece or matching set, use `upload_mode=same_product_views`. The API checks that the photos belong to the same product, chooses the hero reference, and sends the angles to Qwen for one catalog PNG. The original views return in an angle gallery with their source resolution and no generative edits.

The default `upload_mode=source_angles` makes one studio PNG per uploaded angle. Qwen preserves the visible side, proportions and construction while removing hands and clutter. It selects a display by jewelry type and can lightly level the jewelry on the support. For example, necklaces use an ivory neck bust and rings use a small ivory display box. The older `separate_products` value uses the same behavior. Select `catalog_stand` explicitly to allow a new camera angle or pose.

## Request

Send `multipart/form-data`. Supported formats are JPEG, PNG, and WebP. The default limit is 15 MiB per photo.

| Field | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `file` | File | Send at least one photo via `file` or `files` | — | Single photo. If both fields are sent, this photo is processed first. |
| `files` | File | Send at least one photo via `file` or `files` | — | Repeat the exact field name `files` for each product photo or angle. |
| `upload_mode` | String | No | `source_angles` | Preserve each source angle with `source_angles` or `separate_products`, re-stage with `catalog_stand`, or use `same_product_views` for one hero image from 2–5 photographs. |
| `jewelry_type` | String | No | `auto` | Category hint, such as `necklace`, `ring`, `earrings`, or `bangles`. Use `auto` for mixed batches. |
| `response_format` | String | No | `json` | Use `json` for a batch or an angle gallery. `image_direct` returns only the hero PNG when there is one output. |
| `include_base64` | Boolean | No | `false` | Set to `true` to include a PNG data URI in each JSON result. |
| `custom_prompt` | String | No | — | Styling instructions applied to every photo in the request. |
| `item_count_override` | Integer | No | — | Expected piece count in single-photo diagnostics. Matching sets and grouped views use the detected count. |

The Node.js example uploads one photo and returns the JSON response. Let `fetch` set the multipart content type and boundary.

```javascript
import { readFile } from 'node:fs/promises';

const baseUrl = process.env.JEWELRY_API_BASE_URL ?? 'http://127.0.0.1:8000';
const form = new FormData();
const photo = await readFile('./necklace.jpg');
form.append('file', new Blob([photo], { type: 'image/jpeg' }), 'necklace.jpg');

const response = await fetch(new URL('/api/generate-jewelry', baseUrl), {
  method: 'POST',
  headers: { Accept: 'application/json' },
  body: form,
  signal: AbortSignal.timeout(15 * 60_000),
});

if (!response.ok) {
  const error = await response.json().catch(() => ({}));
  throw new Error(
    typeof error?.detail === 'string'
      ? error.detail
      : `Jewelry API returned HTTP ${response.status}`,
  );
}
const result = await response.json();
console.log(result.garments[0].output_png_url);
```

## Response

**HTTP 200** returns JSON by default. This example shows the main fields.

```json
{
  "status": "success",
  "success": true,
  "job_id": "f6e5d4c3b2",
  "total_garments": 1,
  "garments": [
    {
      "garment_id": "jewelry_001",
      "category": "jewelry_set",
      "title": "Gold Necklace and Matching Earrings",
      "output_png_url": "http://127.0.0.1:8000/api/outputs/f6e5d4c3b2_jewelry_jewelry_set.png",
      "resolution": "2048x2048",
      "detected_item_count": 3
    }
  ]
}
```

| Field | Description |
| --- | --- |
| `status`, `success` | Set to `"success"` and `true` when generation completes. |
| `job_id` | ID of the generation request. |
| `total_garments` | Number of generated jewelry images. |
| `garments` | One result per photo, or one hero result in `same_product_views`. |
| `garments[].garment_id` | ID of the result within the request. |
| `garments[].category` | Detected jewelry category. A matching set can return `jewelry_set`. |
| `garments[].title` | Human-readable jewelry label. |
| `garments[].output_png_url` | Download URL for the generated image. |
| `garments[].resolution` | Output dimensions in pixels. |
| `garments[].detected_item_count` | Number of jewelry pieces detected in the source photo. |
| `garments[].output_png_base64` | PNG data URI included when `include_base64=true`. |
| `garments[].views_analyzed` | Number of uploaded views analyzed for this result. |
| `garments[].source_angle` | Detected camera angle and visible side for a `source_angles` output, when available. |
| `garments[].angle_gallery` | Grouped mode only. Original views in upload order. Each has `upload_index` (zero-based), `angle`, `details`, `url`, pixel `width` and `height`, and `is_hero_reference`. |
| `garments[].suggested_angles` | Grouped mode only. Additional close-ups suggested when details are obscured. |

For one product with `response_format=image_direct`, HTTP 200 returns an `image/png` body.

Errors return a JSON `detail` field.

| HTTP status | Description |
| --- | --- |
| `400` | Missing or empty upload, invalid angle count, or raw PNG requested for a batch. |
| `413` | A photo exceeds the upload limit. |
| `415` | Unsupported image MIME type. |
| `422` | The photo lacks clear, supported jewelry, or a form field is invalid. |
| `503` | Image recognition or GPU generation could not complete. |
| `500` | Unexpected processing error. |
