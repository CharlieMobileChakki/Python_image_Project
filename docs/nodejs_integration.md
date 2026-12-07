# Jewelry Studio API

## Endpoint

`POST /api/generate-jewelry`

Local URL `http://127.0.0.1:8000/api/generate-jewelry`. In production, replace the local origin with the deployed FastAPI origin.

## Description

Generates one **2048 × 2048 studio PNG** per visible jewelry product. A necklace and two matching earrings produce two PNGs: one for the necklace and one containing both earrings. A single visible earring produces a PNG with one earring. Each uploaded photo contributes its own results, in upload order. The API validates all photos before starting generation.

Photos of people wearing jewelry are supported. The API extracts the visible jewelry and removes the wearer and clothing from the product image. For overlapping ornaments, it can use the source photo and the product's observed position when a tight crop is unavailable.

Jewelry Studio selects the stand geometry, materials, palette, and setting from each product photo. It stores the selected structure and palette in `.cache/jewelry-stand-history.sqlite3` to prevent reuse. Set `JEWELRY_STAND_HISTORY_PATH` to a persistent file location to carry the history across deployments. In the standard product flow, visible earrings are cut from the original photo and placed onto the generated empty stand. Each product image is compared with the source before it is returned. A clear design mismatch, failed isolation, or a source too unclear to verify returns HTTP 422.

For two to five angles of the same piece or matching set, use `upload_mode=same_product_views`. The API checks that the photos belong to the same product, chooses the hero reference, and sends the angles to Seedream for one catalog PNG. The original views return in an angle gallery with their source resolution and no generative edits.

The default `upload_mode=source_angles` uses each product's visible side and orientation in its source photo. The older `separate_products` value uses the same behavior. `catalog_stand` allows a new camera angle or pose for Seedream renders. Earring cutouts keep the original visible side in either mode.

## Request

Send `multipart/form-data`. Supported formats are JPEG, PNG, and WebP. The default limit is 15 MiB per photo.

| Field | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `file` | File | Send at least one photo via `file` or `files` | — | Single photo. If both fields are sent, this photo is processed first. |
| `files` | File | Send at least one photo via `file` or `files` | — | Repeat the exact field name `files` for each product photo or angle. |
| `upload_mode` | String | No | `source_angles` | Preserve each source angle with `source_angles` or `separate_products`, re-stage with `catalog_stand`, or use `same_product_views` for one hero image from 2–5 photographs. |
| `jewelry_type` | String | No | `auto` | Category hint, such as `necklace`, `ring`, `earrings`, or `bangles`. Use `auto` for mixed batches. |
| `response_format` | String | No | `json` | Use `json` for multiple outputs or an angle gallery. `image_direct` returns a single PNG. |
| `include_base64` | Boolean | No | `false` | Set to `true` to include a PNG data URI in each JSON result. |
| `custom_prompt` | String | No | — | Styling instructions applied to every photo in the request. |
| `item_count_override` | Integer | No | — | Optional expected number of physical pieces per photo. A matching earring pair counts as two pieces and produces one image. A mismatch or an obscured count returns HTTP 422 before generation. With the default Auto count, identified products with obscured counts can still generate. Ignored in `same_product_views`. |

The Node.js example uploads one photo and returns the JSON response. Let `fetch` set the multipart content type and boundary.

```javascript
import { readFile } from 'node:fs/promises';

const baseUrl = process.env.JEWELRY_API_BASE_URL ?? 'http://127.0.0.1:8000';
const form = new FormData();
const photo = await readFile('./necklace-and-earrings.jpg');
form.append('file', new Blob([photo], { type: 'image/jpeg' }), 'necklace-and-earrings.jpg');
form.append('response_format', 'json');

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
for (const item of result.garments) {
  console.log(item.source_upload_index, item.output_png_url);
}
```

## Response

**HTTP 200** returns JSON by default. This example shows the main fields.

```json
{
  "status": "success",
  "success": true,
  "job_id": "f6e5d4c3b2",
  "total_garments": 2,
  "garments": [
    {
      "garment_id": "jewelry_001",
      "category": "necklace",
      "title": "Gold Necklace",
      "output_png_url": "http://127.0.0.1:8000/api/outputs/f6e5d4c3b2_001_jewelry_necklace.png",
      "resolution": "2048x2048",
      "detected_item_count": 1,
      "source_upload_index": 0
    },
    {
      "garment_id": "jewelry_002",
      "category": "earrings",
      "title": "Matching Earring Pair",
      "output_png_url": "http://127.0.0.1:8000/api/outputs/f6e5d4c3b2_002_jewelry_earrings.png",
      "resolution": "2048x2048",
      "detected_item_count": 2,
      "source_upload_index": 0
    }
  ]
}
```

| Field | Description |
| --- | --- |
| `status`, `success` | Set to `"success"` and `true` when generation completes. |
| `job_id` | ID of the generation request. |
| `total_garments` | Number of generated jewelry images. |
| `garments` | One result per visible jewelry product in each photo. Both matching earrings share one result. `same_product_views` returns one hero result. |
| `garments[].garment_id` | ID of the result within the request. |
| `garments[].category` | Detected jewelry category. A matching set analyzed in `same_product_views` can return `jewelry_set`. |
| `garments[].display_style` | The chosen stand name, geometry, materials, primary and accent colors, and setting. |
| `garments[].title` | Human-readable jewelry label. |
| `garments[].output_png_url` | Download URL for the generated image. |
| `garments[].resolution` | Output dimensions in pixels. |
| `garments[].detected_item_count` | Number of jewelry pieces represented by this output. |
| `garments[].source_upload_index` | Zero-based index of the source photo for a jewelry product output. |
| `garments[].output_png_base64` | PNG data URI included when `include_base64=true`. |
| `garments[].views_analyzed` | Number of uploaded views analyzed for this result. |
| `garments[].source_angle` | Detected camera angle and visible side for a `source_angles` output, when available. |
| `garments[].angle_gallery` | Grouped mode only. Original views in upload order. Each has `upload_index` (zero-based), `angle`, `details`, `url`, pixel `width` and `height`, and `is_hero_reference`. |
| `garments[].suggested_angles` | Grouped mode only. Additional close-ups suggested when details are obscured. |

For one product with `response_format=image_direct`, HTTP 200 returns an `image/png` body.

Errors return a JSON `detail` field.

| HTTP status | Description |
| --- | --- |
| `400` | Missing or empty upload, invalid angle count, or raw PNG requested for multiple outputs. |
| `413` | A photo exceeds the upload limit. |
| `415` | Unsupported image MIME type. |
| `422` | The photo lacks clear jewelry, the products could not be separated, the render failed design review, or a form field is invalid. |
| `503` | Image recognition, generation, or design review could not complete. |
| `500` | Unexpected processing error. |
