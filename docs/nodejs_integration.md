# Jewelry Studio API

## Endpoint

`POST /api/generate-jewelry`

Local URL `http://127.0.0.1:8000/api/generate-jewelry`. In production, replace the local origin with the deployed FastAPI origin.

## Description

Generates one **2048 × 2048 studio PNG** per visible jewelry product. A necklace and two matching earrings produce two PNGs: one for the necklace and one containing both earrings. A single visible earring produces a PNG with one earring. Each uploaded photo contributes its own results, in upload order. The API validates all photos before starting generation.

The API uses the original photo to produce a cutout of each visible product on pure white. Product bounds may overlap, such as earrings hanging between the sides of a necklace. For opaque photos, Vision checks that each cutout contains the requested jewelry and that hands, stands and other objects have been removed. If some products pass, the JSON response includes those images, `status: "partial"`, and `diagnostics.cutout_failures` with the affected products and source photo indexes. If every cutout fails, the API returns HTTP 422.

The default `generation_mode=cutout` uses zero Seedream generation credits. Vision still analyzes uploads. A single already isolated transparent PNG uses its alpha channel directly and skips the cutout verification request.

The browser studio accepts one photo and submits `generation_mode=seedream`. This submits one paid Seedream job per detected product. For a photo containing multiple products, each job uses the original photo and instructions specifying its own product and which companions to exclude. The API assigns a display by detected category, such as a necklace bust, earring T-bar, low ring block, or bangle cradle. It checks the original visible jewelry, absence of companion ornaments, and assigned stand before publishing the PNG. Accepted outputs report the assigned `stand_type` and provider job ID in `gpu_job_id`. Set `FLUX1_API_KEY` on the API server to enable this mode.

The full stand fits inside the image. Earring renders show both ends of the velvet T-bar, the upright post and the base, with the earring drops hanging clear. Necklace renders show the bust from its crown through the pedestal.

Rigid circular pieces such as rings and bangles keep the source viewpoint and tilt. The display supports a plain lower or rear edge, leaving original engravings, visible inner decoration, and the band opening clear. Verification compares these views with the original upload.

If a standalone necklace cannot be isolated locally, Seedream mode uses the original photo as its reference. The render must still pass jewelry and stand verification. Local cutout mode requires a valid cutout.

Seedream jobs run concurrently within the server's `MAX_CONCURRENT_JOBS` limit. Output order still follows the inventory. Diagnostics report inventory time, reference size, provider submission and wait times, download time, and final review time. Jobs using an original photo send a high-quality JPEG reference while retaining the requested 2048 × 2048 output.

For two to five angles of one product, use `upload_mode=same_product_views`. The API checks that the photos belong to the same product and extracts the chosen hero photo. The original views return in an angle gallery at their source resolution.

The default `upload_mode=source_angles` preserves each product's source view. The legacy `separate_products` and `catalog_stand` modes use the same white-background treatment.

## Request

Send `multipart/form-data`. Supported formats are JPEG, PNG, and WebP. The default limit is 15 MiB per photo.

| Field | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `file` | File | Send at least one photo via `file` or `files` | — | Single photo. If both fields are sent, this photo is processed first. |
| `files` | File | Send at least one photo via `file` or `files` | — | Repeat the exact field name `files` for each product photo or angle. |
| `upload_mode` | String | No | `source_angles` | Use `source_angles` for each photo's source view or `same_product_views` for one hero image from 2–5 photographs. |
| `generation_mode` | String | No | `cutout` | Use `seedream` for hosted generation with Flux1 credits. |
| `jewelry_type` | String | No | `auto` | Category hint, such as `necklace`, `ring`, `earrings`, or `bangles`. Use `auto` for mixed batches. |
| `response_format` | String | No | `json` | Use `json` for multiple outputs or an angle gallery. `image_direct` returns a single PNG. |
| `include_base64` | Boolean | No | `false` | Set to `true` to include a PNG data URI in each JSON result. |
| `custom_prompt` | String | No | — | Legacy parameter. The background is fixed to white. |
| `item_count_override` | Integer | No | — | Optional expected number of physical pieces per photo. A matching earring pair counts as two pieces and produces one image. A mismatch or an obscured count returns HTTP 422 before generation. With the default Auto count, identified products with obscured counts can still generate. Ignored in `same_product_views`. |

The browser uses `response_format=stream_json` for Seedream in separate-product mode. It receives newline-delimited JSON events and shows each verified PNG as soon as it is available. Use `GET /api/jewelry-jobs/{job_id}/outputs` to recover saved images for a known job after a refresh. In the browser, `/ui?jewelry_job={job_id}` opens that job's saved results.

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
| `garments[].category` | Detected jewelry category. |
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
