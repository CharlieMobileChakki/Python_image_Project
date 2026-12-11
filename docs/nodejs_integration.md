# Studio & Try-On API Reference

Base URL (local): `http://127.0.0.1:8000` (replace with deployed FastAPI origin in production).

---

## 1. Cloth Studio API

### Endpoint

`POST /api/generate-cloth`

### Description

Generates one **2048 × 2048** white-background studio PNG per detected clothing/garment item from an uploaded apparel image (model-worn or flat-lay). Jewelry categories are rejected on this endpoint (HTTP 422).

### Request

Send `multipart/form-data`.

| Field | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `file` | File | Yes | — | Input clothing/garment image (JPEG, PNG, WebP). |
| `target_garment` | String | No | `all` | Target clothing filter: `all`, `upper_clothes`, `tie`, `pants`, `dress`, `skirt`, `saree`, `lehenga`. |
| `include_base64` | Boolean | No | `false` | Set to `true` to include `output_png_base64` data URI in JSON. |
| `response_format` | String | No | `json` | `json` (default) or `image_direct` for a binary PNG stream (single output only). |
| `custom_prompt` | String | No | — | Optional custom prompt override. |
| `item_count_override` | Integer | No | — | Optional manual quantity override. |

### Response

**HTTP 200** (`application/json` by default, or `image/png` when `response_format=image_direct`):

```json
{
  "status": "success",
  "success": true,
  "job_id": "a1b2c3d4e5",
  "total_garments": 1,
  "garments": [
    {
      "garment_id": "garment_001",
      "category": "upper_clothes",
      "title": "White Cotton Shirt",
      "output_png_url": "http://127.0.0.1:8000/api/outputs/a1b2c3d4e5_001_upper_clothes.png",
      "resolution": "2048x2048",
      "detected_item_count": 1,
      "source_upload_index": 0
    }
  ]
}
```

| Field | Description |
| --- | --- |
| `status`, `success` | `status` is `"success"` or `"partial"`. `success` is `true` when usable results are returned. |
| `job_id` | ID of the generation request. |
| `total_garments` | Number of generated garment images. |
| `garments[]` | Generated items with `garment_id`, `category`, `title`, `output_png_url`, `resolution`, `detected_item_count`, `source_upload_index`, and optional `output_png_base64`. |

Errors return `{ "detail": "..." }` with HTTP `400`, `413`, `415`, `422`, `502`, `503`, or `500`.

---

## 2. Jewelry Studio API

### Endpoint

`POST /api/generate-jewelry`

### Description

Generates one **2048 × 2048** white-background studio PNG per visible jewelry product. A necklace and two matching earrings produce two PNGs (one for the necklace, one containing both earrings). Supports `source_angles` (default, per-photo source view) and `same_product_views` (2–5 angles of one product to produce one hero image + angle gallery).

### Request

Send `multipart/form-data` (JPEG, PNG, WebP; default limit 15 MiB per photo).

| Field | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `file` | File | At least `file` or `files` | — | Single jewelry photo (processed first if both `file` and `files` are sent). |
| `files` | File | At least `file` or `files` | — | Repeat `files` for multiple product photos or angles. |
| `upload_mode` | String | No | `source_angles` | `source_angles` or `same_product_views` (2–5 angles of one product). |
| `generation_mode` | String | No | `seedream` | `seedream` (hosted generation) or `cutout` (local white-background cutout). |
| `jewelry_type` | String | No | `auto` | Category hint: `auto`, `necklace`, `ring`, `earrings`, `bangles`, etc. |
| `response_format` | String | No | `json` | `json`, `image_direct` (single PNG), or `stream_json` (NDJSON progress). |
| `include_base64` | Boolean | No | `false` | Set to `true` to include `output_png_base64` data URI in each result. |
| `custom_prompt` | String | No | — | Legacy parameter (background is fixed to white). |
| `item_count_override` | Integer | No | — | Optional expected physical piece count per photo (`>= 1`). |

### Response

**HTTP 200** (`application/json` by default, or `image/png` when `response_format=image_direct`):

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
| `status`, `success` | `status` is `"success"` or `"partial"`. `success` is `true` when usable results are returned. |
| `job_id` | ID of the generation request. |
| `total_garments` | Number of generated jewelry images. |
| `garments[]` | Generated items with `garment_id`, `category`, `title`, `output_png_url`, `resolution`, `detected_item_count`, `source_upload_index`, and optional `output_png_base64`, `views_analyzed`, `source_angle`, `angle_gallery`, `suggested_angles`. |

Errors return `{ "detail": "..." }` with HTTP `400`, `413`, `415`, `422`, `502`, `503`, or `500`.

---

## 3. Virtual Try-On API

### Endpoint

`POST /api/virtual-tryon`

### Description

Analyzes an uploaded user avatar, wardrobe garments, and accessories, curates outfit combinations, and generates photorealistic virtual try-on images preserving the user's exact face.

### Request

Send `multipart/form-data`.

| Field | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `avatar` | File | Yes | — | User portrait/avatar image whose exact face must be preserved. |
| `garments` | File[] | No | — | General wardrobe garment images (shirts, pants, dresses, kurtas, etc.). |
| `tops` | File[] | No | — | Optional upper-body garments (max 6). |
| `bottoms` | File[] | No | — | Optional lower-body garments. |
| `outerwears` | File[] | No | — | Optional outerwear garments (max 4). |
| `neckwears` | File[] | No | — | Optional neckwear garments (max 4). |
| `drapes` | File[] | No | — | Optional draping garments (dupatta, stole, shawl, scarf). |
| `accessories` | File[] | No | — | Optional accessories (watch, shoes, eyewear, bag, jewelry). |
| `max_combinations` | Integer | No | `2` | Maximum curated outfit combinations to generate (`1` to `4`). |
| `occasion` | String | No | `smart_casual` | Target styling occasion. |
| `photography_style` | String | No | `auto` | `auto`, `premium_studio`, `editorial_lookbook`, `natural_casual`, `traditional_royal`, `streetwear_lifestyle`. |
| `pose_preference` | String | No | `auto` | `auto`, `relaxed_casual`, `confident_executive`, `traditional_graceful`, `classic_catalog`. |
| `quality` | String | No | `auto` | `auto` (1536×2048), `high` (1536×2048), `ultra` (1696×2528), `standard` (832×1152). |
| `custom_prompt` | String | No | — | Optional extra styling prompt note. |
| `include_base64` | Boolean | No | `false` | Set to `true` to include Base64 data URI in JSON. |
| `seed` | Integer | No | — | Optional random seed for reproducibility. |

### Response

**HTTP 200** (`application/json`):

Returns `VirtualTryOnResponse` with curated outfit combinations, generated try-on image URLs (and optional Base64 data URIs when `include_base64=true`), and job metadata.

Errors return `{ "detail": "..." }` with HTTP `400`, `413`, `415`, `422`, `502`, `503`, or `500`.

---

## 4. Avatar Studio API

### Endpoint

`POST /api/generate-avatar` (alias: `POST /api/generate-avatar/photo`)

### Description

Generates a realistic Seedream profile picture with a pastel halo from an uploaded user photo, and reviews the face and expression against the original photograph before returning it.

### Request

Send `multipart/form-data`.

| Field | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `file` | File | Yes | — | User photo (portrait, selfie, or full photo). |
| `style` | String | No | `realistic` | Photo avatar style (legacy values resolve to `realistic`). |
| `halo_color` | String | No | `auto` | `auto`, `soft_blue`, `periwinkle`, `lavender`, `blush_pink`, `mint_green`, `warm_amber`. |
| `doodle_accent` | String | No | `none` | `none`, `auto`, `heart`, `sparks`, `stars`. |
| `quality` | String | No | `standard` | `standard` (1536×1536) or `high` (2048×2048). |
| `response_format` | String | No | `json` | `json` (default) or `image_direct` for a binary PNG stream. |
| `include_base64` | Boolean | No | `false` | Set to `true` to include Base64 data URI in JSON. |
| `custom_prompt` | String | No | — | Legacy field retained for compatibility. |

### Response

**HTTP 200** (`application/json` by default, or `image/png` when `response_format=image_direct`):

Returns `AvatarGenerationResponse` with the generated avatar PNG URL (and optional Base64 data URI when `include_base64=true`).

Errors return `{ "detail": "..." }` with HTTP `400`, `413`, `415`, `422`, `502`, `503`, or `500`.
