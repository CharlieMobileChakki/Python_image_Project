# Node.js Compatibility Summary — Arangtik Garment AI

## Deployed Service URL

`https://bg.arangtik.com`

> **Note:** `_resolve_base_url` in `app/api/studio_routes.py` uses `PUBLIC_BASE_URL` / `X-Forwarded-Host`, and automatically resolves `localhost` / `127.0.0.1` to `https://bg.arangtik.com` so internal URLs never leak.

---

## 1. Cloth Studio — `POST /api/generate-cloth`

### Success (`200 OK`)
```json
{
  "status": "success",
  "success": true,
  "job_id": "a1b2c3d4e5",
  "total_garments": 1,
  "garments": [
    {
      "category": "upper_clothes",
      "recognized_label": "shirt",
      "url": "https://bg.arangtik.com/api/outputs/a1b2c3d4e5_cloth.png",
      "output_png_url": "https://bg.arangtik.com/api/outputs/a1b2c3d4e5_cloth.png",
      "resolution": "2048x2048",
      "output_png_base64": "data:image/png;base64,...",
      "base64": "data:image/png;base64,..."
    }
  ]
}
```

### Error (`400` / `422` / `503` / `500`)
```json
{
  "detail": "Jewelry categories are not supported on the Cloth API. Please use POST /api/generate-jewelry."
}
```

---

## 2. Avatar Studio — `POST /api/generate-avatar`

### Success (`200 OK`)
```json
{
  "status": "success",
  "success": true,
  "job_id": "f1e2d3c4b5",
  "url": "https://bg.arangtik.com/api/outputs/f1e2d3c4b5_avatar.png",
  "output_png_url": "https://bg.arangtik.com/api/outputs/f1e2d3c4b5_avatar.png",
  "avatar_url": "https://bg.arangtik.com/api/outputs/f1e2d3c4b5_avatar.png",
  "resolution": "1536x1536",
  "output_png_base64": "data:image/png;base64,..."
}
```

### Error (`422` / `503` / `500`)
```json
{
  "detail": "<validation or pipeline error message>"
}
```

---

## 3. Virtual Try-On — `POST /api/virtual-tryon`

### Success (`200 OK`)
```json
{
  "status": "success",
  "success": true,
  "job_id": "9a8b7c6d5e",
  "total_combinations": 2,
  "image_url": "https://bg.arangtik.com/api/outputs/9a8b7c6d5e_look_1.png",
  "output_png_url": "https://bg.arangtik.com/api/outputs/9a8b7c6d5e_look_1.png",
  "combinations": [
    {
      "url": "https://bg.arangtik.com/api/outputs/9a8b7c6d5e_look_1.png",
      "output_png_url": "https://bg.arangtik.com/api/outputs/9a8b7c6d5e_look_1.png",
      "output_png_base64": "data:image/png;base64,..."
    }
  ]
}
```

### Error (`400` / `503` / `500`)
```json
{
  "detail": "Virtual try-on failed: <reason>"
}
```

---

## 4. Jewellery Studio — `POST /api/generate-jewelry`

### Success (`200 OK`)
```json
{
  "status": "success",
  "success": true,
  "job_id": "1a2b3c4d5e",
  "total_garments": 1,
  "garments": [
    {
      "category": "necklace",
      "recognized_label": "Necklace",
      "url": "https://bg.arangtik.com/api/outputs/1a2b3c4d5e_jewelry_necklace.png",
      "output_png_url": "https://bg.arangtik.com/api/outputs/1a2b3c4d5e_jewelry_necklace.png",
      "resolution": "2048x2048",
      "output_png_base64": "data:image/png;base64,...",
      "base64": "data:image/png;base64,..."
    }
  ]
}
```

### Error (`400` / `422` / `503` / `500`)
```json
{
  "detail": "Seedream job ... could not be verified..."
}
```
*(Original upload is never returned as success.)*

---

## Tests Result
- Command: `.\.venv\Scripts\python.exe -m pytest tests/test_virtual_tryon.py tests/test_studio_regression.py -q`
- Result: **46 passed, 1 failed** (only `test_full_virtual_tryon_pipeline_saves_pngs_and_preserves_routes_and_ui` failed because it tried to read the intentionally deleted `app/static/index.html`).
