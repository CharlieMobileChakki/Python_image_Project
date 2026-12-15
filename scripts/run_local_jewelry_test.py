"""Run the local Jewelry API with live Seedream and save the JSON response."""

import argparse
import json
import mimetypes
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from urllib.parse import urlsplit

from fastapi.testclient import TestClient
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photo", type=Path, help="Path to one jewelry photo")
    args = parser.parse_args()
    photo = args.photo.resolve()
    if not photo.is_file():
        parser.error(f"Photo not found: {photo}")

    sys.path.insert(0, str(REPO_ROOT))
    os.environ["MONGODB_ENVIRONMENT"] = "disabled"
    from app.config import OUTPUT_DIR
    from app.main import app

    started = perf_counter()
    with TestClient(app) as client, photo.open("rb") as upload:
        response = client.post(
            "/api/generate-jewelry",
            data={
                "upload_mode": "source_angles",
                "generation_mode": "seedream",
                "response_format": "json",
                "include_base64": "false",
            },
            files={"file": (photo.name, upload, mimetypes.guess_type(photo)[0] or "application/octet-stream")},
        )

    payload = response.json()
    garments = payload.get("garments", [])
    errors = []
    if response.is_success and payload.get("total_garments") != len(garments):
        errors.append("total_garments differs from the length of garments.")
    images = []
    for garment in garments:
        image_path = OUTPUT_DIR / Path(urlsplit(garment["output_png_url"]).path).name
        try:
            with Image.open(image_path) as image:
                width, height = image.size
                if image.format != "PNG":
                    raise ValueError("Expected PNG")
                image.verify()
        except (OSError, ValueError, SyntaxError) as exc:
            errors.append(f"{image_path.name}: {exc}")
            continue
        images.append({
            "category": garment["category"],
            "label": garment["recognized_label"],
            "path": str(image_path),
            "width": width,
            "height": height,
        })

    report_dir = OUTPUT_DIR / "local_jewelry_tests"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_id = payload.get("job_id") or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    report_path = report_dir / f"{report_id}.json"
    summary = {
        "source_photo": str(photo),
        "http_status": response.status_code,
        "elapsed_seconds": round(perf_counter() - started, 2),
        "total_garments": payload.get("total_garments"),
        "flux1_credits": payload.get("diagnostics", {}).get("flux1_credits"),
        "images": images,
        "verification_errors": errors,
    }
    report_path.write_text(json.dumps({**summary, "response": payload}, indent=2), encoding="utf-8")
    print(json.dumps({**summary, "report": str(report_path)}, indent=2))
    return 0 if response.is_success and not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
