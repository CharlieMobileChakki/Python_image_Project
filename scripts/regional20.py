"""Run from repository root with python -m scripts.regional20 <stage> <case numbers>."""

import json
import os
import re
import sys
import time
from pathlib import Path
from unittest.mock import patch

import httpx
from dotenv import load_dotenv

load_dotenv()
os.environ["MONGODB_ENVIRONMENT"] = "disabled"
os.environ["CLOTH_FIDELITY_REVIEW_ENABLED"] = "true"
from app.core.image_processing.content_validation import validate_image_subject
from app.core.studio import pipeline as cloth
from app.integrations.openai_usage import response_metrics

ROOT = Path("test_output/regional20")
CASES = [
    "Punjabi woman, deep green knee-length embroidered kameez, pleated maroon Patiala salwar, sheer gold phulkari dupatta, jhumkas",
    "Punjabi Sikh man, ivory kurta pajama with navy waistcoat, matching tied turban",
    "Tamil woman, peacock teal Kanjeevaram silk sari broad magenta gold zari borders, matching short-sleeve blouse",
    "Kerala man, white gold-bordered kasavu mundu, light green shirt, ivory gold-edged angavastram over left shoulder",
    "Bihari man, cream kurta, pleated white dhoti, red check cotton gamcha",
    "Rajasthani woman in Rajputi poshak, orange ghagra, embroidered kanchli and kurti with translucent bandhej odhni over head, borla",
    "Gujarati man wearing flared embroidered white kediyu with mirror work and red gathered dhoti",
    "Bengali woman in white red-bordered cotton atpoure saree, red blouse, shakha pola bangles",
    "Maharashtrian woman in purple Nauvari sari tucked between legs, green choli, nose ring",
    "Kashmiri man in loose charcoal wool pheran, white trousers, karakul cap",
    "Kashmiri woman in teal embroidered pheran, pale trousers, patterned headscarf",
    "Assamese woman in cream muga silk mekhela and distinct red motif chador with red blouse",
    "Manipuri Meitei woman in striped woven phanek, fitted blouse and translucent white innaphi",
    "North Indian bride in deep red heavy embroidered lehenga choli, translucent dupatta, necklace, earrings and bangles",
    "Indian man in indigo long brocade sherwani over ivory churidar, stole",
    "woman in black abaya, open camel coat and burgundy hijab",
    "man in layered winter look navy puffer jacket, rust cable sweater and blue jeans",
    "woman in asymmetric contemporary Indian fusion printed tunic, wide trousers and short denim jacket",
    "athletic woman in zip track jacket, t-shirt and full-length track pants",
    "man in three piece grey business suit with waistcoat, white shirt, striped tie",
]
send = httpx.Client.send


def measured(client, req, **kw):
    start = time.monotonic()
    response = None
    row = {"stage": stage, "host": req.url.host, "method": req.method}
    try:
        response = send(client, req, **kw)
        row["http"] = response.status_code
        if req.url.host == "api.openai.com":
            if response.status_code == 429:
                row["limit_reset"] = response.headers.get("x-ratelimit-reset-tokens")
            row.update(response_metrics(response, "gpt-4o-mini"))
        if req.url.host == "flux1.ai" and "json" in response.headers.get(
            "content-type", ""
        ):
            obj = response.json()
            row.update(
                {
                    k: obj[k]
                    for k in ("id", "status", "credits", "credits_refunded")
                    if k in obj
                }
            )
        return response
    finally:
        row["seconds"] = round(time.monotonic() - start, 2)
        with (folder / "calls.jsonl").open("a") as f:
            print(json.dumps(row), file=f)


def save(name, data):
    (folder / (name + ".json")).write_text(
        json.dumps(data, default=str, indent=2), encoding="utf8"
    )


def read(name):
    return json.loads((folder / (name + ".json")).read_text(encoding="utf8"))


def run(n):
    data = (ROOT / "sources" / f"{n}.png").read_bytes()
    cloth.OUTPUT_DIR = folder
    if stage == "inventory":
        validation = validate_image_subject(data, expected="garment")
        save("validation", validation)
        plans = cloth.analyze_garment_and_build_prompts(
            cloth.load_image_bytes(data, normalize_color=False)
        )
        return plans
    if stage == "wrap_check":
        plans = read("inventory")
        i = next(i for i, x in enumerate(plans) if x["category"] == "saree")
        item, *_ = cloth._process_single_planned_garment(
            i,
            plans[i],
            len(plans),
            cloth.load_image_bytes(data, normalize_color=False),
            f"check{n:02}",
            False,
            None,
        )
        return item
    if stage == "cloth":
        plans = read("inventory")
        if (
            not plans
            or len(plans) > 6
            or any("fallback" in str(p.get("prompt_source")) for p in plans)
        ):
            raise ValueError("Uncertain inventory. Check before rendering.")
        image = cloth.load_image_bytes(data, normalize_color=False)
        items = []
        for i, plan in enumerate(plans):
            name = f"piece{i}"
            if not (folder / (name + ".json")).exists():
                item, *_ = cloth._process_single_planned_garment(
                    i, plan, len(plans), image, f"regional{n:02}", False, None
                )
                save(name, item)
            items.append(read(name))
        return items
    if stage == "jewelry":
        return cloth.process_garment_pipeline(
            data, target_garment="auto", force_jewelry=True, job_id=f"jewel{n:02}"
        )
    return tryon(n, stage)


def tryon(n, mode):
    import shutil

    from app.core.tryon.pipeline import process_virtual_tryon_pipeline

    if mode not in ("single", "full", "male", "recheck"):
        raise ValueError("Unknown stage")
    items = read("cloth")
    if mode in ("single", "male"):
        items = items[:1]
    ref = Path("samples/face image") / (
        "face sample.jpeg"
        if re.search(r"\bman\b", CASES[n - 1])
        else ["face.jpeg", "face2.jpeg", "IMG_3091.jpg"][n % 3]
    )
    shutil.copyfile(
        ref,
        folder
        / (mode + "-portrait.jpg" if mode in ("male", "recheck") else "portrait.jpg"),
    )
    avatar = ref.read_bytes()
    validate_image_subject(avatar, expected="portrait")
    entries = []
    for item in items:
        path = folder / item["image"]
        if item["presentation_mode"] == "source_fabric_detail":
            raise ValueError("Partial fabric only")
        entries.append(
            {
                "bytes": path.read_bytes(),
                "role_hint": {
                    "pants": "bottom",
                    "dupatta": "drape",
                }.get(item["category"], "auto"),
                "filename": item["recognized_label"] + ".png",
            }
        )
    accessories = []
    if mode == "full" and (folder / "jewelry.json").exists():
        for jewel in read("jewelry")["garments"]:
            cloth._reject_jewelry_wearer(
                cloth.load_image_bytes((folder / jewel["image"]).read_bytes())
            )
            accessories.append(
                {
                    "bytes": (folder / jewel["image"]).read_bytes(),
                    "filename": jewel["recognized_label"] + ".png",
                }
            )
    # Use neutral admin mannequins for draped, formal and athletic looks.
    pose = None
    categories = {item["category"] for item in items}
    if re.search(r"\bman\b", CASES[n - 1]):
        pose = Path("samples/pose/man pose") / (
            "Beige Polo Mannequin Outfit.png"
            if n % 2
            else "Faceless Mannequin in Beige Outfit.png"
        )
    elif categories & {"saree", "lehenga", "dress"}:
        pose = Path("samples/pose/womanpose") / (
            "9.png" if "saree" in categories else "8.png"
        )
    elif n % 2:
        pose = Path("samples/pose/womanpose/4.png")
    if pose:
        shutil.copyfile(pose, folder / (mode + "-pose.png"))
    save(
        mode + "-inputs",
        {
            "portrait": ref.name,
            "pose": pose.name if pose else "auto",
            "garments": [x["filename"] for x in entries],
            "accessories": [x["filename"] for x in accessories],
        },
    )

    def progress(event, details):
        if event == "Candidate rendered":
            details["candidate"].save(folder / (mode + "-candidate.png"))
        if event in ("Outfit and pose planned", "Image reviewed", "Wardrobe analyzed"):
            save(mode + "-" + event.split()[0], details)

    return process_virtual_tryon_pipeline(
        avatar,
        entries,
        accessory_entries=accessories,
        pose_reference_bytes=pose.read_bytes() if pose else None,
        output_dir=folder,
        progress=progress,
        occasion="formal" if n in (14, 15, 20) else "smart_casual",
        pose_variant=n,
        custom_prompt="Preserve identity, expression, glasses and hair exactly. Keep all supplied pieces, their original drape and layering. No extra accessories.",
    )


def main():
    global folder, stage
    stage = sys.argv[1]
    if stage not in {
        "inventory",
        "cloth",
        "full",
        "single",
        "male",
        "jewelry",
        "wrap_check",
        "recheck",
    }:
        raise SystemExit("Unknown stage")
    for n in map(int, sys.argv[2:]):
        if not 1 <= n <= 20:
            raise SystemExit("Case number must be 1 through 20")
        folder = ROOT / f"{n:02}"
        folder.mkdir(exist_ok=True)
        if (folder / (stage + ".json")).exists():
            continue
        runs = folder / "runs.jsonl"
        attempts = (
            [json.loads(x) for x in runs.read_text().splitlines()]
            if runs.exists()
            else []
        )
        if sum(x["stage"] == stage for x in attempts) >= 2 or any(
            x["stage"] == stage and not x["error"] for x in attempts
        ):
            print(n, stage, "retry limit", flush=True)
            continue
        started = time.monotonic()
        error = None
        try:
            with patch.object(httpx.Client, "send", measured):
                result = run(n)
            save(stage, result)
            print(n, stage, "done", flush=True)
        except Exception as exc:  # noqa: BLE001 - isolate failures in this batch
            error = re.sub(r"https?://\S+", "[URL]", str(exc))[:350]
            print(n, stage, type(exc).__name__, error, flush=True)
        finally:
            with (folder / "runs.jsonl").open("a") as f:
                print(
                    json.dumps(
                        {
                            "stage": stage,
                            "seconds": round(time.monotonic() - started, 2),
                            "error": error,
                        }
                    ),
                    file=f,
                )


if __name__ == "__main__":
    main()
