"""Live HTTP probe & verification script for Arangtik Studio + Test Lab endpoints."""
from __future__ import annotations

import json
import os
from pathlib import Path
import time

import httpx
from dotenv import load_dotenv


def main() -> None:
    load_dotenv()
    base = "http://127.0.0.1:8000"
    with httpx.Client(timeout=180.0) as client:
        # 1. Wait briefly for server readiness & check /health, /ui, /test-lab
        health = client.get(f"{base}/health")
        health.raise_for_status()
        h_json = health.json()
        print("HEALTH:", json.dumps({
            "status": h_json["status"],
            "version": h_json["version"],
            "model": h_json["model"],
            "workers_live": h_json["hardware"].get("workers_live"),
            "workers_total": h_json["hardware"].get("workers_total"),
            "gpu_name": h_json["hardware"].get("gpu_name"),
        }))

        ui_r = client.get(f"{base}/ui")
        ui_r.raise_for_status()
        assert "/test-lab" in ui_r.text

        lab_r = client.get(f"{base}/test-lab")
        lab_r.raise_for_status()
        assert "Arangtik Test Lab" in lab_r.text

        # 2. Seed key Phase 2.2 real unseen/failed photo IDs cleanly via upload if not present, then inspect /state
        st = client.get(f"{base}/api/test-lab/state").json()
        print("INITIAL_SUMMARY:", json.dumps(st["summary"]))

        # Add our key real Phase 2.2 photos (`jjjj.jpg` checked shirt, `wwwwwwwwwww.jpg` kurta pajama,
        # `a.jfif` 3-pc salwar suit, `Forest green jacket...` unrelated separates) as permanent cases if not already added
        target_real_files = [
            ("input/jjjj.jpg", "jjjj", "upper_clothes", False),
            ("input/wwwwwwwwwww.jpg", "wwwwwwwwwww", "all", False),
            ("input/a.jfif", "a", "all", False),
            ("samples/Forest green jacket, baggy indigo carpenter jeans.png", "Forest green jacket, baggy indigo carpenter jeans", "all", False),
        ]
        existing_by_title = {item["case"]["title"]: item["case"]["case_id"] for item in st["items"]}
        added_ids: list[str] = []
        for rel_path, title, t_cat, pri in target_real_files:
            if title in existing_by_title:
                added_ids.append(existing_by_title[title])
                continue
            p = Path(rel_path)
            if p.exists():
                up = client.post(
                    f"{base}/api/test-lab/cases/upload",
                    files=[("files", (p.name, p.read_bytes(), "image/png" if p.suffix == ".png" else "image/jpeg"))],
                    data={"category": t_cat, "target_garment": t_cat, "priority_gate": str(pri).lower(), "description": title},
                )
                up.raise_for_status()
                cid = up.json()["added"][0]["case_id"]
                added_ids.append(cid)

        # 3. Execute Priority 5 Critical Gate LIVE against RunPod GPU + Route A
        priority_ids = [item["case"]["case_id"] for item in st["items"] if item["case"].get("priority_gate")]
        print("RUNNING_PRIORITY_5_IDS:", priority_ids)
        run_ids = priority_ids + added_ids[:4]
        start_r = client.post(
            f"{base}/api/test-lab/run",
            json={"mode": "selected", "case_ids": run_ids, "concurrency": "auto", "use_cache": False, "stop_on_gate_failure": False},
        )
        start_r.raise_for_status()

        # Poll until completed
        while True:
            time.sleep(2.5)
            cur = client.get(f"{base}/api/test-lab/state").json()
            rs = cur["run_state"]
            print(
                f"PROGRESS: {rs['completed']}/{rs['total']} | active={rs['active']} "
                f"| gpu_sec={rs['gpu_seconds_used']} | cost=${rs['estimated_cost_usd']} | {rs['message']}"
            )
            if not rs["active"]:
                break

        # 4. Print detailed telemetry for executed cases
        final_state = client.get(f"{base}/api/test-lab/state").json()
        for item in final_state["items"]:
            cid = item["case"]["case_id"]
            if cid not in run_ids:
                continue
            r = item["result"] or {}
            v = r.get("validation") or {}
            d = r.get("diagnosis") or {}
            print(
                f"CASE {cid} ({item['case']['title']}): auto={r.get('automated_status')} "
                f"route={r.get('processing_route')} fid={v.get('garment_fidelity_score')} "
                f"dE={v.get('delta_e')} gpu_job={r.get('runpod_job_id') or r.get('gpu_job_id')} "
                f"origin={r.get('execution_origin')} diag={d.get('primary_stage') if d else 'None'}"
            )

        # 5. Test Smart Cache hit on one fresh-run case
        if priority_ids:
            test_cid = priority_ids[0]
            c_run = client.post(
                f"{base}/api/test-lab/run",
                json={"mode": "selected", "case_ids": [test_cid], "concurrency": 1, "use_cache": True},
            )
            c_run.raise_for_status()
            while True:
                time.sleep(0.5)
                cur = client.get(f"{base}/api/test-lab/state").json()
                if not cur["run_state"]["active"]:
                    for it in cur["items"]:
                        if it["case"]["case_id"] == test_cid:
                            print("CACHE_CHECK:", it["result"]["is_cached"], it["result"]["execution_origin"])
                    break

        # 6. Probe all 3 one-click export downloads
        for ep, out_name in (
            ("/api/test-lab/export/visual-summary", "outputs/test_lab/exports/live_visual_summary.png"),
            ("/api/test-lab/export/html", "outputs/test_lab/exports/live_verification_report.html"),
            ("/api/test-lab/export/json", "outputs/test_lab/exports/live_verification_results.json"),
        ):
            er = client.get(f"{base}{ep}")
            er.raise_for_status()
            Path(out_name).write_bytes(er.content)
            print("EXPORT_OK:", ep, len(er.content), "bytes")

        # 7. Probe actual Web UI API endpoint /api/generate-cloth on real photo input/bvv.jfif (Black Embroidered Suit)
        bvv_path = Path("input/bvv.jfif")
        if bvv_path.exists() and os.getenv("MONGODB_ENVIRONMENT", "development").strip().lower() == "development":
            api_r = client.post(
                f"{base}/api/generate-cloth",
                files={"file": ("bvv.jfif", bvv_path.read_bytes(), "image/jpeg")},
                data={"target_garment": "all"},
            )
            api_r.raise_for_status()
            ap = api_r.json()
            print(
                "WEB_UI_API_OK:",
                ap.get("processing_route"),
                "items=", len(ap.get("garments", [])),
                "outfit=", (ap.get("outfit_group") or {}).get("outfit_category"),
                "g0_runpod=", (ap.get("garments") or [{}])[0].get("runpod_job_id"),
                "g0_tier=", ((ap.get("garments") or [{}])[0].get("validation_metrics") or {}).get("quality_tier"),
                "g0_dE=", ((ap.get("garments") or [{}])[0].get("validation_metrics") or {}).get("delta_e"),
            )


if __name__ == "__main__":
    main()
