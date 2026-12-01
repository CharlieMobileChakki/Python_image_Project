"""Small P0 Real-Photo Priority Gate Verification Script against live FastAPI + RunPod GPU server.

Executes ONLY the verified real-photo Priority Gate items via POST /api/test-lab/run (`mode=real_priority_gate`)
so synthetic fixtures and missing originals are strictly excluded from acceptance rates and GPU budget is respected.
"""
from __future__ import annotations

import json
from pathlib import Path
import time

import httpx


def main() -> None:
    base = "http://127.0.0.1:8000"
    with httpx.Client(timeout=240.0) as client:
        st0 = client.get(f"{base}/api/test-lab/state").json()
        print("SIGNATURE:", json.dumps(st0["pipeline_signature"]))
        print("DATASET_SUMMARY_BEFORE:", json.dumps(st0["summary"]))

        # Verify Priority Gate composition strictly separates real vs missing_real_input vs synthetic
        for item in st0["items"]:
            c = item["case"]
            if c.get("priority_gate") or c["dataset_tier"] == "real_regression":
                print(
                    f"  SEEDED: {c['case_id']} | tier={c['dataset_tier']} | missing={c['missing_real_input']} "
                    f"| src={c.get('source_path')} | sha={(c.get('image_sha256') or 'NONE')[:12]}"
                )

        # Trigger ONLY the real-photo priority gate (never all 27+ cases!)
        start_r = client.post(
            f"{base}/api/test-lab/run",
            json={
                "mode": "real_priority_gate",
                "concurrency": "auto",
                "use_cache": True,
                "stop_on_gate_failure": False,
            },
        )
        start_r.raise_for_status()
        print("STARTED:", start_r.json()["state"]["run_state"]["message"])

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

        print("REAL_SUMMARY_AFTER:", json.dumps(cur["summary"]))
        print("SYNTHETIC_SUMMARY:", json.dumps(cur["synthetic_summary"]))

        for item in cur["items"]:
            c = item["case"]
            if not c.get("priority_gate"):
                continue
            r = item["result"] or {}
            v = r.get("validation") or {}
            cs = r.get("component_summary") or {}
            d = r.get("diagnosis") or {}
            print(
                f"\n[{c['case_id']}] {c['title']}\n"
                f"  Tier={c['dataset_tier']} | Exp={c['expected_category']} | Det={r.get('detected_category')} ({r.get('detected_label')})\n"
                f"  Auto={r.get('automated_status') if r else ('missing_real_input' if c.get('missing_real_input') else 'pending')} "
                f"| Route={r.get('processing_route')} | Origin={r.get('execution_origin')}\n"
                f"  Fidelity={v.get('garment_fidelity_score')} | Coverage={v.get('validation_coverage')} | dE={v.get('delta_e')}\n"
                f"  Components={cs} | OutfitGroup={(r.get('outfit_group') or {}).get('outfit_category')}\n"
                f"  GPU_Job={r.get('runpod_job_id') or r.get('gpu_job_id')} | Worker={r.get('worker_version')}\n"
                f"  SHA: src={(r.get('source_image_sha256') or 'N/A')[:12]} crop={(r.get('reference_crop_sha256') or 'N/A')[:12]} out={(r.get('output_image_sha256') or 'N/A')[:12]}\n"
                f"  MetricStates={v.get('metric_states')}\n"
                f"  Errors={v.get('errors')} | DiagStage={d.get('primary_stage') if d else None}"
            )

        # Generate immutable single-snapshot exports
        exp_dir = Path("outputs/test_lab/exports")
        exp_dir.mkdir(parents=True, exist_ok=True)
        pages_meta = client.get(f"{base}/api/test-lab/export/visual-summary/pages?refresh_snapshot=true").json()
        print("\nSNAPSHOT_EXPORT_META:", json.dumps(pages_meta))
        for p in pages_meta["pages"]:
            img_r = client.get(f"{base}{p['url']}")
            img_r.raise_for_status()
            (exp_dir / p["filename"]).write_bytes(img_r.content)
        html_r = client.get(f"{base}/api/test-lab/export/html?refresh_snapshot=false")
        html_r.raise_for_status()
        (exp_dir / "verification_report.html").write_bytes(html_r.content)
        json_r = client.get(f"{base}/api/test-lab/export/json?refresh_snapshot=false")
        json_r.raise_for_status()
        (exp_dir / "verification_results.json").write_bytes(json_r.content)
        print("EXPORTS_WRITTEN: visual_summary pages + verification_report.html + verification_results.json")


if __name__ == "__main__":
    main()
