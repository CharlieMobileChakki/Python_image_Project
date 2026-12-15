"""Unit & Integration Tests for Arangtik Test Lab Dataset Separation,
Checksum Integrity, Failure Diagnosis, Smart Cache, and Immutable Snapshot Exports.
"""
from __future__ import annotations

import io
import json
from unittest.mock import patch

from PIL import Image

from app.core.test_lab import diagnosis, manager as lab_manager


class TestFailureDiagnosisEngine:
    def test_diagnoses_color_geometry_grouping_and_vision_stages(self):
        color_diag = diagnosis.diagnose_failure({
            "title": "Burgundy Gown",
            "category": "dresses / evening_gown",
            "processing_route": "route_c_human_worn",
            "gpu_invoked": True,
            "runpod_job_id": "rp-123",
            "validation": {
                "detected_count": 1,
                "expected_count": 1,
                "delta_e": 14.2,
                "chromatic_delta": 12.1,
                "lightness_delta": 3.0,
                "geometry_verified": True,
                "neckline_verified": True,
                "errors": ["Major color shift (ΔE 14.2 > 10.0)"],
                "detailed_metrics": {"silhouette_fidelity": 0.94},
            },
        })
        assert color_diag["primary_stage"] == "Colour validation"
        assert any("studio_composer.py" in ref for ref in color_diag["code_references"])

        geom_diag = diagnosis.diagnose_failure({
            "title": "Bell-Bottom Jeans",
            "category": "pants / denim",
            "processing_route": "route_c_human_worn",
            "gpu_invoked": True,
            "runpod_job_id": "rp-456",
            "validation": {
                "detected_count": 1,
                "expected_count": 1,
                "delta_e": 2.1,
                "geometry_verified": False,
                "neckline_verified": True,
                "geometry_metrics": {"errors": ["Bell-bottom flare ratio flattened"]},
                "errors": ["Bell-bottom flare ratio flattened"],
                "detailed_metrics": {"silhouette_fidelity": 0.52},
            },
        })
        assert geom_diag["primary_stage"] == "Geometry preservation"

        vision_diag = diagnosis.diagnose_failure(
            {
                "title": "Dress",
                "category": "dress",
                "trace": {"prompt_source": "deterministic_fallback"},
                "validation": {"detected_count": 1, "expected_count": 1},
            },
            error_text="OpenAI Vision API key missing",
        )
        assert vision_diag["primary_stage"] == "Vision analysis"


class TestTestLabManagerAndExports:
    def test_dataset_separation_checksums_cache_manual_review_and_snapshot_exports(self, tmp_path):
        tl_dir = tmp_path / "test_lab"
        inputs_dir = tl_dir / "inputs"
        runs_dir = tl_dir / "runs"
        exports_dir = tl_dir / "exports"
        snaps_dir = tl_dir / "snapshots"
        legacy_dir = tmp_path / "legacy_cases"
        legacy_dir.mkdir(parents=True, exist_ok=True)
        synth_img = Image.new("RGB", (64, 64), (180, 40, 60))
        synth_img.save(legacy_dir / "case_04_input.png", format="PNG")
        (legacy_dir / "verification_results.json").write_text(
            json.dumps([{"case_id": 4, "title": "Burgundy Gown Synth", "category": "dress", "input_image": "case_04_input.png"}]),
            encoding="utf-8",
        )

        with (
            patch.object(lab_manager, "TEST_LAB_DIR", tl_dir),
            patch.object(lab_manager, "INPUTS_DIR", inputs_dir),
            patch.object(lab_manager, "RUNS_DIR", runs_dir),
            patch.object(lab_manager, "EXPORTS_DIR", exports_dir),
            patch.object(lab_manager, "SNAPSHOTS_DIR", snaps_dir),
            patch.object(lab_manager, "DATASET_PATH", tl_dir / "dataset.json"),
            patch.object(lab_manager, "RESULTS_PATH", tl_dir / "results.json"),
            patch.object(lab_manager, "LEGACY_CASES_DIR", legacy_dir),
            patch.object(lab_manager, "LEGACY_RESULTS_PATH", legacy_dir / "verification_results.json"),
        ):
            mgr = lab_manager.TestLabManager()
            state = mgr.get_state()

            # Real photos only in summary['total']; missing & synthetic separated strictly!
            real_reg = [m["case"] for m in state["items"] if m["case"]["dataset_tier"] == "real_regression"]
            missing_real = [m["case"] for m in state["items"] if m["case"]["dataset_tier"] == "missing_real_input"]
            assert len(real_reg) >= 5
            assert len(missing_real) == 2
            assert any(c["case_id"] == "real_02_black_embroidered_suit" and c["source_path"] == "input/bvv.jfif" for c in real_reg)
            assert state["summary"]["missing_real_input"] == 2
            assert state["summary"]["synthetic_quarantined"] >= 1
            # Missing originals must return missing_real_input rather than synthetic pass
            sig = lab_manager.compute_pipeline_signature()
            miss_res = mgr._run_single_case(missing_real[0], sig, use_cache=True, run_id="r1")
            assert miss_res["automated_status"] == "missing_real_input"

            # Add an isolated white-bg real-tier test garment and verify SHA-256 checksums + caching
            garment_img = Image.new("RGB", (256, 256), (255, 255, 255))
            for y in range(40, 220):
                for x in range(85, 175):
                    garment_img.putpixel((x, y), (30, 50, 95))
            buf = io.BytesIO()
            garment_img.save(buf, format="PNG")

            uploaded = mgr.add_uploaded_case(
                filename="test_navy_trousers.png",
                raw_bytes=buf.getvalue(),
                title="Test Isolated Trousers",
                category="pants",
                target_garment="pants",
            )
            res1 = mgr._run_single_case(uploaded, sig, use_cache=True, run_id="r1")
            assert res1["is_cached"] is False
            assert res1["gpu_invoked"] is False
            assert res1["execution_origin"] == "direct_pixel_preservation"
            assert len(res1["source_image_sha256"]) == 64
            assert len(res1["output_image_sha256"]) == 64
            assert len(res1["reference_crop_sha256"]) == 64

            res2 = mgr._run_single_case(uploaded, sig, use_cache=True, run_id="r2")
            assert res2["is_cached"] is True
            assert res2["execution_origin"] == "cached_reuse"

            rev = mgr.set_manual_review(uploaded["case_id"], "rejected", "Dev spotted subtle hem crease")
            assert rev["manual_status"] == "rejected"

            # Immutable snapshot guarantees identical run_id & counts across JSON, HTML, and paginated PNGs
            snap = mgr.get_export_snapshot(refresh=True)
            json_path = mgr.export_results_json(snapshot=snap)
            html_path = mgr.generate_html_report(snapshot=snap)
            pages = mgr.generate_visual_summary_pages(page_size=6, snapshot=snap)

            exported_json = json.loads(json_path.read_text(encoding="utf-8"))
            assert exported_json["run_id"] == snap["run_id"]
            assert exported_json["summary"]["passed"] == snap["real_summary"]["passed"]
            assert snap["run_id"] in html_path.read_text(encoding="utf-8")
            assert len(pages) >= 2
            assert all(p.exists() for p in pages)
            assert (exports_dir / "visual_summary.png").exists()

    def test_app_routes_and_ui_links_exist(self):
        from app.main import STATIC_DIR, app

        paths = app.openapi()["paths"]
        for expected in (
            "/api/test-lab/state",
            "/api/test-lab/cases/upload",
            "/api/test-lab/run",
            "/api/test-lab/stop",
            "/api/test-lab/resume",
            "/api/test-lab/export/json",
            "/api/test-lab/export/html",
            "/api/test-lab/export/visual-summary",
        ):
            assert expected in paths

        idx_html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
        assert 'href="/test-lab"' in idx_html
        lab_html = (STATIC_DIR / "test_lab.html").read_text(encoding="utf-8")
        assert "Run Real Priority Gate" in lab_html
        assert "/api/test-lab/export/visual-summary" in lab_html
