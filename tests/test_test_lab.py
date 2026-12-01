"""Unit & Integration Tests for Arangtik Test Lab Dashboard, Diagnosis Engine, Cache, and Exports."""
from __future__ import annotations

import io
import json
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from app.core.test_lab import diagnosis, lab_manager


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
    def test_dataset_seeding_smart_cache_manual_review_and_exports(self, tmp_path):
        # Isolate TestLab paths inside tmp_path so real workspace outputs/test_lab stays untouched
        tl_dir = tmp_path / "test_lab"
        inputs_dir = tl_dir / "inputs"
        runs_dir = tl_dir / "runs"
        exports_dir = tl_dir / "exports"

        with (
            patch.object(lab_manager, "TEST_LAB_DIR", tl_dir),
            patch.object(lab_manager, "INPUTS_DIR", inputs_dir),
            patch.object(lab_manager, "RUNS_DIR", runs_dir),
            patch.object(lab_manager, "EXPORTS_DIR", exports_dir),
            patch.object(lab_manager, "DATASET_PATH", tl_dir / "dataset.json"),
            patch.object(lab_manager, "RESULTS_PATH", tl_dir / "results.json"),
        ):
            mgr = lab_manager.TestLabManager()
            state = mgr.get_state()
            # Existing 14 regression cases (+ Black Formal Trousers if present) should auto-seed cleanly
            assert state["summary"]["total"] >= 14
            pri_cases = [m["case"] for m in state["items"] if m["case"].get("priority_gate")]
            assert len(pri_cases) >= 4

            # Add an isolated white-bg garment and verify Route A executes once then caches on 2nd run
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
            sig = lab_manager.compute_pipeline_signature()
            res1 = mgr._run_single_case(uploaded, sig, use_cache=True)
            assert res1["is_cached"] is False
            assert res1["gpu_invoked"] is False  # Route A bypassed GPU cleanly
            assert res1["execution_origin"] == "direct_pixel_preservation"

            # Second run with identical signature must return Cached Reuse
            res2 = mgr._run_single_case(uploaded, sig, use_cache=True)
            assert res2["is_cached"] is True
            assert res2["execution_origin"] == "cached_reuse"

            # Manual review remains strictly independent from automated score
            rev = mgr.set_manual_review(uploaded["case_id"], "rejected", "Dev spotted subtle hem crease")
            assert rev["manual_status"] == "rejected"
            assert rev["automated_status"] in ("passed", "failed", "needs_review")

            # Verify all 3 1-click export artifacts build cleanly
            json_path = mgr.export_results_json()
            assert json_path.exists()
            exported_json = json.loads(json_path.read_text(encoding="utf-8"))
            assert exported_json["summary"]["total"] == len(mgr.get_state()["items"])

            html_path = mgr.generate_html_report()
            assert html_path.exists()
            html_txt = html_path.read_text(encoding="utf-8")
            assert "Arangtik Garment AI" in html_txt
            assert "MANUAL:" in html_txt

            pages = mgr.generate_visual_summary_pages(page_size=6)
            assert len(pages) >= 3  # 15-16 cases paginated at 6 per page -> 3 pages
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
        assert "Run Priority 5 Gate" in lab_html
        assert "/api/test-lab/export/visual-summary" in lab_html
