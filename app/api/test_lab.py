"""Developer-only FastAPI endpoints for Automated Test Lab & Visual Debugging."""
from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any
import zipfile

from fastapi import APIRouter, Body, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

from app.core.test_lab.lab_manager import EXPORTS_DIR, get_test_lab_manager

test_lab_router = APIRouter(prefix="/test-lab", tags=["Developer Test Lab"])


class StartRunRequest(BaseModel):
    mode: str = Field(
        default="real_priority_gate",
        description="real_priority_gate | priority_gate_then_all | all | selected | failed_only | priority_only",
    )
    case_ids: list[str] = Field(default_factory=list)
    concurrency: int | str = Field(default="auto")
    use_cache: bool = Field(default=True)
    stop_on_gate_failure: bool = Field(default=True)


class ManualReviewRequest(BaseModel):
    manual_status: str = Field(..., description="approved | rejected | unreviewed")
    manual_notes: str | None = Field(default=None)


@test_lab_router.get("/state")
async def get_test_lab_state() -> dict[str, Any]:
    """Return full regression dataset, latest test results, live run progress, and cost metrics."""
    mgr = get_test_lab_manager()
    return mgr.get_state()


@test_lab_router.post("/cases/upload")
async def upload_test_lab_cases(
    files: list[UploadFile] = File(..., description="One or more garment test images"),
    category: str = Form("custom_upload"),
    target_garment: str = Form("all"),
    priority_gate: bool = Form(False),
    description: str = Form(""),
) -> dict[str, Any]:
    """Upload multiple test photos directly into the permanent Test Lab dataset."""
    mgr = get_test_lab_manager()
    added: list[dict[str, Any]] = []
    for f in files:
        try:
            raw = await f.read()
            if not raw:
                continue
            added.append(
                mgr.add_uploaded_case(
                    filename=f.filename or "upload.png",
                    raw_bytes=raw,
                    category=category,
                    target_garment=target_garment,
                    priority_gate=priority_gate,
                    description=description,
                )
            )
        finally:
            await f.close()
    if not added:
        raise HTTPException(status_code=400, detail="No valid non-empty image files uploaded.")
    return {"success": True, "added_count": len(added), "added": added, "state": mgr.get_state()}


@test_lab_router.post("/cases/seed-unseen")
async def seed_unseen_real_photos(limit: int = Query(12, ge=1, le=50)) -> dict[str, Any]:
    """Import unseen real photographs from local input/ & samples/ directories into permanent dataset."""
    mgr = get_test_lab_manager()
    added = mgr.seed_unseen_input_photos(limit=limit)
    return {"success": True, "added_count": len(added), "added": added, "state": mgr.get_state()}


@test_lab_router.delete("/cases/{case_id}")
async def delete_test_lab_case(case_id: str) -> dict[str, Any]:
    mgr = get_test_lab_manager()
    ok = mgr.delete_case(case_id)
    if not ok:
        raise HTTPException(status_code=404, detail=f"Case {case_id} not found.")
    return {"success": True, "state": mgr.get_state()}


@test_lab_router.post("/run")
async def start_test_lab_run(req: StartRunRequest = Body(default_factory=StartRunRequest)) -> dict[str, Any]:
    """Start executing Test Lab cases asynchronously against the real production pipeline."""
    mgr = get_test_lab_manager()
    try:
        state = mgr.start_run(
            mode=req.mode,
            case_ids=req.case_ids,
            concurrency=req.concurrency,
            use_cache=req.use_cache,
            stop_on_gate_failure=req.stop_on_gate_failure,
        )
        return {"success": True, "state": state}
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@test_lab_router.post("/stop")
async def stop_test_lab_run() -> dict[str, Any]:
    """Signal running Test Lab suite to pause gracefully after active in-flight tasks."""
    mgr = get_test_lab_manager()
    return {"success": True, "state": mgr.stop_run()}


@test_lab_router.post("/resume")
async def resume_test_lab_run(
    concurrency: int | str | None = Body(default=None, embed=True),
    use_cache: bool | None = Body(default=None, embed=True),
) -> dict[str, Any]:
    """Resume any interrupted or pending tests without re-running completed ones."""
    mgr = get_test_lab_manager()
    try:
        state = mgr.resume_run(concurrency=concurrency, use_cache=use_cache)
        return {"success": True, "state": state}
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@test_lab_router.post("/cases/{case_id}/manual-review")
async def submit_manual_review(case_id: str, req: ManualReviewRequest) -> dict[str, Any]:
    """Record independent human visual approval or rejection separate from automated score."""
    mgr = get_test_lab_manager()
    try:
        res = mgr.set_manual_review(case_id, req.manual_status, req.manual_notes)
        return {"success": True, "result": res, "state": mgr.get_state()}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@test_lab_router.get("/export/json")
async def export_verification_json(refresh_snapshot: bool = Query(True)) -> FileResponse:
    """Download structured technical verification_results.json from an immutable snapshot."""
    mgr = get_test_lab_manager()
    snap = mgr.get_export_snapshot(refresh=refresh_snapshot)
    path = mgr.export_results_json(snapshot=snap)
    return FileResponse(path=path, media_type="application/json", filename="verification_results.json")


@test_lab_router.get("/export/html")
async def export_verification_html(refresh_snapshot: bool = Query(True)) -> FileResponse:
    """Download complete self-contained verification_report.html from an immutable snapshot."""
    mgr = get_test_lab_manager()
    snap = mgr.get_export_snapshot(refresh=refresh_snapshot)
    path = mgr.generate_html_report(snapshot=snap)
    return FileResponse(path=path, media_type="text/html", filename="verification_report.html")


@test_lab_router.get("/export/visual-summary/pages")
async def list_visual_summary_pages(refresh_snapshot: bool = Query(True)) -> dict[str, Any]:
    """Generate and list paginated compact visual_summary.png URLs from one immutable snapshot."""
    mgr = get_test_lab_manager()
    snap = mgr.get_export_snapshot(refresh=refresh_snapshot)
    pages = mgr.generate_visual_summary_pages(snapshot=snap)
    return {
        "run_id": snap["run_id"],
        "snapshot_timestamp": snap["snapshot_timestamp"],
        "total_pages": len(pages),
        "pages": [
            {
                "page": i + 1,
                "filename": p.name,
                "url": f"/api/test-lab/export/visual-summary?page={i + 1}&refresh_snapshot=false",
            }
            for i, p in enumerate(pages)
        ],
    }


@test_lab_router.get("/export/visual-summary")
async def export_visual_summary(
    page: int = Query(1, ge=1),
    bundle_zip: bool = Query(False, description="If true and multiple pages exist, bundle all pages in a single ZIP"),
    refresh_snapshot: bool = Query(True),
) -> Response:
    """Download compact visual_summary.png (specific page) or ZIP archive of all summary pages."""
    mgr = get_test_lab_manager()
    snap = mgr.get_export_snapshot(refresh=refresh_snapshot)
    pages = mgr.generate_visual_summary_pages(snapshot=snap)
    if bundle_zip and len(pages) > 1:
        buf = BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            for p in pages:
                zf.write(p, arcname=p.name)
        return Response(
            content=buf.getvalue(),
            media_type="application/zip",
            headers={"Content-Disposition": 'attachment; filename="visual_summary_pages.zip"'},
        )
    idx = min(max(0, page - 1), len(pages) - 1)
    chosen = pages[idx]
    out_name = "visual_summary.png" if len(pages) == 1 or page == 1 else chosen.name
    return FileResponse(path=chosen, media_type="image/png", filename=out_name)
