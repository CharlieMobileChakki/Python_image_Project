"""Test Lab Backend Engine: Permanent Regression Dataset, Smart Cache,
Real Production Runner with Concurrency & Stop/Resume, Cost Tracking, and Report Exports.
"""
from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import html
import io
import json
import logging
import os
from pathlib import Path
import shutil
import threading
import time
from typing import Any
import uuid

import cv2
import numpy as np
from PIL import Image, ImageDraw

from app.core.flow_b import check_gpu_worker_health, get_worker_capacity
from app.core.pipeline.pipeline_config import OUTPUT_DIR
from app.core.pipeline.unified_pipeline import process_garment_pipeline
from app.core.test_lab.diagnosis import diagnose_failure

logger = logging.getLogger(__name__)

BACKEND_VERSION = "4.1.0"
DEFAULT_MODEL_CHECKPOINT = os.getenv("QWEN_MODEL_NAME", "Qwen/Qwen-Image-2.1-Turbo")
GPU_COST_PER_SECOND_USD = float(os.getenv("TEST_LAB_GPU_COST_PER_SEC", "0.00031"))  # ~$1.12/hr RTX A6000 / A40 estimate

TEST_LAB_DIR = OUTPUT_DIR / "test_lab"
INPUTS_DIR = TEST_LAB_DIR / "inputs"
RUNS_DIR = TEST_LAB_DIR / "runs"
EXPORTS_DIR = TEST_LAB_DIR / "exports"
DATASET_PATH = TEST_LAB_DIR / "dataset.json"
RESULTS_PATH = TEST_LAB_DIR / "results.json"

LEGACY_CASES_DIR = OUTPUT_DIR / "cases"
LEGACY_RESULTS_PATH = LEGACY_CASES_DIR / "verification_results.json"

_PIPELINE_HASH_FILES = (
    "app/core/flow_b/prompt_generator.py",
    "app/core/image_processing/smart_router.py",
    "app/core/image_processing/studio_composer.py",
    "app/core/image_processing/geometry_profiler.py",
    "app/core/pipeline/unified_pipeline.py",
    "app/schemas/outfit_grouping.py",
)

# 5 critical regression gates executed first under priority gating
_PRIORITY_GATE_CASE_NUMBERS = {1, 2, 13, 14, 15}


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def compute_pipeline_signature() -> dict[str, str]:
    """Compute a deterministic fingerprint of backend version, model checkpoint, and pipeline code."""
    h = hashlib.sha256()
    h.update(BACKEND_VERSION.encode("utf-8"))
    h.update(DEFAULT_MODEL_CHECKPOINT.encode("utf-8"))
    h.update(os.getenv("QWEN_APPAREL_SIZE", "1024").encode("utf-8"))
    for rel in _PIPELINE_HASH_FILES:
        p = Path(rel)
        if p.exists():
            h.update(rel.encode("utf-8"))
            h.update(p.read_bytes())
    return {
        "backend_version": BACKEND_VERSION,
        "model_checkpoint": DEFAULT_MODEL_CHECKPOINT,
        "config_hash": h.hexdigest()[:16],
    }


def _make_mask_image(image_rgb: Image.Image) -> Image.Image:
    """Extract clean high-contrast binary foreground mask from a studio PNG."""
    rgb = np.array(image_rgb.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    chroma = np.max(rgb, axis=2).astype(np.int16) - np.min(rgb, axis=2).astype(np.int16)
    is_bg = ((gray >= 246) & (chroma < 16)).astype(np.uint8)
    _, labels = cv2.connectedComponents(is_bg, connectivity=4)
    border = np.unique(np.concatenate([labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]]))
    border = border[border > 0]
    fg = (~np.isin(labels, border)).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel)
    return Image.fromarray(fg)


def _make_comparison_image(input_img: Image.Image, output_img: Image.Image, title: str, badge_txt: str, passed: bool) -> Image.Image:
    """Create a 1280x640 side-by-side Original vs Generated visual comparison image."""
    canvas = Image.new("RGB", (1280, 640), (248, 250, 252))
    in_thumb = input_img.convert("RGB")
    in_thumb.thumbnail((600, 560), Image.Resampling.LANCZOS)
    canvas.paste(in_thumb, ((640 - in_thumb.width) // 2, 48 + (592 - in_thumb.height) // 2))

    out_thumb = output_img.convert("RGB")
    out_thumb.thumbnail((600, 560), Image.Resampling.LANCZOS)
    canvas.paste(out_thumb, (640 + (640 - out_thumb.width) // 2, 48 + (592 - out_thumb.height) // 2))

    draw = ImageDraw.Draw(canvas)
    draw.rectangle([(0, 0), (640, 44)], fill=(15, 23, 42))
    draw.text((16, 14), f"ORIGINAL | {title[:48]}", fill=(241, 245, 249))
    header_color = (16, 185, 129) if passed else (239, 68, 68)
    draw.rectangle([(640, 0), (1280, 44)], fill=header_color)
    draw.text((656, 14), f"OUTPUT | {badge_txt[:48]}", fill=(255, 255, 255))
    draw.line([(640, 0), (640, 640)], fill=(203, 213, 225), width=2)
    return canvas


class _ThreadLogCaptureHandler(logging.Handler):
    """Thread-scoped logging handler to capture logs emitted during one test execution."""

    def __init__(self, thread_id: int) -> None:
        super().__init__(level=logging.INFO)
        self.thread_id = thread_id
        self.records: list[str] = []
        self.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))

    def emit(self, record: logging.LogRecord) -> None:
        if record.thread == self.thread_id:
            try:
                self.records.append(self.format(record))
            except Exception:
                pass


class TestLabManager:
    """Singleton state and execution coordinator for Arangtik Automated Test Lab."""

    def __init__(self) -> None:
        for d in (TEST_LAB_DIR, INPUTS_DIR, RUNS_DIR, EXPORTS_DIR):
            d.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._worker_thread: threading.Thread | None = None

        self._dataset: list[dict[str, Any]] = []
        self._results: dict[str, dict[str, Any]] = {}
        self._run_state: dict[str, Any] = {
            "active": False,
            "stopped": False,
            "gate_blocked": False,
            "mode": "idle",
            "total": 0,
            "completed": 0,
            "passed": 0,
            "failed": 0,
            "needs_review": 0,
            "cached_hits": 0,
            "running_ids": [],
            "queued_ids": [],
            "pending_resume_ids": [],
            "concurrency": 1,
            "started_at": None,
            "finished_at": None,
            "eta_seconds": None,
            "gpu_seconds_used": 0.0,
            "estimated_cost_usd": 0.0,
            "message": "Ready",
        }
        self._load_or_seed()

    def _load_or_seed(self) -> None:
        if DATASET_PATH.exists():
            try:
                self._dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
            except Exception:
                self._dataset = []

        if RESULTS_PATH.exists():
            try:
                self._results = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
            except Exception:
                self._results = {}

        if not self._dataset:
            self._seed_regression_dataset()

    def _save_dataset(self) -> None:
        DATASET_PATH.write_text(json.dumps(self._dataset, indent=2), encoding="utf-8")

    def _save_results(self) -> None:
        RESULTS_PATH.write_text(json.dumps(self._results, indent=2), encoding="utf-8")

    def _seed_regression_dataset(self) -> None:
        """Reuse the existing 14 regression cases + Black Formal Trousers (5th priority gate)."""
        seeded: list[dict[str, Any]] = []
        existing_legacy: list[dict[str, Any]] = []
        if LEGACY_RESULTS_PATH.exists():
            try:
                existing_legacy = json.loads(LEGACY_RESULTS_PATH.read_text(encoding="utf-8"))
            except Exception:
                existing_legacy = []

        for item in existing_legacy:
            num = int(item.get("case_id", 0))
            cid = f"case_{num:02d}"
            src_name = item.get("input_image") or f"case_{num:02d}_input.png"
            src_path = LEGACY_CASES_DIR / src_name
            if not src_path.exists():
                continue
            dst_name = f"{cid}_input{src_path.suffix or '.png'}"
            dst_path = INPUTS_DIR / dst_name
            shutil.copy2(src_path, dst_path)
            raw_bytes = dst_path.read_bytes()

            cat_str = str(item.get("category") or "all").lower()
            target_garment = "all"
            if "pants" in cat_str or "denim" in cat_str:
                target_garment = "pants"
            elif "dress" in cat_str or "gown" in cat_str:
                target_garment = "dress"

            seeded.append({
                "case_id": cid,
                "legacy_case_number": num,
                "title": item.get("title") or f"Regression Case {num}",
                "category": item.get("category") or "apparel",
                "description": item.get("description") or "",
                "target_garment": target_garment,
                "priority_gate": num in _PRIORITY_GATE_CASE_NUMBERS,
                "image_filename": dst_name,
                "image_sha256": _sha256_bytes(raw_bytes),
                "source": "regression_seed",
                "created_at": _utc_now(),
            })

        # Ensure 5th critical priority case (Black Formal Trousers) is available cleanly
        trouser_src = Path("input/ttttttt.jpg")
        if trouser_src.exists():
            dst_name = "case_15_input.jpg"
            dst_path = INPUTS_DIR / dst_name
            shutil.copy2(trouser_src, dst_path)
            raw_bytes = dst_path.read_bytes()
            seeded.append({
                "case_id": "case_15",
                "legacy_case_number": 15,
                "title": "Black Formal Trousers (Priority Gate #5)",
                "category": "pants / formal_trousers",
                "description": "Straight tailored black formal trousers used as Priority 5 trouser regression gate.",
                "target_garment": "pants",
                "priority_gate": True,
                "image_filename": dst_name,
                "image_sha256": _sha256_bytes(raw_bytes),
                "source": "regression_seed",
                "created_at": _utc_now(),
            })

        self._dataset = seeded
        self._save_dataset()

    def seed_unseen_input_photos(self, limit: int = 12) -> list[dict[str, Any]]:
        """Import real unseen photographs from workspace input/ and samples/ directories without duplicates."""
        with self._lock:
            existing_hashes = {c.get("image_sha256") for c in self._dataset}
            added: list[dict[str, Any]] = []
            candidates: list[Path] = []
            for folder in (Path("input"), Path("samples")):
                if folder.exists():
                    for p in sorted(folder.iterdir()):
                        if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".jfif", ".webp"):
                            candidates.append(p)

            next_num = len(self._dataset) + 1
            for p in candidates:
                if len(added) >= limit:
                    break
                raw = p.read_bytes()
                h = _sha256_bytes(raw)
                if h in existing_hashes:
                    continue
                existing_hashes.add(h)
                cid = f"case_{next_num:02d}_{uuid.uuid4().hex[:4]}"
                dst_name = f"{cid}_input{p.suffix.lower() if p.suffix else '.jpg'}"
                (INPUTS_DIR / dst_name).write_bytes(raw)
                entry = {
                    "case_id": cid,
                    "legacy_case_number": next_num,
                    "title": f"Real Photo: {p.stem[:36]}",
                    "category": "unseen_real_photo",
                    "description": f"Imported from {p.as_posix()}",
                    "target_garment": "all",
                    "priority_gate": False,
                    "image_filename": dst_name,
                    "image_sha256": h,
                    "source": "unseen_catalog",
                    "created_at": _utc_now(),
                }
                self._dataset.append(entry)
                added.append(entry)
                next_num += 1
            if added:
                self._save_dataset()
            return added

    def add_uploaded_case(
        self,
        filename: str,
        raw_bytes: bytes,
        title: str | None = None,
        category: str = "custom_upload",
        target_garment: str = "all",
        priority_gate: bool = False,
        description: str = "",
    ) -> dict[str, Any]:
        """Add an uploaded image to the permanent regression dataset."""
        # Normalize/verify image readability via PIL
        img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        norm_buf = io.BytesIO()
        img.save(norm_buf, format="PNG")
        png_bytes = norm_buf.getvalue()

        with self._lock:
            idx = len(self._dataset) + 1
            cid = f"custom_{idx:03d}_{uuid.uuid4().hex[:5]}"
            dst_name = f"{cid}_input.png"
            (INPUTS_DIR / dst_name).write_bytes(png_bytes)
            case_entry = {
                "case_id": cid,
                "legacy_case_number": idx,
                "title": (title or Path(filename).stem or cid).strip(),
                "category": category or "apparel",
                "description": description or f"Uploaded test photo ({filename})",
                "target_garment": target_garment or "all",
                "priority_gate": bool(priority_gate),
                "image_filename": dst_name,
                "image_sha256": _sha256_bytes(png_bytes),
                "source": "user_upload",
                "created_at": _utc_now(),
            }
            self._dataset.append(case_entry)
            self._save_dataset()
            return case_entry

    def delete_case(self, case_id: str) -> bool:
        with self._lock:
            before = len(self._dataset)
            self._dataset = [c for c in self._dataset if c["case_id"] != case_id]
            self._results.pop(case_id, None)
            if len(self._dataset) != before:
                self._save_dataset()
                self._save_results()
                return True
            return False

    def set_manual_review(self, case_id: str, manual_status: str, manual_notes: str | None = None) -> dict[str, Any]:
        if manual_status not in ("unreviewed", "approved", "rejected"):
            raise ValueError("manual_status must be 'unreviewed', 'approved', or 'rejected'")
        with self._lock:
            res = self._results.setdefault(case_id, {"case_id": case_id, "automated_status": "pending"})
            res["manual_status"] = manual_status
            if manual_notes is not None:
                res["manual_notes"] = manual_notes
            res["manual_updated_at"] = _utc_now()
            self._save_results()
            return res

    def _build_cache_key(self, case_entry: dict[str, Any], sig: dict[str, str]) -> str:
        raw = (
            f"{case_entry.get('image_sha256','')}|{case_entry.get('target_garment','all')}|"
            f"{sig['backend_version']}|{sig['model_checkpoint']}|{sig['config_hash']}"
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]

    def _run_single_case(self, case_entry: dict[str, Any], sig: dict[str, str], use_cache: bool = True) -> dict[str, Any]:
        cid = case_entry["case_id"]
        cache_key = self._build_cache_key(case_entry, sig)

        with self._lock:
            existing = self._results.get(cid)
            if (
                use_cache
                and existing
                and existing.get("cache_key") == cache_key
                and existing.get("automated_status") in ("passed", "failed", "needs_review")
                and existing.get("generated_image_url")
            ):
                reused = dict(existing)
                reused["is_cached"] = True
                reused["execution_origin"] = "cached_reuse"
                reused["cache_reason"] = "Source image, backend version, model checkpoint, and pipeline config unchanged."
                self._results[cid] = reused
                self._save_results()
                return reused

        src_path = INPUTS_DIR / case_entry["image_filename"]
        img_bytes = src_path.read_bytes()
        input_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        target_garment = case_entry.get("target_garment", "all")

        t0 = time.perf_counter()
        log_handler = _ThreadLogCaptureHandler(threading.get_ident())
        app_logger = logging.getLogger("app")
        app_logger.addHandler(log_handler)

        error_text: str | None = None
        pipeline_res: dict[str, Any] = {}
        try:
            pipeline_res = process_garment_pipeline(
                image_bytes=img_bytes,
                target_garment=target_garment,
                include_base64=False,
            )
        except Exception as exc:
            error_text = str(exc)
            logger.exception("Test Lab execution error on %s: %s", cid, exc)
        finally:
            app_logger.removeHandler(log_handler)

        duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        captured_logs = log_handler.records[-40:]

        run_uid = uuid.uuid4().hex[:8]
        input_url = f"/outputs/test_lab/inputs/{case_entry['image_filename']}"

        if error_text or not pipeline_res.get("garments"):
            err_msg = error_text or "No garments returned by pipeline."
            entry = {
                "case_id": cid,
                "title": case_entry["title"],
                "category": case_entry["category"],
                "expected_category_hint": case_entry["category"],
                "detected_category": None,
                "priority_gate": bool(case_entry.get("priority_gate")),
                "automated_status": "failed",
                "manual_status": (self._results.get(cid) or {}).get("manual_status", "unreviewed"),
                "manual_notes": (self._results.get(cid) or {}).get("manual_notes", ""),
                "is_cached": False,
                "execution_origin": "fresh_error",
                "cache_key": cache_key,
                "input_image_url": input_url,
                "generated_image_url": None,
                "complete_outfit_preview_url": None,
                "mask_image_url": None,
                "comparison_image_url": None,
                "processing_route": pipeline_res.get("processing_route") or "error",
                "gpu_invoked": False,
                "gpu_job_id": None,
                "runpod_job_id": None,
                "gpu_engine": None,
                "model_version": sig["model_checkpoint"],
                "backend_version": sig["backend_version"],
                "pipeline_config_hash": sig["config_hash"],
                "duration_ms": duration_ms,
                "gpu_time_ms": 0.0,
                "estimated_cost_usd": 0.0,
                "vision_json": None,
                "final_prompt": None,
                "negative_constraints": None,
                "reference_conditioning": None,
                "validation": {"verified": False, "quality_tier": "rejected", "errors": [err_msg]},
                "garments": [],
                "outfit_group": None,
                "updated_at": _utc_now(),
            }
            entry["diagnosis"] = diagnose_failure(entry, error_text=err_msg, captured_logs=captured_logs)
            with self._lock:
                self._results[cid] = entry
                self._save_results()
            return entry

        garments = pipeline_res.get("garments", [])
        primary = garments[0]
        outfit_group = pipeline_res.get("outfit_group")
        route = primary.get("processing_route") or pipeline_res.get("processing_route") or "unknown"
        gpu_invoked = not str(route).startswith("route_a")
        diag_block = pipeline_res.get("diagnostics") or {}
        gpu_ms = float(diag_block.get("gpu_generation_time_ms") or (duration_ms if gpu_invoked else 0.0))
        cost_usd = round((gpu_ms / 1000.0) * GPU_COST_PER_SECOND_USD, 5) if gpu_invoked else 0.0

        # Resolve generated image file (prefer complete outfit preview for side-by-side when multi-piece outfit exists)
        primary_img_name = primary.get("image") or Path(primary.get("output_png_url", "")).name
        primary_out_path = OUTPUT_DIR / primary_img_name
        preview_url = (outfit_group or {}).get("complete_outfit_preview")
        display_out_path = primary_out_path
        if preview_url:
            cand = OUTPUT_DIR / Path(preview_url).name
            if cand.exists():
                display_out_path = cand

        out_img = Image.open(display_out_path).convert("RGB") if display_out_path.exists() else Image.new("RGB", (1024, 1024), (255, 255, 255))

        # Copy output, generate mask & comparison assets cleanly inside test_lab/runs/
        gen_name = f"{cid}_{run_uid}_out.png"
        mask_name = f"{cid}_{run_uid}_mask.png"
        comp_name = f"{cid}_{run_uid}_compare.png"
        out_img.save(RUNS_DIR / gen_name, format="PNG")
        _make_mask_image(out_img).save(RUNS_DIR / mask_name, format="PNG")

        # Aggregate validation across all garments (multi-piece passes only if all items verified, else needs_review/failed)
        all_verified = all(bool((g.get("validation_metrics") or {}).get("verified")) for g in garments)
        any_rejected = any(
            str((g.get("validation_metrics") or {}).get("quality_tier", "")).lower() == "rejected"
            for g in garments
        )
        val = dict(primary.get("validation_metrics") or {})
        val_errors: list[str] = []
        for idx_g, g in enumerate(garments):
            for err in (g.get("validation_metrics") or {}).get("errors") or g.get("validation_errors") or []:
                prefix = f"[{g.get('recognized_label', f'Item {idx_g+1}')}] " if len(garments) > 1 else ""
                if f"{prefix}{err}" not in val_errors:
                    val_errors.append(f"{prefix}{err}")

        # Guard for unrelated multi-garment Case 12: ensure unrelated separates were NOT merged into outfit_group
        if "unrelated" in case_entry["title"].lower() and outfit_group is not None:
            any_rejected = True
            all_verified = False
            val_errors.append("Outfit grouping error: unrelated separates were merged into an outfit set.")

        if all_verified:
            auto_status = "passed"
        elif any_rejected:
            auto_status = "failed"
        else:
            auto_status = "needs_review"

        val["verified"] = all_verified
        val["errors"] = val_errors
        if auto_status == "failed" and val.get("quality_tier") not in ("rejected",):
            val["quality_tier"] = "rejected"
        elif auto_status == "needs_review":
            val["quality_tier"] = "needs_review"

        fid_pct = round(float(val.get("garment_fidelity_score") or 0.0) * 100.0, 1)
        de_val = val.get("delta_e")
        badge_txt = f"{auto_status.upper()} ({fid_pct}% fid, dE={de_val})"
        _make_comparison_image(input_img, out_img, case_entry["title"], badge_txt, all_verified).save(RUNS_DIR / comp_name, format="PNG")

        trace = primary.get("trace") or {}
        vision_payload = (
            [g.get("trace", {}).get("vision_plan") or g.get("trace") for g in garments]
            if len(garments) > 1
            else (trace.get("vision_plan") or trace)
        )
        ref_cond = {
            "box_2d": trace.get("box_2d"),
            "crop_dimensions": trace.get("crop_dimensions"),
            "crop_applied": trace.get("crop_applied"),
            "all_crops": [
                {"category": g.get("category"), "box_2d": (g.get("trace") or {}).get("box_2d"), "crop_dimensions": (g.get("trace") or {}).get("crop_dimensions")}
                for g in garments
            ] if len(garments) > 1 else None,
        }

        prev_manual = self._results.get(cid) or {}
        entry = {
            "case_id": cid,
            "title": case_entry["title"],
            "category": case_entry["category"],
            "expected_category_hint": case_entry["category"],
            "detected_category": primary.get("category"),
            "detected_label": primary.get("recognized_label"),
            "priority_gate": bool(case_entry.get("priority_gate")),
            "automated_status": auto_status,
            "manual_status": prev_manual.get("manual_status", "unreviewed"),
            "manual_notes": prev_manual.get("manual_notes", ""),
            "is_cached": False,
            "execution_origin": "fresh_gpu_inference" if gpu_invoked else "direct_pixel_preservation",
            "cache_key": cache_key,
            "input_image_url": input_url,
            "generated_image_url": f"/outputs/test_lab/runs/{gen_name}",
            "complete_outfit_preview_url": preview_url,
            "mask_image_url": f"/outputs/test_lab/runs/{mask_name}",
            "comparison_image_url": f"/outputs/test_lab/runs/{comp_name}",
            "processing_route": route,
            "gpu_invoked": gpu_invoked,
            "gpu_job_id": primary.get("gpu_job_id"),
            "runpod_job_id": primary.get("runpod_job_id"),
            "gpu_engine": primary.get("engine"),
            "model_version": trace.get("model_version") or sig["model_checkpoint"],
            "backend_version": sig["backend_version"],
            "pipeline_config_hash": sig["config_hash"],
            "duration_ms": duration_ms,
            "gpu_time_ms": round(gpu_ms, 2),
            "estimated_cost_usd": cost_usd,
            "vision_json": vision_payload,
            "final_prompt": trace.get("prompt"),
            "negative_constraints": trace.get("negative_constraints"),
            "reference_conditioning": ref_cond,
            "validation": val,
            "trace": trace,
            "garments": [
                {
                    "garment_id": g.get("garment_id"),
                    "category": g.get("category"),
                    "recognized_label": g.get("recognized_label"),
                    "output_png_url": g.get("output_png_url"),
                    "runpod_job_id": g.get("runpod_job_id"),
                    "validation_metrics": g.get("validation_metrics"),
                }
                for g in garments
            ],
            "outfit_group": outfit_group,
            "captured_logs": captured_logs[-20:],
            "updated_at": _utc_now(),
        }

        if auto_status != "passed":
            entry["diagnosis"] = diagnose_failure(entry, captured_logs=captured_logs)
        else:
            entry["diagnosis"] = None

        with self._lock:
            self._results[cid] = entry
            self._save_results()
        return entry

    def _resolve_concurrency(self, requested: int | str) -> int:
        if isinstance(requested, int) and requested >= 1:
            return min(4, requested)
        try:
            cap = int(get_worker_capacity())
        except Exception:
            cap = 1
        return max(1, min(4, cap))

    def start_run(
        self,
        mode: str = "priority_gate_then_all",
        case_ids: list[str] | None = None,
        concurrency: int | str = "auto",
        use_cache: bool = True,
        stop_on_gate_failure: bool = True,
    ) -> dict[str, Any]:
        """Start an asynchronous Test Lab run in a background worker thread."""
        with self._lock:
            if self._run_state["active"]:
                raise RuntimeError("A Test Lab run is already active. Stop it before starting a new run.")

            all_cases = list(self._dataset)
            if not all_cases:
                raise ValueError("Regression dataset is empty. Add or seed test images first.")

            if mode == "selected":
                id_set = set(case_ids or [])
                target_cases = [c for c in all_cases if c["case_id"] in id_set]
            elif mode == "failed_only":
                target_cases = [
                    c for c in all_cases
                    if (self._results.get(c["case_id"]) or {}).get("automated_status") in ("failed", "needs_review", None, "pending")
                ]
            elif mode == "priority_only":
                target_cases = [c for c in all_cases if c.get("priority_gate")]
            elif mode == "priority_gate_then_all":
                pri = [c for c in all_cases if c.get("priority_gate")]
                rest = [c for c in all_cases if not c.get("priority_gate")]
                target_cases = pri + rest
            else:  # "all"
                target_cases = all_cases

            if not target_cases:
                raise ValueError("No matching test cases found for the requested run mode.")

            self._stop_event.clear()
            workers = self._resolve_concurrency(concurrency)
            ordered_ids = [c["case_id"] for c in target_cases]
            self._run_state.update({
                "active": True,
                "stopped": False,
                "gate_blocked": False,
                "mode": mode,
                "total": len(target_cases),
                "completed": 0,
                "passed": 0,
                "failed": 0,
                "needs_review": 0,
                "cached_hits": 0,
                "running_ids": [],
                "queued_ids": list(ordered_ids),
                "pending_resume_ids": list(ordered_ids),
                "concurrency": workers,
                "use_cache": bool(use_cache),
                "stop_on_gate_failure": bool(stop_on_gate_failure),
                "started_at": _utc_now(),
                "finished_at": None,
                "eta_seconds": None,
                "gpu_seconds_used": 0.0,
                "estimated_cost_usd": 0.0,
                "message": f"Starting {len(target_cases)} test case(s) with {workers}x worker concurrency...",
            })

        self._worker_thread = threading.Thread(
            target=self._run_loop,
            args=(target_cases, mode, workers, use_cache, stop_on_gate_failure),
            daemon=True,
        )
        self._worker_thread.start()
        return self.get_state()

    def _run_loop(
        self,
        target_cases: list[dict[str, Any]],
        mode: str,
        workers: int,
        use_cache: bool,
        stop_on_gate_failure: bool,
    ) -> None:
        sig = compute_pipeline_signature()
        fresh_durations: list[float] = []

        def _execute_batch(batch: list[dict[str, Any]], label: str) -> bool:
            """Execute a batch of cases with concurrency; returns False if interrupted/failed gate."""
            with ThreadPoolExecutor(max_workers=workers) as pool:
                future_map = {}
                for c in batch:
                    if self._stop_event.is_set():
                        break
                    cid = c["case_id"]
                    with self._lock:
                        if cid in self._run_state["queued_ids"]:
                            self._run_state["queued_ids"].remove(cid)
                        self._run_state["running_ids"].append(cid)
                        self._run_state["message"] = f"{label}: executing {c['title']}..."
                    fut = pool.submit(self._run_single_case, c, sig, use_cache)
                    future_map[fut] = c

                for fut in as_completed(future_map):
                    c = future_map[fut]
                    cid = c["case_id"]
                    res = fut.result()
                    st = res.get("automated_status", "failed")
                    if not res.get("is_cached") and res.get("duration_ms"):
                        fresh_durations.append(float(res["duration_ms"]) / 1000.0)

                    with self._lock:
                        if cid in self._run_state["running_ids"]:
                            self._run_state["running_ids"].remove(cid)
                        if cid in self._run_state["pending_resume_ids"]:
                            self._run_state["pending_resume_ids"].remove(cid)
                        self._run_state["completed"] += 1
                        if st == "passed":
                            self._run_state["passed"] += 1
                        elif st == "needs_review":
                            self._run_state["needs_review"] += 1
                        else:
                            self._run_state["failed"] += 1
                        if res.get("is_cached"):
                            self._run_state["cached_hits"] += 1
                        else:
                            self._run_state["gpu_seconds_used"] = round(
                                self._run_state["gpu_seconds_used"] + float(res.get("gpu_time_ms") or 0.0) / 1000.0, 2
                            )
                            self._run_state["estimated_cost_usd"] = round(
                                self._run_state["estimated_cost_usd"] + float(res.get("estimated_cost_usd") or 0.0), 5
                            )
                        rem = len(self._run_state["queued_ids"]) + len(self._run_state["running_ids"])
                        avg_sec = (sum(fresh_durations) / len(fresh_durations)) if fresh_durations else 12.0
                        self._run_state["eta_seconds"] = round((rem * avg_sec) / max(1, workers), 1)
            return not self._stop_event.is_set()

        try:
            if mode == "priority_gate_then_all":
                pri_batch = [c for c in target_cases if c.get("priority_gate")]
                rest_batch = [c for c in target_cases if not c.get("priority_gate")]
                if pri_batch:
                    ok = _execute_batch(pri_batch, "Priority 5 Gate")
                    if not ok:
                        with self._lock:
                            self._run_state["stopped"] = True
                            self._run_state["message"] = "Stopped during Priority 5 Gate."
                        return
                    gate_failures = [
                        c["case_id"]
                        for c in pri_batch
                        if (self._results.get(c["case_id"]) or {}).get("automated_status") == "failed"
                    ]
                    if gate_failures and stop_on_gate_failure:
                        with self._lock:
                            self._run_state["gate_blocked"] = True
                            self._run_state["message"] = (
                                f"Priority Gate Halted: {len(gate_failures)} critical regression case(s) failed "
                                f"({', '.join(gate_failures)}). Remaining {len(rest_batch)} cases paused."
                            )
                        return
                if rest_batch and not self._stop_event.is_set():
                    _execute_batch(rest_batch, "Full Suite")
            else:
                _execute_batch(target_cases, "Test Suite")

            with self._lock:
                if self._stop_event.is_set():
                    self._run_state["stopped"] = True
                    self._run_state["message"] = (
                        f"Testing stopped cleanly. {len(self._run_state['pending_resume_ids'])} case(s) ready to resume."
                    )
                else:
                    self._run_state["pending_resume_ids"] = []
                    self._run_state["eta_seconds"] = 0.0
                    self._run_state["message"] = (
                        f"Run finished: {self._run_state['passed']} passed, "
                        f"{self._run_state['needs_review']} needs review, {self._run_state['failed']} failed."
                    )
        finally:
            with self._lock:
                self._run_state["active"] = False
                self._run_state["running_ids"] = []
                self._run_state["finished_at"] = _utc_now()

    def stop_run(self) -> dict[str, Any]:
        self._stop_event.set()
        with self._lock:
            self._run_state["stopped"] = True
            self._run_state["message"] = "Stopping after currently executing job(s)..."
        return self.get_state()

    def resume_run(self, concurrency: int | str | None = None, use_cache: bool | None = None) -> dict[str, Any]:
        with self._lock:
            pending = list(self._run_state.get("pending_resume_ids") or [])
            if not pending:
                # Fallback to any still-pending / stopped cases
                pending = [
                    c["case_id"] for c in self._dataset
                    if c["case_id"] not in self._results
                ]
            if not pending:
                raise ValueError("No pending or interrupted cases remain to resume.")
            workers = concurrency if concurrency is not None else self._run_state.get("concurrency", "auto")
            cache_flag = self._run_state.get("use_cache", True) if use_cache is None else use_cache
        return self.start_run(
            mode="selected",
            case_ids=pending,
            concurrency=workers,
            use_cache=cache_flag,
            stop_on_gate_failure=False,
        )

    def get_state(self) -> dict[str, Any]:
        sig = compute_pipeline_signature()
        with self._lock:
            merged_cases = []
            for c in self._dataset:
                cid = c["case_id"]
                res = self._results.get(cid)
                cache_key = self._build_cache_key(c, sig)
                cache_valid = bool(
                    res
                    and res.get("cache_key") == cache_key
                    and res.get("automated_status") in ("passed", "failed", "needs_review")
                )
                merged_cases.append({
                    "case": {
                        **c,
                        "input_image_url": f"/outputs/test_lab/inputs/{c['image_filename']}",
                    },
                    "result": res,
                    "cache_valid": cache_valid,
                    "is_running": cid in self._run_state.get("running_ids", []),
                    "is_queued": cid in self._run_state.get("queued_ids", []),
                })

            summary = {
                "total": len(merged_cases),
                "passed": sum(1 for m in merged_cases if (m["result"] or {}).get("automated_status") == "passed"),
                "failed": sum(1 for m in merged_cases if (m["result"] or {}).get("automated_status") == "failed"),
                "needs_review": sum(1 for m in merged_cases if (m["result"] or {}).get("automated_status") == "needs_review"),
                "pending": sum(1 for m in merged_cases if m["result"] is None),
                "manual_approved": sum(1 for m in merged_cases if (m["result"] or {}).get("manual_status") == "approved"),
                "manual_rejected": sum(1 for m in merged_cases if (m["result"] or {}).get("manual_status") == "rejected"),
            }
            return {
                "pipeline_signature": sig,
                "run_state": dict(self._run_state),
                "summary": summary,
                "items": merged_cases,
            }

    # ---- One-Click Export Artifacts ----

    def export_results_json(self) -> Path:
        state = self.get_state()
        out_path = EXPORTS_DIR / "verification_results.json"
        payload = {
            "generated_at": _utc_now(),
            "pipeline_signature": state["pipeline_signature"],
            "summary": state["summary"],
            "run_state": state["run_state"],
            "cases": [item["result"] or item["case"] for item in state["items"]],
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out_path

    def generate_visual_summary_pages(self, page_size: int = 6) -> list[Path]:
        """Generate compact paginated visual_summary PNGs with Original | Output | Metrics | Failure Stage."""
        state = self.get_state()
        items = state["items"]
        if not items:
            blank = Image.new("RGB", (1400, 320), (15, 23, 42))
            p = EXPORTS_DIR / "visual_summary.png"
            blank.save(p)
            return [p]

        pages: list[Path] = []
        total_pages = max(1, (len(items) + page_size - 1) // page_size)
        for p_idx in range(total_pages):
            chunk = items[p_idx * page_size : (p_idx + 1) * page_size]
            row_h = 220
            hdr_h = 84
            width = 1480
            height = hdr_h + len(chunk) * row_h + 20
            sheet = Image.new("RGB", (width, height), (11, 16, 32))
            draw = ImageDraw.Draw(sheet)

            # Header bar
            s = state["summary"]
            draw.rectangle([(0, 0), (width, hdr_h)], fill=(15, 23, 42))
            draw.text(
                (24, 16),
                f"ARANGTIK TEST LAB VISUAL SUMMARY -- PAGE {p_idx + 1}/{total_pages} | v{BACKEND_VERSION} | {DEFAULT_MODEL_CHECKPOINT}",
                fill=(241, 245, 249),
            )
            draw.text(
                (24, 46),
                f"Cases: {s['total']} | Automated Pass: {s['passed']} | Needs Review: {s['needs_review']} | Failed: {s['failed']} | Manual Approved: {s['manual_approved']}",
                fill=(22, 214, 160),
            )

            for r_idx, entry in enumerate(chunk):
                y0 = hdr_h + r_idx * row_h
                draw.rectangle([(16, y0 + 8), (width - 16, y0 + row_h - 8)], fill=(21, 29, 46), outline=(41, 54, 74), width=1)
                c = entry["case"]
                r = entry["result"] or {}

                # Left thumbnail: Input
                in_path = INPUTS_DIR / c["image_filename"]
                if in_path.exists():
                    im_in = Image.open(in_path).convert("RGB")
                    im_in.thumbnail((176, 176), Image.Resampling.LANCZOS)
                    sheet.paste(im_in, (32 + (176 - im_in.width) // 2, y0 + 20 + (176 - im_in.height) // 2))

                # Middle thumbnail: Output
                gen_url = r.get("generated_image_url")
                if gen_url:
                    out_p = OUTPUT_DIR / gen_url.replace("/outputs/", "", 1)
                    if out_p.exists():
                        im_out = Image.open(out_p).convert("RGB")
                        im_out.thumbnail((176, 176), Image.Resampling.LANCZOS)
                        sheet.paste(im_out, (232 + (176 - im_out.width) // 2, y0 + 20 + (176 - im_out.height) // 2))

                # Text telemetry block
                tx = 436
                auto_st = str(r.get("automated_status") or "pending").upper()
                man_st = str(r.get("manual_status") or "unreviewed").upper()
                st_color = (22, 214, 160) if auto_st == "PASSED" else ((245, 158, 11) if auto_st in ("NEEDS_REVIEW", "PENDING") else (239, 68, 68))

                draw.text((tx, y0 + 20), f"{c['case_id']} | {c['title'][:64]}", fill=(241, 245, 249))
                draw.text((tx, y0 + 46), f"AUTO: {auto_st}   |   MANUAL REVIEW: {man_st}   |   Origin: {r.get('execution_origin', 'pending')}", fill=st_color)

                val = r.get("validation") or {}
                fid = val.get("garment_fidelity_score")
                de = val.get("delta_e")
                fid_txt = f"{fid * 100:.0f}%" if isinstance(fid, (int, float)) else "N/A"
                de_txt = f"{de:.2f}" if isinstance(de, (int, float)) else "N/A"
                draw.text(
                    (tx, y0 + 74),
                    f"Category: {c['category']} | Route: {r.get('processing_route', 'N/A')} | Fidelity: {fid_txt} | dE00: {de_txt} | Count: {val.get('count_status', 'N/A')}",
                    fill=(148, 163, 184),
                )
                draw.text(
                    (tx, y0 + 102),
                    f"GPU Job: {r.get('runpod_job_id') or r.get('gpu_job_id') or 'Route A / Cached'} | Duration: {r.get('duration_ms', 0)}ms",
                    fill=(148, 163, 184),
                )
                diag = r.get("diagnosis") or {}
                if diag:
                    draw.text((tx, y0 + 132), f"Failure Stage: {diag.get('primary_stage', 'Unknown')}", fill=(252, 165, 165))
                    draw.text((tx, y0 + 156), str(diag.get("root_cause_summary", "")).replace("ΔE₀₀", "dE00").replace("ΔE", "dE")[:108], fill=(203, 213, 225))
                elif auto_st == "PASSED":
                    draw.text((tx, y0 + 136), "All automated structural, count, geometry & CIEDE2000 colour checks passed.", fill=(134, 239, 172))

            page_path = EXPORTS_DIR / f"visual_summary_p{p_idx + 1}.png"
            sheet.save(page_path, format="PNG")
            pages.append(page_path)
            if p_idx == 0:
                sheet.save(EXPORTS_DIR / "visual_summary.png", format="PNG")
        return pages

    def generate_html_report(self) -> Path:
        """Build a standalone self-contained HTML Test Lab verification report."""
        state = self.get_state()
        s = state["summary"]
        sig = state["pipeline_signature"]
        rs = state["run_state"]

        def _b64_output_url(url: str | None) -> str:
            if not url:
                return ""
            rel = url.replace("/outputs/", "", 1).replace("/api/outputs/", "", 1)
            p = OUTPUT_DIR / rel
            if not p.exists():
                return ""
            ext = p.suffix.lower().lstrip(".") or "png"
            return f"data:image/{'jpeg' if ext in ('jpg', 'jpeg', 'jfif') else ext};base64,{base64.b64encode(p.read_bytes()).decode('ascii')}"

        cards_html: list[str] = []
        for entry in state["items"]:
            c = entry["case"]
            r = entry["result"] or {}
            auto_st = str(r.get("automated_status") or "pending").upper()
            man_st = str(r.get("manual_status") or "unreviewed").upper()
            val = r.get("validation") or {}
            det = val.get("detailed_metrics") or {}
            diag = r.get("diagnosis") or {}

            in_b64 = _b64_output_url(c["input_image_url"])
            out_b64 = _b64_output_url(r.get("generated_image_url"))
            mask_b64 = _b64_output_url(r.get("mask_image_url"))

            badge_cls = "pass" if auto_st == "PASSED" else ("warn" if auto_st in ("NEEDS_REVIEW", "PENDING") else "fail")
            fid = val.get("garment_fidelity_score")
            fid_str = f"{fid * 100:.1f}%" if isinstance(fid, (int, float)) else "N/A"
            de = val.get("delta_e")
            de_str = f"{de:.2f}" if isinstance(de, (int, float)) else "N/A"

            diag_html = ""
            if diag:
                refs = "<br/>".join(html.escape(x) for x in (diag.get("code_references") or []))
                logs = "<br/>".join(html.escape(x) for x in (diag.get("captured_logs") or []))
                diag_html = (
                    f"<div class='diag-box'><strong>Diagnosed Stage:</strong> {html.escape(str(diag.get('primary_stage')))}<br/>"
                    f"<strong>Root Cause:</strong> {html.escape(str(diag.get('root_cause_summary')))}<br/>"
                    f"<strong>Code Refs:</strong><br/><code>{refs}</code>"
                    + (f"<details><summary>Captured Logs</summary><pre>{logs}</pre></details>" if logs else "")
                    + "</div>"
                )

            vision_pretty = html.escape(json.dumps(r.get("vision_json"), indent=2)) if r.get("vision_json") else "N/A"
            prompt_pretty = html.escape(str(r.get("final_prompt") or "N/A"))
            ref_pretty = html.escape(json.dumps(r.get("reference_conditioning"), indent=2)) if r.get("reference_conditioning") else "N/A"

            cards_html.append(f"""
            <div class="card {badge_cls}">
              <div class="card-head">
                <div>
                  <h3>{html.escape(c['case_id'])} — {html.escape(c['title'])}</h3>
                  <small>Category: {html.escape(c['category'])} | Route: {html.escape(str(r.get('processing_route') or 'pending'))} | Origin: {html.escape(str(r.get('execution_origin') or 'pending'))}</small>
                </div>
                <div class="badges">
                  <span class="pill {badge_cls}">AUTO: {auto_st}</span>
                  <span class="pill man">MANUAL: {man_st}</span>
                </div>
              </div>
              <div class="img-grid">
                <div><label>Original Input</label>{f'<img src="{in_b64}"/>' if in_b64 else '<p>Missing</p>'}</div>
                <div><label>Generated Output</label>{f'<img src="{out_b64}"/>' if out_b64 else '<p>Not run yet</p>'}</div>
                <div><label>Mask</label>{f'<img src="{mask_b64}"/>' if mask_b64 else '<p>N/A</p>'}</div>
              </div>
              <div class="metrics">
                <span>Fidelity: <b>{fid_str}</b></span>
                <span>ΔE₀₀: <b>{de_str}</b></span>
                <span>Silhouette: <b>{det.get('silhouette_fidelity', 'N/A')}</b></span>
                <span>Pattern: <b>{det.get('pattern_fidelity', 'N/A')}</b></span>
                <span>Components: <b>{html.escape(str(val.get('count_status') or 'N/A'))}</b></span>
                <span>Duration: <b>{r.get('duration_ms', 0)}ms</b></span>
                <span>GPU Job: <b>{html.escape(str(r.get('runpod_job_id') or r.get('gpu_job_id') or 'N/A'))}</b></span>
              </div>
              {diag_html}
              <details>
                <summary>Technical Debugging Details (Vision JSON, Prompt & Reference Conditioning)</summary>
                <h4>ChatGPT Vision JSON</h4><pre>{vision_pretty}</pre>
                <h4>Final Prompt</h4><pre>{prompt_pretty}</pre>
                <h4>Reference Conditioning</h4><pre>{ref_pretty}</pre>
              </details>
            </div>
            """)

        html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<title>Arangtik Test Lab Verification Report</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background: #0B1020; color: #F1F5F9; margin: 0; padding: 24px; }}
  h1, h3, h4 {{ margin: 0 0 8px 0; }}
  .summary {{ display: flex; flex-wrap: wrap; gap: 12px; margin: 16px 0 24px 0; }}
  .stat {{ background: #151D2E; border: 1px solid #29364A; border-radius: 10px; padding: 12px 18px; min-width: 140px; }}
  .card {{ background: #151D2E; border: 1px solid #29364A; border-radius: 12px; padding: 16px; margin-bottom: 18px; }}
  .card.fail {{ border-color: rgba(239,68,68,0.6); }}
  .card.pass {{ border-color: rgba(22,214,160,0.45); }}
  .card.warn {{ border-color: rgba(245,158,11,0.55); }}
  .card-head {{ display: flex; justify-content: space-between; align-items: flex-start; gap: 12px; margin-bottom: 12px; }}
  .badges {{ display: flex; gap: 8px; flex-wrap: wrap; }}
  .pill {{ padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 700; }}
  .pill.pass {{ background: rgba(22,214,160,0.15); color: #16D6A0; }}
  .pill.fail {{ background: rgba(239,68,68,0.18); color: #F87171; }}
  .pill.warn {{ background: rgba(245,158,11,0.18); color: #FBBF24; }}
  .pill.man {{ background: rgba(53,200,232,0.14); color: #38BDF8; }}
  .img-grid {{ display: grid; grid-template-columns: repeat(3, minmax(160px, 1fr)); gap: 12px; margin-bottom: 12px; }}
  .img-grid div {{ background: #0F172A; border-radius: 8px; padding: 8px; text-align: center; }}
  .img-grid label {{ display: block; font-size: 11px; color: #94A3B8; margin-bottom: 6px; }}
  .img-grid img {{ max-width: 100%; max-height: 280px; border-radius: 6px; background: #fff; }}
  .metrics {{ display: flex; flex-wrap: wrap; gap: 14px; font-size: 13px; color: #CBD5E1; margin-bottom: 10px; }}
  .diag-box {{ background: rgba(239,68,68,0.1); border: 1px solid rgba(239,68,68,0.4); border-radius: 8px; padding: 10px 12px; font-size: 13px; margin: 10px 0; }}
  pre {{ background: #090E1A; padding: 10px; border-radius: 6px; overflow-x: auto; font-size: 11px; white-space: pre-wrap; color: #CBD5E1; }}
</style>
</head>
<body>
  <h1>Arangtik Garment AI — Test Lab Verification Report</h1>
  <p>Generated: {_utc_now()} | Backend v{sig['backend_version']} | Model: {sig['model_checkpoint']} | Config Hash: <code>{sig['config_hash']}</code></p>
  <div class="summary">
    <div class="stat">Total Cases<br/><b>{s['total']}</b></div>
    <div class="stat">Automated Pass<br/><b style="color:#16D6A0">{s['passed']}</b></div>
    <div class="stat">Needs Review<br/><b style="color:#FBBF24">{s['needs_review']}</b></div>
    <div class="stat">Automated Fail<br/><b style="color:#F87171">{s['failed']}</b></div>
    <div class="stat">Manual Approved<br/><b style="color:#38BDF8">{s['manual_approved']}</b></div>
    <div class="stat">GPU Seconds / Est. Cost<br/><b>{rs.get('gpu_seconds_used', 0)}s / ${rs.get('estimated_cost_usd', 0):.4f}</b></div>
  </div>
  {''.join(cards_html)}
</body>
</html>
"""
        out_path = EXPORTS_DIR / "verification_report.html"
        out_path.write_text(html_doc, encoding="utf-8")
        return out_path


_MANAGER: TestLabManager | None = None
_MANAGER_LOCK = threading.Lock()


def get_test_lab_manager() -> TestLabManager:
    global _MANAGER
    if _MANAGER is None:
        with _MANAGER_LOCK:
            if _MANAGER is None:
                _MANAGER = TestLabManager()
    return _MANAGER
