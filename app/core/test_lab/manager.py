"""Test Lab Backend Engine: Real-Photo Regression Dataset, Synthetic Quarantine,
Cryptographic Checksums, Component-Level Validation, Immutable Snapshots & Exports.
"""
from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextvars import copy_context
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

from app.integrations.prompt_store import bind_prompt
from app.integrations.flux1.client import FLUX1_MODEL_LABEL, FLUX1_PARALLEL_JOBS
from app.config import CLOTH_RESOLUTION, OUTPUT_DIR
from app.core.studio.pipeline import process_garment_pipeline
from app.core.test_lab.diagnosis import diagnose_failure

logger = logging.getLogger(__name__)

BACKEND_VERSION = "4.1.0"
WORKER_VERSION = "flux1"
DEFAULT_MODEL_CHECKPOINT = FLUX1_MODEL_LABEL
DATASET_VERSION = "2.2-p0-clean"
GPU_COST_PER_SECOND_USD = float(os.getenv("TEST_LAB_GPU_COST_PER_SEC", "0.00031"))

TEST_LAB_DIR = OUTPUT_DIR / "test_lab"
INPUTS_DIR = TEST_LAB_DIR / "inputs"
RUNS_DIR = TEST_LAB_DIR / "runs"
EXPORTS_DIR = TEST_LAB_DIR / "exports"
SNAPSHOTS_DIR = TEST_LAB_DIR / "snapshots"
DATASET_PATH = TEST_LAB_DIR / "dataset.json"
RESULTS_PATH = TEST_LAB_DIR / "results.json"

LEGACY_CASES_DIR = OUTPUT_DIR / "cases"
LEGACY_RESULTS_PATH = LEGACY_CASES_DIR / "verification_results.json"

_PIPELINE_HASH_FILES = (
    "app/core/studio/prompts/common.py",
    "app/core/studio/prompts/clothing.py",
    "app/core/studio/prompts/jewelry.py",
    "app/core/studio/prompts/__init__.py",
    "app/core/studio/prompts/cloth_generation.py",
    "app/core/studio/prompts/jewelry_generation.py",
    "app/integrations/flux1/client.py",
    "app/core/image_processing/smart_router.py",
    "app/core/image_processing/studio_composer.py",
    "app/core/image_processing/geometry_profiler.py",
    "app/core/studio/pipeline.py",
    "app/schemas/outfit_grouping.py",
    "gpu_worker/engine.py",
    "gpu_worker/rp_handler.py",
)

# Ground-truth real regression & missing-original registry (NO synthetic replacements!)
_REAL_PRIORITY_SPECS: list[dict[str, Any]] = [
    {
        "case_id": "real_01_bell_bottom_jeans",
        "title": "High-Waisted Bell-Bottom Denim Jeans",
        "expected_category": "pants / denim",
        "path": "input/rrrrr.jfif",
        "description": "Original real photograph of isolated high-waisted bell-bottom denim jeans.",
    },
    {
        "case_id": "real_02_black_embroidered_suit",
        "title": "Black Embroidered Female Suit & Palazzo",
        "expected_category": "ethnic_wear / salwar_suit",
        "path": "input/bvv.jfif",
        "description": "Original real photograph of female model wearing black embroidered kurta and wide trousers.",
    },
    {
        "case_id": "real_03_white_sports_jersey",
        "title": "Folded White Sports Jersey",
        "expected_category": "upper_clothes / sportswear",
        "path": None,
        "description": "Original folded white sports jersey photograph missing from repository (synthetic fixture quarantined).",
    },
    {
        "case_id": "real_04_burgundy_ball_gown",
        "title": "Burgundy Evening Ball Gown",
        "expected_category": "dresses / evening_gown",
        "path": None,
        "description": "Original burgundy evening ball gown photograph missing from repository (synthetic fixture quarantined).",
    },
    {
        "case_id": "real_05_black_formal_trousers",
        "title": "Black Formal Trousers",
        "expected_category": "pants / formal_trousers",
        "path": "input/ttttttt.jpg",
        "description": "Original real photograph of tailored black formal trousers.",
    },
    {
        "case_id": "real_06_blue_salwar_suit",
        "title": "Blue Three-Piece Embroidered Salwar Suit",
        "expected_category": "ethnic_wear / salwar_suit",
        "path": "input/a.jfif",
        "description": "Real photograph of female model wearing teal-blue embroidered kurta, trousers, and dupatta.",
    },
    {
        "case_id": "real_07_green_jacket_jeans",
        "title": "Male Green Work Jacket & Carpenter Jeans",
        "expected_category": "multi_piece / unrelated_separates",
        "path": "samples/Forest green jacket, baggy indigo carpenter jeans.png",
        "description": "Real photograph of male wearing forest green work jacket with patches and baggy carpenter jeans.",
    },
]

_UNSEEN_REAL_SPECS: list[tuple[str, str, str]] = [
    ("input/t.jfif", "Unseen: Burgundy Embroidered Anarkali Dress", "ethnic_wear / anarkali"),
    ("input/jjjj.jpg", "Unseen: Checked Plaid Formal Shirt", "upper_clothes / shirt"),
    ("input/wwwwwwwwwww.jpg", "Unseen: Male 2-Piece Embroidered Kurta Pajama", "ethnic_wear / kurta_pajama"),
    ("samples/garment_sample.jpg", "Unseen: Folded Cream Shirt on Patterned Bedsheet", "upper_clothes / shirt"),
    ("input/d.jfif", "Unseen: Pink Printed 3-Piece Ethnic Suit", "ethnic_wear / salwar_suit"),
    ("input/ddd.jfif", "Unseen: Magenta Embroidered Blouse on Hanger", "upper_clothes / blouse"),
    ("input/hh.jfif", "Unseen: Floral Maxi Dress", "dresses / maxi_dress"),
    ("input/lllll.jpg", "Unseen: 3-Piece Navy Formal Suit + Shirt + Tie", "multi_piece / formal_suit"),
    ("input/mmm.jfif", "Unseen: Olive Belted Shirt Dress", "dresses / shirt_dress"),
    ("input/uuu.jfif", "Unseen: Beige Wrap Dress", "dresses / wrap_dress"),
]


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_pil_rgb(img: Image.Image) -> str:
    return hashlib.sha256(img.convert("RGB").tobytes()).hexdigest()


def compute_pipeline_signature() -> dict[str, str]:
    """Compute a deterministic fingerprint covering backend, worker, model, dataset, and inference code."""
    h = hashlib.sha256()
    h.update(BACKEND_VERSION.encode("utf-8"))
    h.update(WORKER_VERSION.encode("utf-8"))
    h.update(DEFAULT_MODEL_CHECKPOINT.encode("utf-8"))
    h.update(CLOTH_RESOLUTION.encode("utf-8"))
    h.update(os.getenv("OPENAI_VISION_MODEL", "gpt-4o-mini").encode("utf-8"))
    for rel in _PIPELINE_HASH_FILES:
        p = Path(rel)
        if p.exists():
            h.update(rel.encode("utf-8"))
            h.update(p.read_bytes())
    return {
        "backend_version": BACKEND_VERSION,
        "worker_version": WORKER_VERSION,
        "model_checkpoint": DEFAULT_MODEL_CHECKPOINT,
        "dataset_version": DATASET_VERSION,
        "config_hash": h.hexdigest()[:16],
    }


def _make_mask_image(image_rgb: Image.Image) -> Image.Image:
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
        for d in (TEST_LAB_DIR, INPUTS_DIR, RUNS_DIR, EXPORTS_DIR, SNAPSHOTS_DIR):
            d.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._worker_thread: threading.Thread | None = None

        self._dataset: list[dict[str, Any]] = []
        self._results: dict[str, dict[str, Any]] = {}
        self._latest_snapshot_path: Path | None = None
        self._run_state: dict[str, Any] = {
            "run_id": f"init_{uuid.uuid4().hex[:8]}",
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
            "message": "Ready (real-photo dataset verified)",
        }
        self._load_or_seed()

    def _load_or_seed(self) -> None:
        needs_reseed = True
        if DATASET_PATH.exists():
            try:
                raw_ds = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
                if isinstance(raw_ds, dict) and raw_ds.get("dataset_version") == DATASET_VERSION:
                    self._dataset = list(raw_ds.get("cases") or [])
                    needs_reseed = False
            except Exception:
                needs_reseed = True

        if RESULTS_PATH.exists() and not needs_reseed:
            try:
                raw_res = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
                if isinstance(raw_res, dict) and raw_res.get("dataset_version") == DATASET_VERSION:
                    self._results = dict(raw_res.get("results") or {})
                else:
                    self._results = {}
            except Exception:
                self._results = {}

        if needs_reseed or not self._dataset:
            self._results = {}
            self._seed_clean_datasets()
            self._save_results()

    def _save_dataset(self) -> None:
        payload = {"dataset_version": DATASET_VERSION, "updated_at": _utc_now(), "cases": self._dataset}
        DATASET_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def _save_results(self) -> None:
        payload = {"dataset_version": DATASET_VERSION, "updated_at": _utc_now(), "results": self._results}
        RESULTS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def _seed_clean_datasets(self) -> None:
        """Strictly separate real-photo regression cases, missing originals, unseen real photos, and synthetic fixtures."""
        seeded: list[dict[str, Any]] = []

        # 1. Verified Real Regression Priority Cases (or honest missing_real_input)
        for spec in _REAL_PRIORITY_SPECS:
            cid = spec["case_id"]
            src_rel = spec.get("path")
            src_path = Path(src_rel) if src_rel else None
            if src_path and src_path.exists():
                dst_name = f"{cid}_input{src_path.suffix.lower() or '.png'}"
                dst_path = INPUTS_DIR / dst_name
                shutil.copy2(src_path, dst_path)
                raw = dst_path.read_bytes()
                seeded.append({
                    "case_id": cid,
                    "title": spec["title"],
                    "expected_category": spec["expected_category"],
                    "description": spec["description"],
                    "dataset_tier": "real_regression",
                    "is_synthetic": False,
                    "missing_real_input": False,
                    "priority_gate": True,
                    "target_garment": "all",  # Expected metadata NEVER overrides production inference!
                    "source_path": src_rel,
                    "image_filename": dst_name,
                    "image_sha256": _sha256_bytes(raw),
                    "created_at": _utc_now(),
                })
            else:
                seeded.append({
                    "case_id": cid,
                    "title": f"{spec['title']} [MISSING ORIGINAL PHOTO]",
                    "expected_category": spec["expected_category"],
                    "description": spec["description"],
                    "dataset_tier": "missing_real_input",
                    "is_synthetic": False,
                    "missing_real_input": True,
                    "priority_gate": True,
                    "target_garment": "all",
                    "source_path": None,
                    "image_filename": None,
                    "image_sha256": None,
                    "created_at": _utc_now(),
                })

        # 2. Unseen Real Photos (input/ & samples/)
        seen_hashes = {c["image_sha256"] for c in seeded if c.get("image_sha256")}
        for idx, (rel_path, title, exp_cat) in enumerate(_UNSEEN_REAL_SPECS, start=1):
            p = Path(rel_path)
            if not p.exists():
                continue
            raw = p.read_bytes()
            h = _sha256_bytes(raw)
            if h in seen_hashes:
                continue
            seen_hashes.add(h)
            cid = f"unseen_{idx:02d}_{p.stem[:14]}"
            dst_name = f"{cid}_input{p.suffix.lower() or '.jpg'}"
            (INPUTS_DIR / dst_name).write_bytes(raw)
            seeded.append({
                "case_id": cid,
                "title": title,
                "expected_category": exp_cat,
                "description": f"Real evaluation photograph from {rel_path}",
                "dataset_tier": "real_unseen",
                "is_synthetic": False,
                "missing_real_input": False,
                "priority_gate": False,
                "target_garment": "all",
                "source_path": rel_path,
                "image_filename": dst_name,
                "image_sha256": h,
                "created_at": _utc_now(),
            })

        # 3. Quarantine synthetic illustrations cleanly from legacy verification_results.json
        if LEGACY_RESULTS_PATH.exists():
            try:
                legacy = json.loads(LEGACY_RESULTS_PATH.read_text(encoding="utf-8"))
                for item in legacy:
                    num = int(item.get("case_id", 0))
                    src_p = LEGACY_CASES_DIR / (item.get("input_image") or f"case_{num:02d}_input.png")
                    if not src_p.exists():
                        continue
                    raw = src_p.read_bytes()
                    h = _sha256_bytes(raw)
                    # Only include genuine small synthetic drawings as quarantined synthetic fixtures (avoid re-adding case_02 green jacket)
                    if len(raw) < 20000:
                        cid = f"synth_{num:02d}"
                        dst_name = f"{cid}_input{src_p.suffix or '.png'}"
                        shutil.copy2(src_p, INPUTS_DIR / dst_name)
                        seeded.append({
                            "case_id": cid,
                            "title": f"[SYNTHETIC FIXTURE] {item.get('title', cid)}",
                            "expected_category": item.get("category") or "synthetic",
                            "description": "Quarantined synthetic illustration from unit/dev fixtures. Excluded from real-photo metrics.",
                            "dataset_tier": "synthetic_fixture",
                            "is_synthetic": True,
                            "missing_real_input": False,
                            "priority_gate": False,
                            "target_garment": "all",
                            "source_path": str(src_p.as_posix()),
                            "image_filename": dst_name,
                            "image_sha256": h,
                            "created_at": _utc_now(),
                        })
            except Exception as exc:
                logger.warning("Synthetic quarantine load skipped: %s", exc)

        self._dataset = seeded
        self._save_dataset()

    def seed_unseen_input_photos(self, limit: int = 12) -> list[dict[str, Any]]:
        """Import additional real unseen photographs from workspace input/ & samples/ directories without duplicates."""
        with self._lock:
            existing_hashes = {c.get("image_sha256") for c in self._dataset if c.get("image_sha256")}
            added: list[dict[str, Any]] = []
            for folder in (Path("input"), Path("samples")):
                if not folder.exists():
                    continue
                for p in sorted(folder.iterdir()):
                    if len(added) >= limit:
                        break
                    if not p.is_file() or p.suffix.lower() not in (".jpg", ".jpeg", ".png", ".jfif", ".webp"):
                        continue
                    raw = p.read_bytes()
                    h = _sha256_bytes(raw)
                    if h in existing_hashes:
                        continue
                    existing_hashes.add(h)
                    cid = f"unseen_{len(self._dataset) + 1:02d}_{uuid.uuid4().hex[:4]}"
                    dst_name = f"{cid}_input{p.suffix.lower() or '.jpg'}"
                    (INPUTS_DIR / dst_name).write_bytes(raw)
                    entry = {
                        "case_id": cid,
                        "title": f"Unseen Real Photo: {p.stem[:32]}",
                        "expected_category": "unseen_real_photo",
                        "description": f"Imported from {p.as_posix()}",
                        "dataset_tier": "real_unseen",
                        "is_synthetic": False,
                        "missing_real_input": False,
                        "priority_gate": False,
                        "target_garment": "all",
                        "source_path": str(p.as_posix()),
                        "image_filename": dst_name,
                        "image_sha256": h,
                        "created_at": _utc_now(),
                    }
                    self._dataset.append(entry)
                    added.append(entry)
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
        is_synthetic: bool = False,
    ) -> dict[str, Any]:
        """Add an uploaded image permanently into the real unseen evaluation tier."""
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
                "title": (title or Path(filename).stem or cid).strip(),
                "expected_category": category or "apparel",
                "description": description or f"Uploaded photograph ({filename})",
                "dataset_tier": "synthetic_fixture" if is_synthetic else "real_unseen",
                "is_synthetic": bool(is_synthetic),
                "missing_real_input": False,
                "priority_gate": bool(priority_gate),
                "target_garment": target_garment or "all",
                "source_path": filename,
                "image_filename": dst_name,
                "image_sha256": _sha256_bytes(png_bytes),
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
            f"{sig['dataset_version']}|{sig['backend_version']}|{sig['worker_version']}|"
            f"{sig['model_checkpoint']}|{sig['config_hash']}"
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]

    def _run_single_case(
        self,
        case_entry: dict[str, Any],
        sig: dict[str, str],
        use_cache: bool = True,
        run_id: str = "manual",
    ) -> dict[str, Any]:
        cid = case_entry["case_id"]
        if case_entry.get("missing_real_input") or not case_entry.get("image_filename"):
            missing_entry = {
                "case_id": cid,
                "run_id": run_id,
                "title": case_entry["title"],
                "dataset_tier": "missing_real_input",
                "is_synthetic": False,
                "missing_real_input": True,
                "expected_category": case_entry.get("expected_category"),
                "detected_category": None,
                "priority_gate": bool(case_entry.get("priority_gate")),
                "automated_status": "missing_real_input",
                "manual_status": "unreviewed",
                "is_cached": False,
                "execution_origin": "missing_real_input",
                "processing_route": "not_executed",
                "gpu_invoked": False,
                "validation": None,
                "diagnosis": None,
                "updated_at": _utc_now(),
            }
            with self._lock:
                self._results[cid] = missing_entry
                self._save_results()
            return missing_entry

        src_path = INPUTS_DIR / case_entry["image_filename"]
        img_bytes = src_path.read_bytes()
        actual_src_sha = _sha256_bytes(img_bytes)
        cache_key = self._build_cache_key(case_entry, sig)

        with self._lock:
            existing = self._results.get(cid)
            if (
                use_cache
                and existing
                and existing.get("cache_key") == cache_key
                and existing.get("source_image_sha256") == actual_src_sha
                and existing.get("automated_status") in ("passed", "failed", "needs_review")
                and existing.get("generated_image_url")
            ):
                reused = dict(existing)
                reused["is_cached"] = True
                reused["run_id"] = run_id
                reused["execution_origin"] = "cached_reuse"
                reused["cache_reason"] = (
                    "Source SHA-256, dataset version, backend version, worker version, checkpoint, and pipeline config unchanged."
                )
                self._results[cid] = reused
                self._save_results()
                return reused

        input_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        # CRITICAL ANTI-CONTAMINATION RULE: Do NOT pass expected regression category/title/description into production inference!
        t0 = time.perf_counter()
        log_handler = _ThreadLogCaptureHandler(threading.get_ident())
        app_logger = logging.getLogger("app")
        app_logger.addHandler(log_handler)

        error_text: str | None = None
        pipeline_res: dict[str, Any] = {}
        try:
            bind_prompt(run_id=run_id, case_id=cid)
            pipeline_res = process_garment_pipeline(
                image_bytes=img_bytes,
                target_garment="all",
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
                "run_id": run_id,
                "title": case_entry["title"],
                "dataset_tier": case_entry.get("dataset_tier", "real_unseen"),
                "is_synthetic": bool(case_entry.get("is_synthetic", False)),
                "missing_real_input": False,
                "expected_category": case_entry.get("expected_category"),
                "detected_category": None,
                "priority_gate": bool(case_entry.get("priority_gate")),
                "automated_status": "failed",
                "manual_status": (self._results.get(cid) or {}).get("manual_status", "unreviewed"),
                "manual_notes": (self._results.get(cid) or {}).get("manual_notes", ""),
                "is_cached": False,
                "execution_origin": "fresh_error",
                "cache_key": cache_key,
                "source_image_sha256": actual_src_sha,
                "vision_input_sha256": _sha256_pil_rgb(input_img),
                "reference_crop_sha256": None,
                "output_image_sha256": None,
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
                "worker_version": sig["worker_version"],
                "backend_version": sig["backend_version"],
                "dataset_version": sig["dataset_version"],
                "pipeline_config_hash": sig["config_hash"],
                "duration_ms": duration_ms,
                "gpu_time_ms": 0.0,
                "estimated_cost_usd": 0.0,
                "vision_json": None,
                "final_prompt": None,
                "negative_constraints": None,
                "reference_conditioning": None,
                "component_summary": {"detected_garments": 0, "reconstructed_garments": 0, "verified_garments": 0, "outfit_groups": 0},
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
        comp_summary = pipeline_res.get("component_summary") or {
            "detected_garments": len(garments),
            "reconstructed_garments": len(garments),
            "verified_garments": sum(1 for g in garments if (g.get("validation_metrics") or {}).get("verified")),
            "outfit_groups": 1 if outfit_group else 0,
        }
        route = primary.get("processing_route") or pipeline_res.get("processing_route") or "unknown"
        gpu_invoked = not str(route).startswith("route_a")
        diag_block = pipeline_res.get("diagnostics") or {}
        gpu_ms = float(diag_block.get("gpu_generation_time_ms") or (duration_ms if gpu_invoked else 0.0))
        cost_usd = round((gpu_ms / 1000.0) * GPU_COST_PER_SECOND_USD, 5) if gpu_invoked else 0.0

        primary_img_name = primary.get("image") or Path(primary.get("output_png_url", "")).name
        primary_out_path = OUTPUT_DIR / primary_img_name
        preview_url = (outfit_group or {}).get("complete_outfit_preview")
        display_out_path = OUTPUT_DIR / Path(preview_url).name if (preview_url and (OUTPUT_DIR / Path(preview_url).name).exists()) else primary_out_path
        out_img = Image.open(display_out_path).convert("RGB") if display_out_path.exists() else Image.new("RGB", (1024, 1024), (255, 255, 255))

        gen_name = f"{cid}_{run_uid}_out.png"
        mask_name = f"{cid}_{run_uid}_mask.png"
        comp_name = f"{cid}_{run_uid}_compare.png"
        out_img.save(RUNS_DIR / gen_name, format="PNG")
        _make_mask_image(out_img).save(RUNS_DIR / mask_name, format="PNG")
        out_sha256 = _sha256_bytes((RUNS_DIR / gen_name).read_bytes())

        # Independent component validation & honest ensemble score aggregation (never inflate broken outfit to 94%!)
        comp_fids = []
        comp_coverages = []
        val_errors: list[str] = []
        for idx_g, g in enumerate(garments):
            vm = g.get("validation_metrics") or {}
            comp_fids.append(float(vm.get("garment_fidelity_score") or 0.0))
            if vm.get("validation_coverage") is not None:
                comp_coverages.append(float(vm["validation_coverage"]))
            lbl = g.get("recognized_label") or f"Component {idx_g + 1}"
            for err in vm.get("errors") or g.get("validation_errors") or []:
                msg = f"[{lbl}] {err}" if len(garments) > 1 else err
                if msg not in val_errors:
                    val_errors.append(msg)

        all_verified = all(bool((g.get("validation_metrics") or {}).get("verified")) for g in garments)
        any_rejected = any(
            str((g.get("validation_metrics") or {}).get("quality_tier", "")).lower() == "rejected"
            for g in garments
        )

        # Guard for unrelated separates: never merge Forest Green Jacket + Carpenter Jeans into an outfit_group
        if "unrelated" in str(case_entry.get("expected_category", "")).lower() and outfit_group is not None:
            any_rejected = True
            all_verified = False
            val_errors.append("Outfit grouping failure: unrelated casual separates were incorrectly merged into one ensemble.")

        if all_verified:
            auto_status = "passed"
        elif any_rejected:
            auto_status = "failed"
        else:
            auto_status = "needs_review"

        val = dict(primary.get("validation_metrics") or {})
        agg_fid = round(min(comp_fids) if (comp_fids and not all_verified) else (sum(comp_fids) / max(1, len(comp_fids))), 2)
        agg_cov = round(sum(comp_coverages) / max(1, len(comp_coverages)), 2) if comp_coverages else val.get("validation_coverage", 1.0)
        val["verified"] = all_verified
        val["garment_fidelity_score"] = agg_fid
        val["validation_coverage"] = agg_cov
        val["errors"] = val_errors
        val["count_status"] = f"{comp_summary.get('verified_garments', 0)}/{len(garments)} Components Verified"
        val["quality_tier"] = "rejected" if auto_status == "failed" else ("needs_review" if auto_status == "needs_review" else val.get("quality_tier", "silver"))

        de_val = val.get("delta_e")
        badge_txt = f"{auto_status.upper()} ({agg_fid * 100:.0f}% fid, dE={de_val})"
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
            "conditioning_supported": trace.get("conditioning_supported"),
            "conditioning_applied": trace.get("conditioning_applied"),
            "conditioning_mode": trace.get("conditioning_mode"),
            "pipeline_class": trace.get("pipeline_class"),
            "all_crops": [
                {
                    "category": g.get("category"),
                    "box_2d": (g.get("trace") or {}).get("box_2d"),
                    "crop_dimensions": (g.get("trace") or {}).get("crop_dimensions"),
                    "reference_crop_sha256": (g.get("trace") or {}).get("reference_crop_sha256"),
                }
                for g in garments
            ] if len(garments) > 1 else None,
        }

        prev_manual = self._results.get(cid) or {}
        entry = {
            "case_id": cid,
            "run_id": run_id,
            "title": case_entry["title"],
            "dataset_tier": case_entry.get("dataset_tier", "real_unseen"),
            "is_synthetic": bool(case_entry.get("is_synthetic", False)),
            "missing_real_input": False,
            "expected_category": case_entry.get("expected_category"),
            "detected_category": primary.get("category"),
            "detected_label": primary.get("recognized_label"),
            "priority_gate": bool(case_entry.get("priority_gate")),
            "automated_status": auto_status,
            "manual_status": prev_manual.get("manual_status", "unreviewed"),
            "manual_notes": prev_manual.get("manual_notes", ""),
            "is_cached": False,
            "execution_origin": "fresh_gpu_inference" if gpu_invoked else "direct_pixel_preservation",
            "cache_key": cache_key,
            "source_image_sha256": actual_src_sha,
            "vision_input_sha256": trace.get("vision_input_sha256") or _sha256_pil_rgb(input_img),
            "reference_crop_sha256": trace.get("reference_crop_sha256"),
            "output_image_sha256": out_sha256,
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
            "worker_version": trace.get("worker_version") or sig["worker_version"],
            "backend_version": sig["backend_version"],
            "dataset_version": sig["dataset_version"],
            "pipeline_config_hash": sig["config_hash"],
            "duration_ms": duration_ms,
            "gpu_time_ms": round(gpu_ms, 2),
            "estimated_cost_usd": cost_usd,
            "vision_json": vision_payload,
            "final_prompt": trace.get("prompt"),
            "negative_constraints": trace.get("negative_constraints"),
            "reference_conditioning": ref_cond,
            "component_summary": comp_summary,
            "validation": val,
            "trace": trace,
            "garments": [
                {
                    "garment_id": g.get("garment_id"),
                    "category": g.get("category"),
                    "recognized_label": g.get("recognized_label"),
                    "output_png_url": g.get("output_png_url"),
                    "runpod_job_id": g.get("runpod_job_id"),
                    "output_image_sha256": (g.get("trace") or {}).get("output_image_sha256"),
                    "validation_metrics": g.get("validation_metrics"),
                }
                for g in garments
            ],
            "outfit_group": outfit_group,
            "captured_logs": captured_logs[-20:],
            "updated_at": _utc_now(),
        }

        entry["diagnosis"] = diagnose_failure(entry, captured_logs=captured_logs) if auto_status != "passed" else None

        with self._lock:
            self._results[cid] = entry
            self._save_results()
        return entry

    def _resolve_concurrency(self, requested: int | str) -> int:
        if isinstance(requested, int) and requested >= 1:
            return min(4, requested)
        return FLUX1_PARALLEL_JOBS

    def start_run(
        self,
        mode: str = "real_priority_gate",
        case_ids: list[str] | None = None,
        concurrency: int | str = "auto",
        use_cache: bool = True,
        stop_on_gate_failure: bool = True,
    ) -> dict[str, Any]:
        """Start Test Lab run. Synthetic fixtures are never run unless explicitly selected via case_ids."""
        with self._lock:
            if self._run_state["active"]:
                raise RuntimeError("A Test Lab run is already active. Stop it before starting a new run.")

            all_cases = list(self._dataset)
            if not all_cases:
                raise ValueError("Regression dataset is empty.")

            real_runnable = [c for c in all_cases if not c.get("is_synthetic") and not c.get("missing_real_input")]

            if mode == "selected":
                id_set = set(case_ids or [])
                target_cases = [c for c in all_cases if c["case_id"] in id_set and not c.get("missing_real_input")]
            elif mode == "failed_only":
                target_cases = [
                    c for c in real_runnable
                    if (self._results.get(c["case_id"]) or {}).get("automated_status") in ("failed", "needs_review", None, "pending")
                ]
            elif mode in ("priority_only", "real_priority_gate"):
                target_cases = [c for c in real_runnable if c.get("priority_gate")]
            elif mode == "priority_gate_then_all":
                pri = [c for c in real_runnable if c.get("priority_gate")]
                rest = [c for c in real_runnable if not c.get("priority_gate")]
                target_cases = pri + rest
            else:  # "all" -> all real runnable cases (never silently waste GPU on synthetic)
                target_cases = real_runnable

            if not target_cases:
                raise ValueError("No runnable real-photo cases matched this mode.")

            self._stop_event.clear()
            workers = self._resolve_concurrency(concurrency)
            run_id = f"run_{uuid.uuid4().hex[:8]}"
            ordered_ids = [c["case_id"] for c in target_cases]
            self._run_state.update({
                "run_id": run_id,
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
                "message": f"Starting real-photo suite ({len(target_cases)} case(s), {workers}x concurrency)...",
            })

        self._worker_thread = threading.Thread(
            target=copy_context().run,
            args=(self._run_loop, target_cases, mode, workers, use_cache, stop_on_gate_failure, run_id),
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
        run_id: str,
    ) -> None:
        sig = compute_pipeline_signature()
        fresh_durations: list[float] = []

        def _execute_batch(batch: list[dict[str, Any]], label: str) -> bool:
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
                    fut = pool.submit(copy_context().run, self._run_single_case, c, sig, use_cache, run_id)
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
                        avg_sec = (sum(fresh_durations) / len(fresh_durations)) if fresh_durations else 15.0
                        self._run_state["eta_seconds"] = round((rem * avg_sec) / max(1, workers), 1)
            return not self._stop_event.is_set()

        try:
            if mode == "priority_gate_then_all":
                pri_batch = [c for c in target_cases if c.get("priority_gate")]
                rest_batch = [c for c in target_cases if not c.get("priority_gate")]
                if pri_batch:
                    if not _execute_batch(pri_batch, "Real Priority Gate"):
                        with self._lock:
                            self._run_state["stopped"] = True
                            self._run_state["message"] = "Stopped during Real Priority Gate."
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
                                f"Priority Gate Halted: {len(gate_failures)} real regression case(s) failed "
                                f"({', '.join(gate_failures)}). Remaining {len(rest_batch)} unseen cases paused."
                            )
                        return
                if rest_batch and not self._stop_event.is_set():
                    _execute_batch(rest_batch, "Real Unseen Evaluation")
            else:
                _execute_batch(target_cases, "Real-Photo Suite")

            with self._lock:
                if self._stop_event.is_set():
                    self._run_state["stopped"] = True
                    self._run_state["message"] = f"Stopped cleanly. {len(self._run_state['pending_resume_ids'])} case(s) ready to resume."
                else:
                    self._run_state["pending_resume_ids"] = []
                    self._run_state["eta_seconds"] = 0.0
                    self._run_state["message"] = (
                        f"Finished ({run_id}): {self._run_state['passed']} passed, "
                        f"{self._run_state['needs_review']} needs review, {self._run_state['failed']} failed."
                    )
        finally:
            with self._lock:
                self._run_state["active"] = False
                self._run_state["running_ids"] = []
                self._run_state["finished_at"] = _utc_now()
                # Freeze an immutable snapshot automatically when a batch finishes
                self._capture_snapshot_locked()

    def stop_run(self) -> dict[str, Any]:
        self._stop_event.set()
        with self._lock:
            self._run_state["stopped"] = True
            self._run_state["message"] = "Stopping after active in-flight job(s)..."
        return self.get_state()

    def resume_run(self, concurrency: int | str | None = None, use_cache: bool | None = None) -> dict[str, Any]:
        with self._lock:
            pending = list(self._run_state.get("pending_resume_ids") or [])
            if not pending:
                pending = [
                    c["case_id"] for c in self._dataset
                    if not c.get("is_synthetic") and not c.get("missing_real_input") and c["case_id"] not in self._results
                ]
            if not pending:
                raise ValueError("No pending or interrupted real cases remain to resume.")
            workers = concurrency if concurrency is not None else self._run_state.get("concurrency", "auto")
            cache_flag = self._run_state.get("use_cache", True) if use_cache is None else use_cache
        return self.start_run(mode="selected", case_ids=pending, concurrency=workers, use_cache=cache_flag, stop_on_gate_failure=False)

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
                    and res.get("source_image_sha256") == c.get("image_sha256")
                    and res.get("automated_status") in ("passed", "failed", "needs_review")
                )
                in_url = f"/outputs/test_lab/inputs/{c['image_filename']}" if c.get("image_filename") else None
                merged_cases.append({
                    "case": {**c, "input_image_url": in_url},
                    "result": res,
                    "cache_valid": cache_valid,
                    "is_running": cid in self._run_state.get("running_ids", []),
                    "is_queued": cid in self._run_state.get("queued_ids", []),
                })

            real_items = [m for m in merged_cases if m["case"]["dataset_tier"] in ("real_regression", "real_unseen")]
            missing_items = [m for m in merged_cases if m["case"]["dataset_tier"] == "missing_real_input"]
            synth_items = [m for m in merged_cases if m["case"]["dataset_tier"] == "synthetic_fixture"]

            def _calc_counts(bucket: list[dict[str, Any]]) -> dict[str, int]:
                return {
                    "total": len(bucket),
                    "passed": sum(1 for m in bucket if (m["result"] or {}).get("automated_status") == "passed"),
                    "failed": sum(1 for m in bucket if (m["result"] or {}).get("automated_status") == "failed"),
                    "needs_review": sum(1 for m in bucket if (m["result"] or {}).get("automated_status") == "needs_review"),
                    "pending": sum(1 for m in bucket if m["result"] is None or (m["result"] or {}).get("automated_status") == "pending"),
                    "manual_approved": sum(1 for m in bucket if (m["result"] or {}).get("manual_status") == "approved"),
                    "manual_rejected": sum(1 for m in bucket if (m["result"] or {}).get("manual_status") == "rejected"),
                }

            real_counts = _calc_counts(real_items)
            executed_real = real_counts["passed"] + real_counts["failed"] + real_counts["needs_review"]
            real_counts["acceptance_rate_pct"] = round(100.0 * real_counts["passed"] / executed_real, 1) if executed_real else 0.0
            real_counts["missing_real_input"] = len(missing_items)
            real_counts["synthetic_quarantined"] = len(synth_items)

            return {
                "pipeline_signature": sig,
                "run_state": dict(self._run_state),
                "summary": real_counts,
                "synthetic_summary": _calc_counts(synth_items),
                "items": merged_cases,
            }

    # ---- Immutable Snapshot Exports (Zero Cross-Page Divergence) ----

    def _capture_snapshot_locked(self) -> dict[str, Any]:
        state = self.get_state()
        snap = {
            "run_id": state["run_state"].get("run_id") or f"snap_{uuid.uuid4().hex[:8]}",
            "snapshot_timestamp": _utc_now(),
            "pipeline_signature": state["pipeline_signature"],
            "run_state": state["run_state"],
            "real_summary": state["summary"],
            "synthetic_summary": state["synthetic_summary"],
            "items": state["items"],
        }
        snap_path = SNAPSHOTS_DIR / f"snapshot_{snap['run_id']}.json"
        snap_path.write_text(json.dumps(snap, indent=2), encoding="utf-8")
        self._latest_snapshot_path = snap_path
        return snap

    def get_export_snapshot(self, refresh: bool = True) -> dict[str, Any]:
        with self._lock:
            if not refresh and self._latest_snapshot_path and self._latest_snapshot_path.exists():
                return json.loads(self._latest_snapshot_path.read_text(encoding="utf-8"))
            return self._capture_snapshot_locked()

    def export_results_json(self, snapshot: dict[str, Any] | None = None) -> Path:
        snap = snapshot or self.get_export_snapshot(refresh=True)
        out_path = EXPORTS_DIR / "verification_results.json"
        payload = {
            "run_id": snap["run_id"],
            "snapshot_timestamp": snap["snapshot_timestamp"],
            "pipeline_signature": snap["pipeline_signature"],
            "summary": snap["real_summary"],
            "synthetic_summary": snap["synthetic_summary"],
            "run_state": snap["run_state"],
            "cases": [
                item["result"]
                or {
                    **item["case"],
                    "automated_status": "missing_real_input" if item["case"].get("missing_real_input") else "pending",
                    "execution_origin": "missing_real_input" if item["case"].get("missing_real_input") else "pending",
                    "manual_status": "unreviewed",
                }
                for item in snap["items"]
            ],
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out_path

    def generate_visual_summary_pages(
        self,
        page_size: int = 6,
        snapshot: dict[str, Any] | None = None,
        include_synthetic: bool = False,
    ) -> list[Path]:
        """Generate paginated compact visual_summary PNGs strictly from ONE immutable snapshot (real photos by default)."""
        snap = snapshot or self.get_export_snapshot(refresh=False)
        items = [
            m for m in snap["items"]
            if include_synthetic or m["case"]["dataset_tier"] != "synthetic_fixture"
        ]
        sig = snap["pipeline_signature"]
        s = snap["real_summary"]

        if not items:
            blank = Image.new("RGB", (1480, 260), (11, 16, 32))
            p = EXPORTS_DIR / "visual_summary.png"
            blank.save(p)
            return [p]

        pages: list[Path] = []
        total_pages = max(1, (len(items) + page_size - 1) // page_size)
        for p_idx in range(total_pages):
            chunk = items[p_idx * page_size : (p_idx + 1) * page_size]
            row_h = 228
            hdr_h = 88
            width = 1520
            height = hdr_h + len(chunk) * row_h + 20
            sheet = Image.new("RGB", (width, height), (11, 16, 32))
            draw = ImageDraw.Draw(sheet)

            draw.rectangle([(0, 0), (width, hdr_h)], fill=(15, 23, 42))
            draw.text(
                (24, 14),
                f"ARANGTIK REAL-PHOTO TEST LAB SUMMARY -- PAGE {p_idx + 1}/{total_pages} | Run: {snap['run_id']} | Snap: {snap['snapshot_timestamp']}",
                fill=(241, 245, 249),
            )
            draw.text(
                (24, 40),
                f"Real Photos: {s['total']} | Pass: {s['passed']} | Needs Review: {s['needs_review']} | Failed: {s['failed']} | Pending: {s['pending']} | Missing Real Input: {s['missing_real_input']} | Synthetic Excluded: {s['synthetic_quarantined']}",
                fill=(22, 214, 160),
            )
            draw.text(
                (24, 64),
                f"Backend v{sig['backend_version']} | Worker {sig['worker_version']} | Model: {sig['model_checkpoint']} | Dataset: {sig['dataset_version']} | Manual Approved: {s['manual_approved']}",
                fill=(148, 163, 184),
            )

            for r_idx, entry in enumerate(chunk):
                y0 = hdr_h + r_idx * row_h
                draw.rectangle([(16, y0 + 8), (width - 16, y0 + row_h - 8)], fill=(21, 29, 46), outline=(41, 54, 74), width=1)
                c = entry["case"]
                r = entry["result"] or {}
                is_missing = bool(c.get("missing_real_input"))

                if c.get("image_filename"):
                    in_path = INPUTS_DIR / c["image_filename"]
                    if in_path.exists():
                        im_in = Image.open(in_path).convert("RGB")
                        im_in.thumbnail((180, 180), Image.Resampling.LANCZOS)
                        sheet.paste(im_in, (32 + (180 - im_in.width) // 2, y0 + 22 + (180 - im_in.height) // 2))
                else:
                    draw.rectangle([(32, y0 + 22), (212, y0 + 202)], outline=(100, 116, 139), width=1)
                    draw.text((48, y0 + 102), "NO REAL PHOTO", fill=(248, 113, 113))

                gen_url = r.get("generated_image_url")
                if gen_url:
                    out_p = OUTPUT_DIR / gen_url.replace("/outputs/", "", 1)
                    if out_p.exists():
                        im_out = Image.open(out_p).convert("RGB")
                        im_out.thumbnail((180, 180), Image.Resampling.LANCZOS)
                        sheet.paste(im_out, (232 + (180 - im_out.width) // 2, y0 + 22 + (180 - im_out.height) // 2))
                else:
                    draw.rectangle([(232, y0 + 22), (412, y0 + 202)], outline=(71, 85, 105), width=1)
                    draw.text((262, y0 + 102), "MISSING" if is_missing else "PENDING", fill=(148, 163, 184))

                tx = 436
                auto_st = "MISSING_REAL_INPUT" if is_missing else str(r.get("automated_status") or "pending").upper()
                man_st = str(r.get("manual_status") or "unreviewed").upper()
                origin_str = "missing_real_input" if is_missing else str(r.get("execution_origin") or "pending")
                st_color = (22, 214, 160) if auto_st == "PASSED" else ((245, 158, 11) if auto_st in ("NEEDS_REVIEW", "PENDING") else (239, 68, 68))

                draw.text((tx, y0 + 18), f"{c['case_id']} [{c['dataset_tier']}] | {c['title'][:60]}", fill=(241, 245, 249))
                draw.text((tx, y0 + 44), f"AUTO: {auto_st}   |   MANUAL: {man_st}   |   Origin: {origin_str}", fill=st_color)

                val = r.get("validation") or {}
                fid = val.get("garment_fidelity_score")
                cov = val.get("validation_coverage")
                de = val.get("delta_e")
                fid_txt = f"{fid * 100:.0f}%" if isinstance(fid, (int, float)) else "N/A"
                cov_txt = f"{cov * 100:.0f}%" if isinstance(cov, (int, float)) else "N/A"
                de_txt = f"{de:.2f}" if isinstance(de, (int, float)) else "N/A"
                cs = r.get("component_summary") or {}
                comp_txt = f"{cs.get('verified_garments', 0)}/{cs.get('detected_garments', 0)} comps" if cs else "N/A"

                draw.text(
                    (tx, y0 + 72),
                    f"ExpCat: {c.get('expected_category')} | DetCat: {r.get('detected_category') or 'N/A'} | Route: {r.get('processing_route') or 'not_executed'}",
                    fill=(148, 163, 184),
                )
                draw.text(
                    (tx, y0 + 98),
                    f"Fidelity: {fid_txt} | Coverage: {cov_txt} | dE00: {de_txt} | {comp_txt} | src_sha: {(c.get('image_sha256') or 'N/A')[:12]}",
                    fill=(148, 163, 184),
                )
                if r:
                    job_lbl = r.get("runpod_job_id") or r.get("gpu_job_id") or ("Route A Direct" if r.get("processing_route", "").startswith("route_a") else "N/A")
                    dur_lbl = f"{r.get('duration_ms', 0)}ms"
                else:
                    job_lbl = "Not Executed"
                    dur_lbl = "--"
                draw.text((tx, y0 + 124), f"GPU Job: {job_lbl} | Duration: {dur_lbl} | Worker: {r.get('worker_version') or 'N/A'}", fill=(148, 163, 184))

                diag = r.get("diagnosis") or {}
                if diag:
                    draw.text((tx, y0 + 150), f"Failure Stage: {diag.get('primary_stage', 'Unknown')}", fill=(252, 165, 165))
                    draw.text((tx, y0 + 174), str(diag.get("root_cause_summary", "")).replace("ΔE₀₀", "dE00").replace("ΔE", "dE")[:110], fill=(203, 213, 225))
                elif auto_st == "PASSED":
                    draw.text((tx, y0 + 152), "All measured structural, component, geometry & CIEDE2000 checks passed.", fill=(134, 239, 172))

            page_path = EXPORTS_DIR / f"visual_summary_p{p_idx + 1}.png"
            sheet.save(page_path, format="PNG")
            pages.append(page_path)
            if p_idx == 0:
                sheet.save(EXPORTS_DIR / "visual_summary.png", format="PNG")
        return pages

    def generate_html_report(self, snapshot: dict[str, Any] | None = None) -> Path:
        """Build standalone HTML verification report from one immutable snapshot."""
        snap = snapshot or self.get_export_snapshot(refresh=False)
        s = snap["real_summary"]
        sig = snap["pipeline_signature"]
        rs = snap["run_state"]

        def _b64_url(url: str | None) -> str:
            if not url:
                return ""
            rel = url.replace("/outputs/", "", 1).replace("/api/outputs/", "", 1)
            p = OUTPUT_DIR / rel
            if not p.exists():
                return ""
            ext = p.suffix.lower().lstrip(".") or "png"
            mime = "jpeg" if ext in ("jpg", "jpeg", "jfif") else ext
            return f"data:image/{mime};base64,{base64.b64encode(p.read_bytes()).decode('ascii')}"

        cards_html: list[str] = []
        for entry in snap["items"]:
            c = entry["case"]
            r = entry["result"] or {}
            if c["dataset_tier"] == "synthetic_fixture":
                continue  # Separate synthetic fixtures from real-photo report body

            is_missing = bool(c.get("missing_real_input"))
            auto_st = "MISSING_REAL_INPUT" if is_missing else str(r.get("automated_status") or "pending").upper()
            man_st = str(r.get("manual_status") or "unreviewed").upper()
            val = r.get("validation") or {}
            diag = r.get("diagnosis") or {}

            in_b64 = _b64_url(c.get("input_image_url"))
            out_b64 = _b64_url(r.get("generated_image_url"))
            mask_b64 = _b64_url(r.get("mask_image_url"))

            # Individual component gallery when outfit has multiple items
            comp_imgs = ""
            if len(r.get("garments") or []) > 1:
                comp_thumbs = []
                for g in r["garments"]:
                    cb64 = _b64_url(g.get("output_png_url"))
                    gvm = g.get("validation_metrics") or {}
                    g_tier = str(gvm.get("quality_tier") or "unknown").upper()
                    comp_thumbs.append(
                        f"<div style='background:#090E1A;padding:6px;border-radius:6px;'>"
                        f"<img src='{cb64}' style='max-height:160px;background:#fff;'/><br/>"
                        f"<small>{html.escape(str(g.get('recognized_label')))} ({g_tier}, dE={gvm.get('delta_e')})</small></div>"
                    )
                comp_imgs = f"<div style='display:flex;gap:8px;flex-wrap:wrap;margin:8px 0;'>{''.join(comp_thumbs)}</div>"

            badge_cls = "pass" if auto_st == "PASSED" else ("warn" if auto_st in ("NEEDS_REVIEW", "PENDING") else "fail")
            fid = val.get("garment_fidelity_score")
            cov = val.get("validation_coverage")
            de = val.get("delta_e")

            cards_html.append(f"""
            <div class="card {badge_cls}">
              <div class="card-head">
                <div>
                  <h3>{html.escape(c['case_id'])} [{html.escape(c['dataset_tier'])}] — {html.escape(c['title'])}</h3>
                  <small>Expected Meta: {html.escape(str(c.get('expected_category')))} | Detected: {html.escape(str(r.get('detected_category') or 'N/A'))} | Route: {html.escape(str(r.get('processing_route') or 'not_executed'))} | Origin: {html.escape(str(r.get('execution_origin') or ('missing_real_input' if is_missing else 'pending')))}</small>
                </div>
                <div class="badges">
                  <span class="pill {badge_cls}">AUTO: {auto_st}</span>
                  <span class="pill man">MANUAL: {man_st}</span>
                </div>
              </div>
              <div class="img-grid">
                <div><label>Original Input</label>{f'<img src="{in_b64}"/>' if in_b64 else '<p>Missing Real Input</p>'}</div>
                <div><label>Generated / Ensemble Output</label>{f'<img src="{out_b64}"/>' if out_b64 else '<p>Not Executed</p>'}</div>
                <div><label>Foreground Mask</label>{f'<img src="{mask_b64}"/>' if mask_b64 else '<p>N/A</p>'}</div>
              </div>
              {comp_imgs}
              <div class="metrics">
                <span>Fidelity: <b>{f'{fid*100:.0f}%' if isinstance(fid,(int,float)) else 'N/A'}</b></span>
                <span>Coverage: <b>{f'{cov*100:.0f}%' if isinstance(cov,(int,float)) else 'N/A'}</b></span>
                <span>ΔE₀₀: <b>{f'{de:.2f}' if isinstance(de,(int,float)) else 'N/A'}</b></span>
                <span>GPU Job: <b>{html.escape(str(r.get('runpod_job_id') or r.get('gpu_job_id') or ('Not Executed' if not r else 'Route A Direct')))}</b></span>
                <span>Source SHA: <code>{html.escape(str(c.get('image_sha256') or 'N/A')[:12])}</code></span>
                <span>Crop SHA: <code>{html.escape(str(r.get('reference_crop_sha256') or 'N/A')[:12])}</code></span>
                <span>Out SHA: <code>{html.escape(str(r.get('output_image_sha256') or 'N/A')[:12])}</code></span>
              </div>
              {f"<div class='diag-box'><strong>Stage:</strong> {html.escape(str(diag.get('primary_stage')))}<br/><strong>Summary:</strong> {html.escape(str(diag.get('root_cause_summary')))}</div>" if diag else ""}
              <details>
                <summary>Vision JSON, Metric States, Prompt &amp; Conditioning Details</summary>
                <pre>Metric States: {html.escape(json.dumps(val.get('metric_states'), indent=2))}</pre>
                <pre>Vision JSON: {html.escape(json.dumps(r.get('vision_json'), indent=2))}</pre>
                <pre>Reference Conditioning: {html.escape(json.dumps(r.get('reference_conditioning'), indent=2))}</pre>
                <pre>Final Prompt: {html.escape(str(r.get('final_prompt') or 'N/A'))}</pre>
              </details>
            </div>""")

        html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<title>Arangtik Real-Photo Verification Report ({snap['run_id']})</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background: #0B1020; color: #F1F5F9; margin: 0; padding: 24px; }}
  h1, h3 {{ margin: 0 0 8px 0; }}
  .summary {{ display: flex; flex-wrap: wrap; gap: 12px; margin: 16px 0 24px 0; }}
  .stat {{ background: #151D2E; border: 1px solid #29364A; border-radius: 10px; padding: 12px 18px; min-width: 140px; }}
  .card {{ background: #151D2E; border: 1px solid #29364A; border-radius: 12px; padding: 16px; margin-bottom: 18px; }}
  .card.fail {{ border-color: rgba(239,68,68,0.6); }}
  .card.pass {{ border-color: rgba(22,214,160,0.45); }}
  .card.warn {{ border-color: rgba(245,158,11,0.55); }}
  .card-head {{ display: flex; justify-content: space-between; align-items: flex-start; gap: 12px; margin-bottom: 12px; }}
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
  <h1>Arangtik Garment AI — Real-Photo Test Lab Report</h1>
  <p>Run ID: <code>{snap['run_id']}</code> | Snapshot: {snap['snapshot_timestamp']} | Backend v{sig['backend_version']} | Worker {sig['worker_version']} | Model: {sig['model_checkpoint']} | Dataset: {sig['dataset_version']} | Hash: <code>{sig['config_hash']}</code></p>
  <div class="summary">
    <div class="stat">Real Photos<br/><b>{s['total']}</b></div>
    <div class="stat">Real Pass<br/><b style="color:#16D6A0">{s['passed']}</b></div>
    <div class="stat">Needs Review<br/><b style="color:#FBBF24">{s['needs_review']}</b></div>
    <div class="stat">Real Failed<br/><b style="color:#F87171">{s['failed']}</b></div>
    <div class="stat">Missing Orig Input<br/><b style="color:#94A3B8">{s['missing_real_input']}</b></div>
    <div class="stat">Synthetic Excluded<br/><b style="color:#94A3B8">{s['synthetic_quarantined']}</b></div>
    <div class="stat">Manual Approved<br/><b style="color:#38BDF8">{s['manual_approved']}</b></div>
    <div class="stat">GPU Sec / Est. Cost<br/><b>{rs.get('gpu_seconds_used', 0)}s / ${rs.get('estimated_cost_usd', 0):.4f}</b></div>
  </div>
  {''.join(cards_html)}
</body>
</html>"""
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
