"""Pipeline configuration and paths."""
from __future__ import annotations

from pathlib import Path

CLOTH_CANVAS_SIZE = (2048, 2048)
CLOTH_RESOLUTION = "2048x2048"
CLOTH_GENERATION_SIZE = (1024, 1024)

_REPO_ROOT = Path(__file__).resolve().parents[3]
OUTPUT_DIR = _REPO_ROOT / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

