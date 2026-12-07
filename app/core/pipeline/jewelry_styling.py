"""Source-aware art direction and mount registration for Jewelry Studio."""

import json
import os
import re
import sqlite3
from contextlib import closing
from pathlib import Path

import cv2
import httpx
import numpy as np
from PIL import Image, ImageDraw

from app.core.ai_generation.prompt_generator import _jewelry_vision


STAND_HISTORY_PATH = Path(os.getenv("JEWELRY_STAND_HISTORY_PATH") or (
    Path(__file__).resolve().parents[3] / ".cache" / "jewelry-stand-history.sqlite3"
))


def _style_keys(style: dict) -> tuple[str, str]:
    structure = re.sub(r"[^a-z0-9]+", " ", style["structure"].lower()).strip()
    colors = []
    for key in ("primary_color", "accent_color"):
        value = style[key]
        if not re.fullmatch(r"#[a-f0-9]{6}", value.lower()):
            raise ValueError("Invalid stand color")
        rgb = [int(value[index:index + 2], 16) for index in (1, 3, 5)]
        colors.append("".join(str(channel // 32) for channel in rgb))
    if not structure or len(set(colors)) != 2:
        raise ValueError("Missing distinctive stand structure or colors")
    return structure, "/".join(sorted(colors))


def choose_jewelry_stand(
    reference: Image.Image, product: dict, history_path: Path, mount_count: int = 0,
) -> dict:
    """Commission a new structure and palette, reserving both against other jobs."""
    history_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(history_path)) as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS jewelry_stands (
                id INTEGER PRIMARY KEY,
                structure_key TEXT NOT NULL UNIQUE,
                palette_key TEXT NOT NULL UNIQUE,
                style_json TEXT NOT NULL
            )
        """)
        for _ in range(4):
            recent = connection.execute(
                "SELECT style_json FROM jewelry_stands ORDER BY id DESC LIMIT 20"
            ).fetchall()
            try:
                style = _jewelry_vision(
                    "Art direct a premium catalog photograph for the source jewelry. Invent a new, stable, "
                    "physically feasible stand silhouette and choose materials, a primary color and a contrasting "
                    "accent color that flatter the visible metal, stones and silhouette. The jewelry will remain "
                    "the same. Use visual variety in the architecture, support points and base profile. If the "
                    "source already shows a stand, design one with visibly different geometry and finish. Do not "
                    "reuse the structure or color pairing of any excluded display, even under a different name. "
                    "Return JSON fields: name (short title), structure (short plain name of the actual support "
                    "geometry, without adjectives for color or material), construction (visual description of "
                    "the new geometry, shape and supports), materials (visible surface finishes), primary_color "
                    "and accent_color (six-digit hex), backdrop (studio setting and lighting). Keep the display "
                    "subordinate to the product and avoid fluorescence, gem-shaped display parts, and ornaments. "
                    "For a hanging display also include mount_points, exactly one [x,y] coordinate per visible "
                    "hanging piece on a 0 to 100 grid, x across and y down. Keep x between 23 and 77, y between "
                    "23 and 40, and side-to-side separation at least 24. Choose mount positions that suit the "
                    "new structure. When two pieces hang, the stand needs two support points in total.",
                    f"Product: {product.get('recognized_label') or product['category']}. "
                    f"Visible hanging pieces for the empty stand: {mount_count}. "
                    f"Styling preferences: {product.get('display_preferences') or 'Use your own art direction'}. "
                    f"Excluded designs, from most recent: {[json.loads(row[0]) for row in recent]}.",
                    reference,
                )
                fields = ("name", "structure", "construction", "materials", "primary_color", "accent_color", "backdrop")
                if not all(isinstance(style.get(field), str) and style[field].strip() for field in fields):
                    continue
                selected = {field: style[field].strip()[:420] for field in fields}
                if mount_count:
                    selected["mount_points"] = _mount_positions(style.get("mount_points"), mount_count)
                style = selected
                keys = _style_keys(selected)
            except (httpx.HTTPError, RuntimeError, KeyError, IndexError, TypeError) as exc:
                raise RuntimeError("Jewelry stand design is temporarily unavailable. Please retry.") from exc
            except ValueError:
                continue
            saved = connection.execute(
                "INSERT OR IGNORE INTO jewelry_stands (structure_key, palette_key, style_json) VALUES (?, ?, ?)",
                (*keys, json.dumps(style)),
            )
            connection.commit()
            if saved.rowcount:
                return style
    raise RuntimeError("Could not reserve a distinct jewelry stand and palette. Please retry.")


def describe_jewelry_stand(style: dict) -> str:
    return (
        f"Display named {style['name']}. Structure: {style['construction']}. Materials: {style['materials']}. "
        f"Stand colors: primary {style['primary_color']}, accent {style['accent_color']}. "
        f"Studio backdrop and lighting: {style['backdrop']}."
    )


def _mount_positions(value, count: int) -> list[tuple[int, int]]:
    if not isinstance(value, list) or len(value) != count or any(
        not isinstance(point, list) or len(point) != 2 or any(type(axis) is not int for axis in point)
        or not (23 <= point[0] <= 77 and 23 <= point[1] <= 40) for point in value
    ):
        raise ValueError("Invalid earring mount positions")
    positions = sorted(tuple(point) for point in value)
    if count == 2 and positions[1][0] - positions[0][0] < 24:
        raise ValueError("Insufficient spacing between earring mounts")
    return positions


def earring_stand_guide(mount_points: list[tuple[int, int]]) -> tuple[Image.Image, list[tuple[float, float]]]:
    positions = [(x / 100, y / 100) for x, y in mount_points]
    guide = Image.new("RGB", (512, 512), "white")
    draw = ImageDraw.Draw(guide)
    for x, y in positions:
        center_x, center_y = round(x * guide.width), round(y * guide.height)
        draw.ellipse((center_x - 6, center_y - 6, center_x + 6, center_y + 6), fill="#ff00bb")
    return guide, positions


def remove_earring_mount_marks(
    scene: Image.Image, positions: list[tuple[float, float]],
) -> tuple[Image.Image, list[tuple[int, int]]]:
    rgb = np.array(scene.convert("RGB"))
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, (144, 141, 151), (177, 255, 255))
    _, _, stats, centers = cv2.connectedComponentsWithStats(mask)
    candidates = {
        i for i, (_, _, width, height, area) in enumerate(stats[1:], start=1)
        if 18 <= area <= scene.width * scene.height * 0.004 and 0.45 <= width / height <= 2.2
    }
    mounts = []
    for x, y in positions:
        expected = np.array((x * scene.width, y * scene.height))
        index = min(candidates, key=lambda i: np.linalg.norm(centers[i] - expected), default=None)
        if index is None or np.linalg.norm(centers[index] - expected) > scene.width * 0.14:
            raise RuntimeError("The generated jewelry stand has no clear mounting points. Please retry.")
        candidates.remove(index)
        mounts.append(tuple(round(value) for value in centers[index]))
    if len(mounts) == 2 and mounts[1][0] - mounts[0][0] < scene.width * 0.2:
        raise RuntimeError("The generated stand has insufficient space for both earrings. Please retry.")
    erase = cv2.dilate(mask, np.ones((9, 9), np.uint8))
    return Image.fromarray(cv2.inpaint(rgb, erase, 5, cv2.INPAINT_TELEA)), mounts
