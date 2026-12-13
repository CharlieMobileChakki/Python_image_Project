"""Project-authored pose studies and optional local landmark observations."""

from functools import lru_cache
import logging
from math import atan2, degrees, hypot, isfinite
import os
from pathlib import Path
from threading import Lock

import numpy as np
from PIL import Image

from app.core.avatar.avatar_cropper import _detect_primary_face

logger = logging.getLogger(__name__)

# Original diagrams expressed as normalized image-plane points. No stock photos or identities.
# Left and right are the subject's anatomical sides.
JOINTS = {
    "nose": 0, "left_shoulder": 11, "right_shoulder": 12, "left_elbow": 13, "right_elbow": 14,
    "left_wrist": 15, "right_wrist": 16, "left_hip": 23, "right_hip": 24, "left_knee": 25,
    "right_knee": 26, "left_ankle": 27, "right_ankle": 28,
}

_STUDIES = (
    ("open_stance", "Direct gaze, shoulders near square, hips softly offset; one weight-bearing leg, free knee "
     "released; both wrists below the waist. Full or three-quarter framing, clear front, room for long draping.",
     ((.51,.12),(.63,.25),(.37,.25),(.67,.42),(.33,.42),(.68,.56),(.32,.56),(.59,.51),(.42,.50),
      (.57,.70),(.39,.71),(.55,.91),(.37,.87))),
    ("torso_turn", "Head can meet camera without twisting; shoulders and hips turn modestly, near elbow relaxed "
     "and far arm low; feet staggered. Shows a side seam and front closures; keep drapes unobstructed.",
     ((.49,.12),(.60,.27),(.40,.23),(.64,.40),(.36,.40),(.61,.53),(.35,.54),(.59,.51),(.43,.49),
      (.58,.72),(.39,.71),(.61,.91),(.39,.87))),
    ("soft_diagonal", "Gaze just off camera with a gentle head tilt, one shoulder low and hips balanced; asymmetric "
     "arms outside garment details; stable spread of feet. Full length for hem and footwear where relevant.",
     ((.48,.12),(.63,.24),(.37,.28),(.68,.40),(.34,.43),(.65,.53),(.31,.56),(.62,.50),(.43,.52),
      (.63,.70),(.39,.70),(.66,.91),(.34,.91))),
    ("compact_portrait", "Close portrait, face readable over an easy shoulder angle; elbows fall outside the "
     "front panel, hands low. Upper-garment focus; lower hem and shoes may lie outside the composition.",
     ((.52,.20),(.73,.40),(.28,.38),(.80,.67),(.23,.65),(.79,.88),(.24,.87),(.66,.94),(.35,.94))),
    ("easy_step", "Small walking transition with level head and opposing shoulder/hip shifts; soft swing of arms "
     "and separated feet. Use only when the silhouette and fabric permit movement; keep entire hem and feet in view.",
     ((.50,.12),(.61,.26),(.37,.24),(.64,.42),(.33,.39),(.67,.54),(.35,.51),(.59,.49),(.41,.52),
      (.53,.70),(.44,.68),(.47,.91),(.42,.84))),
    ("drape_display", "Steady base, head gently follows an open shoulder line; one forearm moves away from the waist "
     "to leave decorative panels exposed. Full-length frame for fabric fall; footwear can remain concealed.",
     ((.50,.13),(.62,.26),(.39,.24),(.71,.40),(.35,.42),(.74,.49),(.36,.55),(.60,.51),(.43,.50),
      (.59,.71),(.42,.72),(.58,.91),(.40,.91))),
)
POSE_REFERENCES = {
    name: {"id": name, "cues": cues, "geometry": dict(zip(JOINTS, points))}
    for name, cues, points in _STUDIES
}


def local_head_geometry(image: Image.Image) -> dict:
    """Report image-plane roll and a qualitative perspective cue, not calibrated yaw."""
    face = _detect_primary_face(image)
    if face is None:
        return {}
    left, right = sorted((tuple(face[4:6]), tuple(face[6:8])))
    dx = (right[0] - left[0]) * image.width / 320
    dy = (right[1] - left[1]) * image.height / 320
    if hypot(dx, dy) < 4:
        return {}
    return {"source": "yunet", "eye_line_roll_degrees": round(degrees(atan2(dy, dx)), 1)}


_pose_lock = Lock()


@lru_cache(maxsize=1)
def _pose_landmarker(model_path: str):
    import mediapipe as mp

    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=model_path),
    )
    return mp.tasks.vision.PoseLandmarker.create_from_options(options)


def local_pose_geometry(image: Image.Image) -> dict:
    """Return only sufficiently visible 2D landmarks if a local MediaPipe task is configured."""
    model_path = os.getenv("TRYON_POSE_LANDMARKER_MODEL", "").strip()
    if not model_path or not Path(model_path).is_file():
        return {}
    try:
        import mediapipe as mp

        sample = image.convert("RGB")
        sample.thumbnail((768, 768))
        frame = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.asarray(sample))
        with _pose_lock:
            poses = _pose_landmarker(model_path).detect(frame).pose_landmarks
        if poses:
            return {
                name: (round(poses[0][index].x, 4), round(poses[0][index].y, 4))
                for name, index in JOINTS.items()
                if poses[0][index].visibility >= .65
                and all(isfinite(value) and 0 <= value <= 1 for value in (poses[0][index].x, poses[0][index].y))
            }
    except (ImportError, AttributeError, OSError, RuntimeError, ValueError) as exc:
        logger.debug("Optional Try-On pose measurement unavailable: %s", type(exc).__name__)
    return {}


def pose_distance(expected: dict, observed: dict) -> float | None:
    """Compare common joints after translation and torso-scale normalization."""
    anchors = ("left_shoulder", "right_shoulder", "left_hip", "right_hip")
    names = sorted(expected.keys() & observed.keys())
    if len(names) < 6 or not all(name in names for name in anchors):
        return None
    normalized = []
    for geometry in (expected, observed):
        shoulder = np.mean([geometry[name] for name in anchors[:2]], axis=0)
        hip = np.mean([geometry[name] for name in anchors[2:]], axis=0)
        scale = np.linalg.norm(shoulder - hip)
        if scale < .03:
            return None
        normalized.append((np.array([geometry[name] for name in names]) - hip) / scale)
    return round(float(np.mean(np.linalg.norm(normalized[0] - normalized[1], axis=1))), 3)
