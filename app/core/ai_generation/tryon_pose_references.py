"""Project-authored pose studies and optional local landmark observations."""

from functools import lru_cache
import logging
from math import atan2, degrees, hypot, isfinite
import os
from pathlib import Path
import sys
from threading import Lock

import numpy as np
from PIL import Image, ImageDraw

from app.core.avatar.avatar_cropper import _detect_primary_face

logger = logging.getLogger(__name__)
_ROOT = Path(__file__).resolve().parents[3]
_MODEL = _ROOT / "models" / "tryon-pose" / "pose_landmarker_full.task"
_RUNTIME = _ROOT / ".cache" / "tryon-pose" / "runtime"
POSE_PROPS = {
    "chair": "plain chair",
    "stool": "plain stool",
    "bench": "plain bench",
    "block": "plain support block",
    "wall": "plain wall",
    "bag": "plain handheld bag",
}

# Original diagrams expressed as normalized image-plane points. No stock photos or identities.
# Left and right are the subject's anatomical sides.
JOINTS = {
    "nose": 0, "left_shoulder": 11, "right_shoulder": 12, "left_elbow": 13, "right_elbow": 14,
    "left_wrist": 15, "right_wrist": 16, "left_hip": 23, "right_hip": 24, "left_knee": 25,
    "right_knee": 26, "left_ankle": 27, "right_ankle": 28,
    "left_heel": 29, "right_heel": 30, "left_foot": 31, "right_foot": 32,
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
    name: {"id": name, "family": name, "cues": cues, "geometry": dict(zip(JOINTS, points))}
    for name, cues, points in _STUDIES
}

# Original figure studies. Each row specifies distinct upper- and lower-body geometry.
# Mirroring and an eased version preserve composition while changing the side and degree of emphasis.
_EDITORIAL_STUDIES = (
    ("standing", (.68,.42,.65,.56,.34,.42,.30,.56), (.56,.71,.38,.72,.57,.93,.35,.90),
     "Open vertical lines and quiet hands; leave the whole front available."),
    ("relaxed", (.67,.41,.61,.55,.34,.39,.41,.49), (.56,.70,.47,.70,.55,.92,.37,.87),
     "One shoulder settles as the free foot drifts back; keep the relaxed wrist away from key details."),
    ("walk", (.66,.41,.70,.53,.34,.37,.35,.49), (.59,.70,.44,.71,.64,.90,.47,.85),
     "Easy mid-step with counterbalanced arms and visible ground contact."),
    ("walk_cross", (.63,.38,.66,.52,.34,.42,.40,.53), (.50,.68,.42,.73,.39,.88,.43,.93),
     "Narrow crossover walk with independent shoulders and free fabric movement."),
    ("editorial", (.75,.37,.62,.43,.35,.43,.31,.57), (.63,.71,.36,.71,.69,.92,.34,.90),
     "One elbow opens the silhouette and the other arm falls low; strong diagonal without hiding the front."),
    ("executive", (.67,.41,.58,.47,.39,.42,.35,.54), (.57,.72,.44,.70,.56,.93,.39,.89),
     "Modest three-quarter turn with a poised arm and stable grounded feet."),
    ("traditional", (.70,.38,.62,.52,.29,.40,.39,.52), (.57,.70,.43,.72,.59,.93,.44,.92),
     "Open forearms frame textile details; preserve a naturally falling hem."),
    ("graceful", (.72,.39,.73,.53,.37,.40,.48,.49), (.58,.69,.48,.72,.62,.89,.45,.93),
     "Soft diagonal through the wrist and a lightly pointed free foot."),
    ("asymmetric", (.75,.37,.61,.46,.33,.38,.37,.55), (.60,.68,.44,.73,.72,.88,.43,.93),
     "Offset elbow and free leg define a clear asymmetrical silhouette."),
    ("quarter_turn", (.62,.42,.61,.54,.39,.41,.34,.53), (.60,.70,.42,.70,.64,.90,.41,.93),
     "Torso turns modestly while the head stays comfortably aligned with the neck."),
    ("over_shoulder", (.61,.38,.60,.51,.31,.39,.32,.52), (.58,.70,.38,.69,.61,.92,.34,.88),
     "Lateral shoulder line and easy head turn; adapt only as far as likeness allows."),
    ("paused_step", (.71,.41,.61,.50,.35,.42,.34,.55), (.57,.67,.44,.72,.63,.86,.42,.93),
     "Pause before a step with a released knee and an unblocked garment front."),
    ("broad_stance", (.69,.42,.65,.55,.33,.41,.36,.56), (.65,.69,.36,.69,.72,.92,.28,.92),
     "A grounded wider stance with room around cuffs, sleeves, and drape."),
)
_BASE_STUDY = POSE_REFERENCES["open_stance"]["geometry"]
_LIMBS = ("left_elbow", "left_wrist", "right_elbow", "right_wrist",
          "left_knee", "left_ankle", "right_knee", "right_ankle")
for family, arms, legs, description in _EDITORIAL_STUDIES:
    for ease in (False, True):
        geometry = dict(_BASE_STUDY)
        for index, joint in enumerate(_LIMBS):
            x, y = (arms + legs)[2 * index:2 * index + 2]
            if ease:
                bx, by = _BASE_STUDY[joint]
                x, y = .72 * x + .28 * bx, .72 * y + .28 * by
            geometry[joint] = (round(x, 3), round(y, 3))
        for mirror in (False, True):
            side = "reverse" if mirror else "original"
            study_id = f"{family}_{'eased' if ease else 'defined'}_{side}"
            joints = {
                name.replace("left_", "right_") if name.startswith("left_") else name.replace("right_", "left_"):
                    (round(1 - x, 3), y)
                for name, (x, y) in geometry.items()
            } if mirror else geometry
            POSE_REFERENCES[study_id] = {
                "id": study_id, "family": family, "geometry": joints,
                "cues": description + (" Use a gentler gesture." if ease else "") +
                (" Reverse the supporting side and arm relationship." if mirror else ""),
            }


def retrieve_pose_studies(style: str, source: dict, full_frame: bool, history: tuple[str, ...]) -> list[dict]:
    """Shortlist diverse studies; the visual director checks face, garment and pose compatibility."""
    intent = set(style.lower().replace("_", " ").split())
    families = {}
    for study in POSE_REFERENCES.values():
        joints = study["geometry"]
        if full_frame and not {"left_ankle", "right_ankle"} <= joints.keys():
            continue
        distance = pose_distance(joints, source)
        score = (study["id"] not in history, len(intent & set(study["family"].split("_"))),
                 -min(distance if distance is not None else .45, .75))
        family = study["family"]
        if family not in families or score > families[family][0]:
            families[family] = (score, study)
    return [study for _, study in sorted(families.values(), key=lambda pair: pair[0], reverse=True)[:11]]


POSE_LINKS = (
    ("left_shoulder", "right_shoulder"), ("left_hip", "right_hip"),
    *((f"{side}_{a}", f"{side}_{b}") for side in ("left", "right") for a, b in (
        ("shoulder", "elbow"), ("elbow", "wrist"), ("shoulder", "hip"), ("hip", "knee"), ("knee", "ankle"),
        ("ankle", "heel"), ("heel", "foot"),
    )),
)


def neutral_pose_map(joints: dict, size: tuple[int, int], reference_size: tuple[int, int] = (3, 4)) -> Image.Image:
    if len(joints) < 8 or not all(name in joints for name in ("nose", "left_shoulder", "right_shoulder",
                                                             "left_hip", "right_hip")):
        raise ValueError("A visual pose benchmark requires measured or authored torso and limb landmarks.")
    frame = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(frame)
    scale = min(size[0] / reference_size[0], size[1] / reference_size[1])
    width_ref, height_ref = (dimension * scale for dimension in reference_size)
    offset_x, offset_y = (size[0] - width_ref) / 2, (size[1] - height_ref) / 2
    pixel = {key: (round(offset_x + x * (width_ref - 1)), round(offset_y + y * (height_ref - 1)))
             for key, (x, y) in joints.items()}
    width = max(2, round(size[0] / 140))
    for start, end in POSE_LINKS:
        if start in pixel and end in pixel:
            draw.line([pixel[start], pixel[end]], fill="#202020", width=width)
    for key, (x, y) in pixel.items():
        if key == "nose":
            radius = max(width, round(size[0] * .025))
            draw.ellipse((x-radius, y-radius, x+radius, y+radius), outline="#202020", width=width)
        elif key in JOINTS and not key.endswith(("foot", "heel")):
            draw.ellipse((x-width, y-width, x+width, y+width), fill="#202020")
    return frame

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
    eye_midpoint = (left[0] + right[0]) / 2
    return {"source": "yunet", "eye_line_roll_degrees": round(degrees(atan2(dy, dx)), 1),
            "face_width_fraction": round(float(face[2]) / 320, 3),
            "nose_offset_eye_spans": round(float((face[8] - eye_midpoint) * image.width / (320 * hypot(dx, dy))), 3)}


_pose_lock = Lock()


@lru_cache(maxsize=1)
def _pose_landmarker(model_path: str):
    if _RUNTIME.is_dir() and str(_RUNTIME) not in sys.path:
        sys.path.append(str(_RUNTIME))
    import mediapipe as mp

    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=model_path),
    )
    return mp.tasks.vision.PoseLandmarker.create_from_options(options)


def local_pose_analysis(image: Image.Image) -> dict:
    """Return measured geometry and mark unobserved or unavailable evidence explicitly."""
    model_path = Path(os.getenv("TRYON_POSE_LANDMARKER_MODEL") or _MODEL)
    if not model_path.is_file():
        return {"status": "model_unavailable", "landmarks": {}, "measurements": {}}
    try:
        landmarker = _pose_landmarker(str(model_path.resolve()))
        import mediapipe as mp

        sample = image.convert("RGB")
        sample.thumbnail((768, 768))
        frame = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.asarray(sample))
        with _pose_lock:
            result = landmarker.detect(frame)
        poses = result.pose_landmarks
        if poses:
            joints = {
                name: (round(float(poses[0][index].x), 4), round(float(poses[0][index].y), 4))
                for name, index in JOINTS.items()
                if poses[0][index].visibility >= .65
                and all(isfinite(value) and 0 <= value <= 1 for value in (poses[0][index].x, poses[0][index].y))
            }
            depth = result.pose_world_landmarks[0] if result.pose_world_landmarks else None
            return {"status": "measured" if joints else "no_visible_landmarks", "landmarks": joints,
                    "measurements": _measure_pose(joints, image.size, depth)}
    except (ImportError, AttributeError, OSError, RuntimeError, ValueError) as exc:
        logger.warning("Try-On pose measurement unavailable: %s", type(exc).__name__)
        return {"status": "runtime_unavailable", "landmarks": {}, "measurements": {}}
    return {"status": "no_detected_pose", "landmarks": {}, "measurements": {}}


def local_pose_geometry(image: Image.Image) -> dict:
    return local_pose_analysis(image)["landmarks"]


def legs_crossed(joints: dict) -> bool | None:
    """Compare the horizontal order of hips and ankles when both pairs are distinct."""
    if not {"left_hip", "right_hip", "left_ankle", "right_ankle"} <= joints.keys():
        return None
    hips = joints["left_hip"][0] - joints["right_hip"][0]
    ankles = joints["left_ankle"][0] - joints["right_ankle"][0]
    if min(abs(hips), abs(ankles)) < .035:
        return None
    return hips * ankles < 0


def waist_hand_pose(joints: dict) -> str | None:
    """Recognize the distinct silhouettes of hands together at the waist and arms down."""
    anchors = ("left_shoulder", "right_shoulder", "left_hip", "right_hip", "left_wrist", "right_wrist")
    if not all(key in joints for key in anchors):
        return None
    ls, rs, lh, rh, lw, rw = (joints[key] for key in anchors)
    shoulder_width = abs(ls[0] - rs[0])
    shoulder_y = (ls[1] + rs[1]) / 2
    hip_y = (lh[1] + rh[1]) / 2
    torso_height = hip_y - shoulder_y
    if shoulder_width < .07 or torso_height < .08:
        return None
    separation = abs(lw[0] - rw[0]) / shoulder_width
    low, high = sorted((lw[1], rw[1]))
    center = (lh[0] + rh[0]) / 2
    if (
        separation <= .78 and abs((lw[0] + rw[0]) / 2 - center) <= .30 * shoulder_width
        and low >= shoulder_y + .62 * torso_height and high <= hip_y + .20 * torso_height
    ):
        return "hands_together_at_waist"
    if separation >= .85 and min(lw[0], rw[0]) < center < max(lw[0], rw[0]) and low >= hip_y + .22 * torso_height:
        return "arms_down_at_sides"
    return None


def waist_pose_detail(image: Image.Image, joints: dict) -> Image.Image:
    """Show the arms and hand contact at the waist without distant framing."""
    names = ("left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist")
    x, y = zip(*(joints[name] for name in names if name in joints))
    padding = (max(y) - min(y)) * .22
    return image.crop((
        max(0, round((min(x) - padding) * image.width)),
        max(0, round((min(y) - padding) * image.height)),
        min(image.width, round((max(x) + padding) * image.width)),
        min(image.height, round((max(y) + padding) * image.height)),
    ))


def _measure_pose(joints: dict, size: tuple[int, int], depth) -> dict:
    points = {key: np.asarray(value) * size for key, value in joints.items()}
    measurements = {}
    for part in ("shoulder", "hip"):
        left, right = f"left_{part}", f"right_{part}"
        if left in points and right in points:
            first, last = sorted((points[left], points[right]), key=lambda point: point[0])
            dx, dy = last - first
            measurements[f"{part}_line_degrees"] = round(degrees(atan2(dy, dx)), 1)
    if depth is not None and {"left_shoulder", "right_shoulder"} <= joints.keys():
        left, right = depth[JOINTS["left_shoulder"]], depth[JOINTS["right_shoulder"]]
        measurements["shoulder_depth_yaw_proxy_degrees"] = round(degrees(atan2(left.z-right.z, abs(left.x-right.x))), 1)
    for side in ("left", "right"):
        for start, middle, end in (("shoulder", "elbow", "wrist"), ("hip", "knee", "ankle")):
            keys = [f"{side}_{joint}" for joint in (start, middle, end)]
            if all(key in points for key in keys):
                a, b, c = [points[key] for key in keys]
                denominator = np.linalg.norm(a - b) * np.linalg.norm(c - b)
                if denominator > 2:
                    measurements[f"{side}_{middle}_angle_degrees"] = round(float(np.degrees(
                        np.arccos(np.clip(np.dot(a - b, c - b) / denominator, -1, 1))
                    )), 1)
    if {"left_hip", "right_hip", "left_ankle", "right_ankle"} <= points.keys():
        hip_x = (points["left_hip"][0] + points["right_hip"][0]) / 2
        left_x, right_x = points["left_ankle"][0], points["right_ankle"][0]
        if abs(right_x - left_x) > .04 * size[0]:
            measurements["pelvis_to_ankle_span"] = round(float((hip_x - left_x) / (right_x - left_x)), 2)
    ground_points = [point[1] for key, point in joints.items() if key.endswith(("foot", "heel"))]
    if ground_points:
        measurements["margin_below_lowest_visible_foot"] = round(1 - max(ground_points), 3)
    return measurements


def pose_distance(expected: dict, observed: dict, *, expected_size=(1, 1), observed_size=(1, 1)) -> float | None:
    """Compare common joints after translation and torso-scale normalization."""
    anchors = ("left_shoulder", "right_shoulder", "left_hip", "right_hip")
    names = sorted(expected.keys() & observed.keys())
    if len(names) < 6 or not all(name in names for name in anchors):
        return None
    normalized = []
    for geometry, size in ((expected, expected_size), (observed, observed_size)):
        aspect = np.array((size[0] / size[1], 1))
        shoulder = np.mean([geometry[name] for name in anchors[:2]], axis=0) * aspect
        hip = np.mean([geometry[name] for name in anchors[2:]], axis=0) * aspect
        scale = np.linalg.norm(shoulder - hip)
        if scale < .03:
            return None
        normalized.append((np.array([geometry[name] for name in names]) * aspect - hip) / scale)
    return round(float(np.mean(np.linalg.norm(normalized[0] - normalized[1], axis=1))), 3)
