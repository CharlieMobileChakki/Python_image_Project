"""Face alignment for local, source-pixel preservation on compatible poses."""
from math import atan2, hypot

import cv2
import numpy as np
from PIL import Image

from app.core.avatar.avatar_cropper import _detect_primary_face


def _face_landmarks(image: Image.Image) -> np.ndarray | None:
    face = _detect_primary_face(image)
    if face is None:
        return None
    points = np.asarray(face[4:14], dtype=np.float32).reshape(5, 2)
    points *= [image.width / 320, image.height / 320]
    eyes = points[:2][points[:2, 0].argsort()]
    mouth = points[3:][points[3:, 0].argsort()]
    return np.vstack((eyes, points[2], mouth))


def protect_source_face(source: Image.Image, candidate: Image.Image) -> Image.Image | None:
    """Keep original facial pixels when a rigid alignment fits the candidate's head angle."""
    original = _face_landmarks(source)
    target = _face_landmarks(candidate)
    if original is None or target is None or not (np.isfinite(original).all() and np.isfinite(target).all()):
        return None

    def geometry(points: np.ndarray) -> tuple[float, float, float]:
        eyes = points[1] - points[0]
        length = hypot(*eyes)
        yaw = float(np.dot(points[2] - points[:2].mean(axis=0), eyes)) / max(length * length, 1)
        return length, atan2(eyes[1], eyes[0]), yaw

    source_span, source_roll, source_yaw = geometry(original)
    target_span, target_roll, target_yaw = geometry(target)
    if (min(source_span, target_span) < 28 or not 0.5 <= target_span / source_span <= 2.4
            or abs(source_roll - target_roll) > 0.18 or abs(source_yaw - target_yaw) > 0.13
            or max(abs(source_yaw), abs(target_yaw)) > 0.23):
        return None

    transform, _ = cv2.estimateAffinePartial2D(original, target, method=cv2.LMEDS)
    if transform is None:
        return None
    projected = cv2.transform(original[None], transform)[0]
    if np.linalg.norm(projected - target, axis=1).max() > target_span * 0.14:
        return None

    eyes_center = target[:2].mean(axis=0)
    mouth_center = target[3:].mean(axis=0)
    center = eyes_center + (mouth_center - eyes_center) * 0.53
    radius_x, radius_y = target_span * 0.93, target_span * 1.14
    x1, y1 = np.floor(center - [radius_x * 1.24, radius_y * 1.24]).astype(int)
    x2, y2 = np.ceil(center + [radius_x * 1.24, radius_y * 1.24]).astype(int)
    if x1 < 0 or y1 < 0 or x2 > candidate.width or y2 > candidate.height:
        return None

    crop_transform = transform.copy()
    crop_transform[:, 2] -= [x1, y1]
    dimensions = (x2 - x1, y2 - y1)
    pixels = cv2.warpAffine(np.asarray(source), crop_transform, dimensions, flags=cv2.INTER_LINEAR)
    yy, xx = np.mgrid[y1:y2, x1:x2]
    dx, dy = xx - center[0], yy - center[1]
    cos, sin = np.cos(target_roll), np.sin(target_roll)
    vertical = -dx * sin + dy * cos
    lower_radius = min(radius_y, hypot(*(mouth_center - center)) + target_span * 0.36)
    distance = np.hypot((dx * cos + dy * sin) / radius_x, vertical / np.where(vertical > 0, lower_radius, radius_y))
    # Keep central facial features intact and blend only near the cutout edge.
    weight = np.clip((1 - distance) / 0.31, 0, 1)
    alpha = ((1 - np.cos(np.pi * weight)) / 2)[..., None]
    original_corners = cv2.transform(
        np.array([[(x1, y1), (x1, y2), (x2, y1), (x2, y2)]], dtype=np.float32),
        cv2.invertAffineTransform(transform),
    )[0]
    if ((original_corners < 0).any() or (original_corners > [source.width - 1, source.height - 1]).any()):
        return None
    patch = np.asarray(candidate.crop((x1, y1, x2, y2)))
    result = candidate.copy()
    result.paste(Image.fromarray(np.round(pixels * alpha + patch * (1 - alpha)).astype(np.uint8)), (x1, y1))
    return result
