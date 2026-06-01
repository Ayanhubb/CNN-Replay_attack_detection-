"""
HUD overlay renderer: bounding boxes and labels (no percentages).
"""

import cv2
import numpy as np

from detection.face_detector import FaceROI
from inference.predictor import PredictionResult

_COLORS = {
    "REAL": (0, 200, 0),
    "FAKE": (0, 0, 230),
    "UNCERTAIN": (0, 180, 255),
}

_BG_ALPHA = 0.6


def _put_text_bg(img, text, org, scale, color, thickness=1):
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    x, y = org
    cv2.rectangle(img, (x, y - th - 6), (x + tw + 4, y + baseline + 2), (0, 0, 0), -1)
    cv2.putText(img, text, (x + 2, y - 2), font, scale, color, thickness, cv2.LINE_AA)


def draw_face(
    frame: np.ndarray,
    face: FaceROI,
    pred: PredictionResult,
    thickness: int = 2,
    font_scale: float = 0.7,
):
    """Draw bbox and REAL / FAKE only (no %)."""
    color = _COLORS.get(pred.label, (200, 200, 200))
    cv2.rectangle(frame, (face.x1, face.y1), (face.x2, face.y2), color, thickness)
    _put_text_bg(frame, pred.label, (face.x1, face.y1 - 4), font_scale, color, 2)


def draw_overlay(frame: np.ndarray, fps: float, device_str: str,
                 face_count: int = 0, extra: str = ""):
    h, w = frame.shape[:2]
    panel_lines = [
        f"FPS: {fps:.1f}",
        f"Device: {device_str}",
        f"Faces: {face_count}",
    ]
    if extra:
        panel_lines.append(extra)

    panel_h = 22 * len(panel_lines) + 10
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (220, panel_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, _BG_ALPHA, frame, 1 - _BG_ALPHA, 0, frame)

    for i, line in enumerate(panel_lines):
        cv2.putText(frame, line, (8, 20 + i * 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

    cv2.putText(frame, "Q:Quit  S:Screenshot  R:Reset", (8, h - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 160, 160), 1, cv2.LINE_AA)
