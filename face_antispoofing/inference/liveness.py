"""
Liveness analysis: blink detection, head-movement tracking,
texture-sharpness scoring — tracked per face ID.
"""

import math
import logging
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from config.settings import Config
from detection.face_detector import FaceROI

log = logging.getLogger(__name__)

_LEFT_EYE = [362, 385, 387, 263, 373, 380]
_RIGHT_EYE = [33, 160, 158, 133, 153, 144]


@dataclass
class LivenessReport:
    blink_detected: bool = False
    total_blinks: int = 0
    head_moving: bool = False
    texture_score: float = 0.0
    is_likely_live: bool = True
    detail: str = ""


@dataclass
class _FaceLivenessState:
    ear_history: deque = field(default_factory=lambda: deque(maxlen=30))
    nose_history: deque = field(default_factory=lambda: deque(maxlen=20))
    blink_counter: int = 0
    consecutive_closed: int = 0


class LivenessAnalyzer:
    """Per-face liveness checks using optional MediaPipe landmarks."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self._faces: Dict[int, _FaceLivenessState] = {}

    def analyze(self, frame: np.ndarray, face: FaceROI) -> LivenessReport:
        if not self.cfg.enable_liveness:
            return LivenessReport(is_likely_live=True, detail="disabled")

        state = self._get_state(face.face_id)
        report = LivenessReport()

        crop = face.crop(frame)
        if crop.size > 0:
            report.texture_score = self._texture_sharpness(crop)

        if face.landmarks is not None and hasattr(face.landmarks, "landmark"):
            h, w = frame.shape[:2]
            lm = face.landmarks.landmark

            ear = self._compute_ear(lm, w, h)
            state.ear_history.append(ear)

            if ear < self.cfg.blink_ear_threshold:
                state.consecutive_closed += 1
            else:
                if state.consecutive_closed >= self.cfg.blink_consecutive_frames:
                    state.blink_counter += 1
                    report.blink_detected = True
                state.consecutive_closed = 0

            report.total_blinks = state.blink_counter

            nose_tip = lm[1]
            nx, ny = int(nose_tip.x * w), int(nose_tip.y * h)
            state.nose_history.append((nx, ny))
            report.head_moving = self._check_head_movement(state)

        flags = []
        if report.texture_score < self.cfg.texture_laplacian_threshold:
            flags.append("low_texture")
        if len(state.ear_history) > 20 and state.blink_counter == 0:
            flags.append("no_blinks")

        report.is_likely_live = len(flags) == 0
        report.detail = ", ".join(flags) if flags else "pass"
        return report

    def reset(self):
        self._faces.clear()

    def reset_face(self, face_id: int):
        self._faces.pop(face_id, None)

    def _get_state(self, face_id: int) -> _FaceLivenessState:
        if face_id not in self._faces:
            self._faces[face_id] = _FaceLivenessState()
        return self._faces[face_id]

    @staticmethod
    def _eye_aspect_ratio(pts) -> float:
        v1 = math.dist(pts[1], pts[5])
        v2 = math.dist(pts[2], pts[4])
        h = math.dist(pts[0], pts[3])
        return (v1 + v2) / (2.0 * h + 1e-6)

    def _compute_ear(self, lm, w: int, h: int) -> float:
        def _pts(indices):
            return [(int(lm[i].x * w), int(lm[i].y * h)) for i in indices]
        left_ear = self._eye_aspect_ratio(_pts(_LEFT_EYE))
        right_ear = self._eye_aspect_ratio(_pts(_RIGHT_EYE))
        return (left_ear + right_ear) / 2.0

    def _check_head_movement(self, state: _FaceLivenessState) -> bool:
        if len(state.nose_history) < 5:
            return False
        recent = list(state.nose_history)[-5:]
        dx = abs(recent[-1][0] - recent[0][0])
        dy = abs(recent[-1][1] - recent[0][1])
        return (dx + dy) > self.cfg.head_movement_threshold

    @staticmethod
    def _texture_sharpness(crop: np.ndarray) -> float:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        return cv2.Laplacian(gray, cv2.CV_64F).var()
