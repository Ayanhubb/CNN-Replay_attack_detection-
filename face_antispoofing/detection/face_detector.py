"""
Production face detector using OpenCV DNN (bundled with opencv-python).
Optionally uses MediaPipe Face Mesh for landmarks if available.
"""

import logging
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

from config.settings import Config

log = logging.getLogger(__name__)

# Try to import MediaPipe Face Mesh for landmarks (optional)
_MESH_AVAILABLE = False
_mp_face_mesh = None
try:
    import mediapipe as mp
    if hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh"):
        _mp_face_mesh = mp.solutions.face_mesh
        _MESH_AVAILABLE = True
        log.debug("MediaPipe Face Mesh available.")
except Exception:
    pass

if not _MESH_AVAILABLE:
    log.info("MediaPipe landmarks unavailable — using OpenCV-only detection.")


@dataclass
class FaceROI:
    """Detected face region with metadata."""
    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float
    face_id: int = 0
    landmarks: Optional[object] = None

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1

    @property
    def center(self) -> Tuple[int, int]:
        return ((self.x1 + self.x2) // 2, (self.y1 + self.y2) // 2)

    def crop(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        return frame[
            max(0, self.y1): min(h, self.y2),
            max(0, self.x1): min(w, self.x2),
        ]


class FaceDetector:
    """
    OpenCV Haar-cascade face detector (guaranteed to work everywhere)
    with optional MediaPipe Face Mesh for landmark-based liveness.
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self._next_id = 0
        self._prev_centers: List[Tuple[int, int]] = []

        # OpenCV ships this cascade XML inside its data folder
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_alt2.xml"
        self._cascade = cv2.CascadeClassifier(cascade_path)
        if self._cascade.empty():
            raise RuntimeError(f"Failed to load Haar cascade from {cascade_path}")
        log.info("Face detector: OpenCV Haar cascade loaded.")

        # Optional landmark model
        self._mesh = None
        if _MESH_AVAILABLE:
            try:
                self._mesh = _mp_face_mesh.FaceMesh(
                    static_image_mode=False,
                    max_num_faces=4,
                    refine_landmarks=True,
                    min_detection_confidence=cfg.face_det_confidence,
                    min_tracking_confidence=0.5,
                )
                log.info("MediaPipe Face Mesh enabled for landmarks.")
            except Exception as e:
                log.warning("Could not init Face Mesh: %s", e)

    def detect(self, frame: np.ndarray) -> List[FaceROI]:
        """Detect faces and return padded ROIs."""
        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)

        raw = self._cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(self.cfg.face_min_size, self.cfg.face_min_size),
            flags=cv2.CASCADE_SCALE_IMAGE,
        )

        # Get optional landmarks for the whole frame
        mesh_landmarks = []
        if self._mesh is not None:
            try:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mesh_result = self._mesh.process(rgb)
                if mesh_result.multi_face_landmarks:
                    mesh_landmarks = mesh_result.multi_face_landmarks
            except Exception:
                pass

        faces: List[FaceROI] = []
        for i, (x, y, bw, bh) in enumerate(raw):
            pad_x = int(bw * self.cfg.face_padding)
            pad_y = int(bh * self.cfg.face_padding)
            x1 = max(0, x - pad_x)
            y1 = max(0, y - pad_y)
            x2 = min(w, x + bw + pad_x)
            y2 = min(h, y + bh + pad_y)

            face_id = self._assign_id((x1 + x2) // 2, (y1 + y2) // 2)

            lm = mesh_landmarks[i] if i < len(mesh_landmarks) else None

            faces.append(FaceROI(
                x1=x1, y1=y1, x2=x2, y2=y2,
                confidence=1.0,
                face_id=face_id,
                landmarks=lm,
            ))

        return faces

    def _assign_id(self, cx: int, cy: int, max_dist: int = 80) -> int:
        """Simple nearest-centre tracker for stable IDs across frames."""
        for idx, (px, py) in enumerate(self._prev_centers):
            if abs(cx - px) + abs(cy - py) < max_dist:
                self._prev_centers[idx] = (cx, cy)
                return idx

        fid = self._next_id
        self._next_id += 1
        self._prev_centers.append((cx, cy))
        return fid

    def release(self):
        if self._mesh is not None:
            self._mesh.close()
