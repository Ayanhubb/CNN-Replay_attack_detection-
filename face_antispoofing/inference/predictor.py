"""
Anti-spoof prediction with temporal smoothing and confidence averaging.
"""

import time
import logging
from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional

import cv2
import numpy as np
import torch
import torchvision.transforms as T

from config.settings import Config
from detection.face_detector import FaceROI

log = logging.getLogger(__name__)


@dataclass
class PredictionResult:
    label: str
    confidence: float  # 0–100
    raw_probs: Dict[str, float]
    latency_ms: float
    is_stable: bool  # True after smoothing window is full
    detail: str = ""  # fusion / status hint for UI
    avg_real: float = 0.5  # smoothed P(REAL), for fusion
    avg_fake: float = 0.5  # smoothed P(FAKE), for fusion


class _FaceTracker:
    """Per-face rolling prediction buffer for temporal smoothing."""

    def __init__(self, window: int):
        self.probs: deque = deque(maxlen=window)
        self.last_seen: float = time.time()

    def push(self, prob_real: float):
        self.probs.append(prob_real)
        self.last_seen = time.time()

    @property
    def avg_real(self) -> float:
        return float(np.mean(self.probs)) if self.probs else 0.5

    @property
    def is_full(self) -> bool:
        return len(self.probs) == self.probs.maxlen


class AntiSpoofPredictor:
    """Runs the CNN model on full frames with temporal stabilization.

    The model was trained on full video frames (resized to 224x224), NOT on
    face crops.  We therefore feed the entire frame to the network and use
    the face-detection box only for display / liveness purposes.
    """

    def __init__(self, model: torch.nn.Module, cfg: Config):
        self.model = model
        self.cfg = cfg
        self._trackers: Dict[int, _FaceTracker] = {}
        self._last_frame_tensor: Optional[torch.Tensor] = None
        self._last_probs: Optional[np.ndarray] = None

        self._transform = T.Compose([
            T.ToPILImage(),
            T.Resize((cfg.image_size, cfg.image_size)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225]),
        ])

    def _classify_frame(self, frame: np.ndarray) -> np.ndarray:
        """Run the model on the full frame (matches training pipeline)."""
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        tensor = self._transform(frame_rgb).unsqueeze(0).to(self.cfg.device)
        if self.cfg.use_half and self.cfg.is_cuda:
            tensor = tensor.half()
        logits = self.model(tensor)
        return torch.softmax(logits, dim=1)[0].float().cpu().numpy()

    def _make_result(self, probs: np.ndarray, face: FaceROI,
                     latency: float) -> PredictionResult:
        """Apply temporal smoothing; label finalized in fusion step."""
        prob_real = float(probs[1])

        tracker = self._get_tracker(face.face_id)
        tracker.push(prob_real)
        avg_real = tracker.avg_real
        avg_fake = 1.0 - avg_real

        return PredictionResult(
            label="UNCERTAIN",
            confidence=round(max(avg_real, avg_fake) * 100, 2),
            raw_probs={"FAKE": round(avg_fake * 100, 2),
                       "REAL": round(avg_real * 100, 2)},
            latency_ms=round(latency, 1),
            is_stable=tracker.is_full,
            detail="pending fusion",
            avg_real=avg_real,
            avg_fake=avg_fake,
        )

    @torch.no_grad()
    def predict(self, frame: np.ndarray, face: FaceROI) -> PredictionResult:
        """Predict REAL/FAKE using the full frame with smoothing."""
        t0 = time.perf_counter()
        probs = self._classify_frame(frame)
        latency = (time.perf_counter() - t0) * 1000
        return self._make_result(probs, face, latency)

    @torch.no_grad()
    def predict_batch(self, frame: np.ndarray, faces: List[FaceROI]) -> List[PredictionResult]:
        """Predict for multiple faces — single forward pass on the full frame."""
        if not faces:
            return []

        t0 = time.perf_counter()
        probs = self._classify_frame(frame)
        latency = (time.perf_counter() - t0) * 1000

        return [self._make_result(probs, face, latency / len(faces))
                for face in faces]

    def reset(self):
        """Clear all tracking state."""
        self._trackers.clear()

    def _get_tracker(self, face_id: int) -> _FaceTracker:
        if face_id not in self._trackers:
            self._trackers[face_id] = _FaceTracker(self.cfg.smoothing_window)
        return self._trackers[face_id]

    @staticmethod
    def _uncertain(latency: float) -> PredictionResult:
        return PredictionResult(
            label="UNCERTAIN", confidence=50.0,
            raw_probs={"FAKE": 50.0, "REAL": 50.0},
            latency_ms=latency, is_stable=False,
            detail="no face", avg_real=0.5, avg_fake=0.5,
        )
