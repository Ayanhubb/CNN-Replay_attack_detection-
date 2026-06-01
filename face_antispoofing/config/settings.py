"""Central configuration for the face anti-spoofing application."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple
import torch


@dataclass
class Config:
    # ── Paths ──────────────────────────────────────────────
    project_root: Path = field(default_factory=lambda: Path(__file__).resolve().parent.parent)

    @property
    def model_dir(self) -> Path:
        return self.project_root / "model"

    @property
    def log_dir(self) -> Path:
        return self.project_root / "logs"

    @property
    def screenshot_dir(self) -> Path:
        return self.project_root / "screenshots"

    # ── Model ──────────────────────────────────────────────
    image_size: int = 224
    num_classes: int = 2
    class_names: List[str] = field(default_factory=lambda: ["FAKE", "REAL"])
    model_dropout: float = 0.3
    use_half: bool = True  # FP16 on CUDA for speed

    # ── Camera ─────────────────────────────────────────────
    camera_id: int = 0  # 0 = default webcam; or RTSP/IP string
    camera_width: int = 1280
    camera_height: int = 720
    camera_fps: int = 30

    # ── Face Detection ─────────────────────────────────────
    face_det_confidence: float = 0.5
    face_min_size: int = 60  # ignore tiny faces (px)
    face_padding: float = 0.25  # % padding around detected face

    # ── Prediction Smoothing ───────────────────────────────
    smoothing_window: int = 5  # frames averaged for CNN score
    lock_frames: int = 3  # frames to lock label
    live_frame_face_min: float = 0.11   # face ≥11% of webcam frame → live you
    phone_frame_face_max: float = 0.10  # face <10% of frame → phone held up
    live_min_face_fill: float = 0.40
    phone_cnn_fake_min: float = 0.38
    live_cnn_fake_max: float = 0.78   # CNN must be below this for live REAL

    # ── Preprocessing / Enhancement ────────────────────────
    enable_clahe: bool = True
    clahe_clip: float = 2.0
    clahe_grid: Tuple[int, int] = (8, 8)
    gamma: float = 1.0  # 1.0 = auto-detect
    denoise_strength: int = 5

    # ── Liveness Checks ────────────────────────────────────
    enable_liveness: bool = True
    blink_ear_threshold: float = 0.22
    blink_consecutive_frames: int = 2
    head_movement_threshold: float = 8.0  # px shift to count as movement
    texture_laplacian_threshold: float = 15.0  # low = blurry (possible print)

    # ── Display ────────────────────────────────────────────
    window_name: str = "Face Anti-Spoofing"
    show_fps: bool = True
    show_latency: bool = True
    bbox_thickness: int = 2
    font_scale: float = 0.7

    # ── Keyboard Shortcuts ─────────────────────────────────
    key_quit: int = ord("q")
    key_screenshot: int = ord("s")
    key_reset: int = ord("r")

    # ── Device ─────────────────────────────────────────────
    @property
    def device(self) -> torch.device:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    @property
    def is_cuda(self) -> bool:
        return torch.cuda.is_available()
