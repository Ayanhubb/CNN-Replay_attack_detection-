"""
Threaded camera capture for smooth, non-blocking frame reading.
Supports webcam indices, RTSP URLs, and IP camera streams.
"""

import logging
import threading
import time
from typing import Optional, Union

import cv2
import numpy as np

from config.settings import Config

log = logging.getLogger(__name__)


class CameraStream:
    """Asynchronous camera reader running in a daemon thread."""

    def __init__(self, cfg: Config, source: Optional[Union[int, str]] = None):
        self.cfg = cfg
        self.source = source if source is not None else cfg.camera_id
        self._cap: Optional[cv2.VideoCapture] = None
        self._frame: Optional[np.ndarray] = None
        self._lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._frame_count = 0
        self._fps = 0.0
        self._t_start = time.time()

    # ── public API ─────────────────────────────────────────
    def start(self) -> "CameraStream":
        self._cap = cv2.VideoCapture(self.source)
        if not self._cap.isOpened():
            raise RuntimeError(f"Cannot open camera source: {self.source}")

        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.cfg.camera_width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.cfg.camera_height)
        self._cap.set(cv2.CAP_PROP_FPS, self.cfg.camera_fps)
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        actual_w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        log.info("Camera opened: %dx%d from source=%s", actual_w, actual_h, self.source)

        self._running = True
        self._t_start = time.time()
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()
        return self

    def read(self) -> Optional[np.ndarray]:
        """Return the latest frame (non-blocking)."""
        with self._lock:
            return self._frame.copy() if self._frame is not None else None

    @property
    def fps(self) -> float:
        return self._fps

    @property
    def is_running(self) -> bool:
        return self._running

    def stop(self):
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=3)
        if self._cap is not None:
            self._cap.release()
        log.info("Camera released.")

    # ── internals ──────────────────────────────────────────
    def _reader(self):
        while self._running:
            if self._cap is None or not self._cap.isOpened():
                self._running = False
                break

            ret, frame = self._cap.read()
            if not ret:
                log.warning("Frame read failed; retrying…")
                time.sleep(0.01)
                continue

            with self._lock:
                self._frame = frame

            self._frame_count += 1
            elapsed = time.time() - self._t_start
            if elapsed > 0:
                self._fps = self._frame_count / elapsed

            # Reset counter periodically to keep FPS fresh
            if self._frame_count > 300:
                self._frame_count = 0
                self._t_start = time.time()
