"""
Image enhancement pipeline for robust face anti-spoofing
under varying lighting and webcam quality conditions.
"""

import cv2
import numpy as np
from config.settings import Config


class FrameEnhancer:
    """Adaptive preprocessing: CLAHE, gamma correction, denoising."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self._clahe = cv2.createCLAHE(
            clipLimit=cfg.clahe_clip,
            tileGridSize=cfg.clahe_grid,
        )

    # ── public API ─────────────────────────────────────────
    def enhance(self, frame: np.ndarray) -> np.ndarray:
        """Full enhancement pipeline on a BGR frame."""
        if frame is None or frame.size == 0:
            return frame

        out = frame.copy()

        if self.cfg.denoise_strength > 0:
            out = cv2.fastNlMeansDenoisingColored(
                out, None,
                h=self.cfg.denoise_strength,
                hForColoredComponents=self.cfg.denoise_strength,
                templateWindowSize=7,
                searchWindowSize=21,
            )

        out = self._auto_gamma(out)

        if self.cfg.enable_clahe:
            out = self._apply_clahe(out)

        return out

    def enhance_face(self, face_crop: np.ndarray) -> np.ndarray:
        """Lighter enhancement specifically for a cropped face region."""
        if face_crop is None or face_crop.size == 0:
            return face_crop

        out = face_crop.copy()
        out = self._auto_gamma(out)
        if self.cfg.enable_clahe:
            out = self._apply_clahe(out)
        return out

    # ── internals ──────────────────────────────────────────
    def _apply_clahe(self, img: np.ndarray) -> np.ndarray:
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l = self._clahe.apply(l)
        return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)

    def _auto_gamma(self, img: np.ndarray) -> np.ndarray:
        gamma = self.cfg.gamma
        if gamma == 1.0:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            mean_brightness = gray.mean()
            # dark image → increase gamma; bright image → decrease
            if mean_brightness < 80:
                gamma = 1.8
            elif mean_brightness < 120:
                gamma = 1.3
            elif mean_brightness > 200:
                gamma = 0.7
            else:
                return img

        inv_gamma = 1.0 / gamma
        table = np.array(
            [(i / 255.0) ** inv_gamma * 255 for i in range(256)]
        ).astype("uint8")
        return cv2.LUT(img, table)
