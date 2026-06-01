"""
REAL/FAKE fusion — balanced for production.

Live you:  face is LARGE in the full webcam frame  → REAL
Phone replay: face is SMALL in full frame + screen/ CNN cues → FAKE
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

import cv2
import numpy as np

from config.settings import Config
from detection.face_detector import FaceROI
from inference.liveness import LivenessReport


@dataclass
class _PhoneContext:
    face_fill: float = 1.0       # face / padded panel around face
    frame_face_ratio: float = 0.0  # face / entire webcam frame (key metric)
    panel_aspect: float = 1.0      # width/height of panel (phone often landscape)
    edge_ratio: float = 0.0
    has_bezel: bool = False
    has_letterbox: bool = False


@dataclass
class _FaceFusionState:
    locked_label: Optional[str] = None
    phone_streak: int = 0
    live_streak: int = 0
    signature: Optional[Tuple[int, int, int, int]] = None


_states: Dict[Tuple[int, int, int, int], _FaceFusionState] = {}


def reset_fusion():
    _states.clear()


def prune_faces(active_signatures: Set[Tuple[int, int, int, int]]):
    for key in list(_states.keys()):
        if key not in active_signatures:
            del _states[key]


def face_signature(face: FaceROI) -> Tuple[int, int, int, int]:
    cx, cy = face.center
    return (cx // 120, cy // 120, face.width // 60, face.height // 60)


def _get_state(sig: Tuple[int, int, int, int]) -> _FaceFusionState:
    if sig not in _states:
        _states[sig] = _FaceFusionState()
    return _states[sig]


def _analyze_context(frame: np.ndarray, face: FaceROI) -> _PhoneContext:
    ctx = _PhoneContext()
    fh, fw = frame.shape[:2]
    face_area = face.width * face.height
    ctx.frame_face_ratio = face_area / max(fw * fh, 1)

    if face.crop(frame).size == 0:
        return ctx

    pad = int(max(face.width, face.height) * 0.75)
    x1, y1 = max(0, face.x1 - pad), max(0, face.y1 - pad)
    x2, y2 = min(fw, face.x2 + pad), min(fh, face.y2 + pad)
    region = frame[y1:y2, x1:x2]
    rh, rw = region.shape[:2]
    if rh < 20 or rw < 20:
        return ctx

    ctx.panel_aspect = rw / max(rh, 1)
    panel = max(rw * rh, 1)
    ctx.face_fill = face_area / panel

    gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 40, 130)
    ctx.edge_ratio = float(edges.mean()) / 255.0

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
        if cv2.contourArea(cnt) < panel * 0.12:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.04 * peri, True)
        if 4 <= len(approx) <= 8:
            ctx.has_bezel = True
            break

    row_mean = gray.mean(axis=1)
    fy1, fy2 = max(0, face.y1 - y1), min(rh, face.y2 - y1)
    if fy2 - fy1 > 10 and fy1 > 4 and fy2 < rh - 4:
        band = row_mean[fy1:fy2].mean()
        top = row_mean[:fy1].mean() if fy1 > 0 else band
        bot = row_mean[fy2:].mean() if fy2 < rh else band
        if band - top > 15 and band - bot > 15:
            ctx.has_letterbox = True

    return ctx


def _is_phone_replay(
    ctx: _PhoneContext,
    avg_fake: float,
    cfg: Config,
) -> bool:
    """Mobile replay: small face in full camera view and/or screen structure."""
    r = ctx.frame_face_ratio

    # You close to webcam — face is a large part of the whole image
    if r >= cfg.live_frame_face_min:
        return False

    # Phone held up — face is a small part of the whole image
    if r < cfg.phone_frame_face_max:
        if avg_fake >= cfg.phone_cnn_fake_min:
            return True
        if ctx.has_bezel or ctx.has_letterbox:
            return True
        if ctx.panel_aspect > 1.1 and ctx.edge_ratio > 0.06:
            return True
        return True

    # Borderline size — need stronger cues
    if r < cfg.live_frame_face_min:
        if avg_fake >= 0.50:
            return True
        if ctx.has_bezel and (ctx.has_letterbox or ctx.edge_ratio > 0.08):
            return True
        if ctx.panel_aspect > 1.2 and ctx.face_fill < 0.52 and ctx.edge_ratio > 0.08:
            return True

    return False


def _is_live_webcam(
    ctx: _PhoneContext,
    avg_fake: float,
    cfg: Config,
) -> bool:
    """Real person at the camera."""
    if _is_phone_replay(ctx, avg_fake, cfg):
        return False
    if ctx.frame_face_ratio >= cfg.live_frame_face_min:
        return avg_fake < cfg.live_cnn_fake_max
    return (
        ctx.face_fill >= cfg.live_min_face_fill
        and ctx.frame_face_ratio >= cfg.phone_frame_face_max
        and avg_fake < cfg.live_cnn_fake_max
    )


def is_replay_scene(
    frame: np.ndarray,
    faces: List[FaceROI],
    frame_avg_fake: float,
    cfg: Config,
) -> bool:
    if not faces:
        return False
    for f in faces:
        ctx = _analyze_context(frame, f)
        if _is_phone_replay(ctx, frame_avg_fake, cfg):
            return True
    if frame_avg_fake >= 0.52:
        ratios = [
            (f.width * f.height) / max(frame.shape[0] * frame.shape[1], 1)
            for f in faces
        ]
        if ratios and max(ratios) < cfg.live_frame_face_min:
            return True
    return False


def fuse_verdict(
    avg_real: float,
    avg_fake: float,
    liveness: Optional[LivenessReport],
    cfg: Config,
    is_stable: bool,
    frame: Optional[np.ndarray] = None,
    face: Optional[FaceROI] = None,
    face_id: int = 0,
    scene_is_fake: bool = False,
) -> Tuple[str, float, str]:
    del liveness, is_stable

    if face is None or frame is None:
        return "REAL", 0.0, ""

    sig = face_signature(face)
    state = _get_state(sig)
    state.signature = sig

    ctx = _analyze_context(frame, face)
    phone = _is_phone_replay(ctx, avg_fake, cfg) or scene_is_fake
    live = _is_live_webcam(ctx, avg_fake, cfg)

    if state.locked_label == "FAKE":
        if live and ctx.frame_face_ratio >= cfg.live_frame_face_min:
            state.locked_label = None
            state.phone_streak = 0
        else:
            return "FAKE", 0.0, ""

    if state.locked_label == "REAL":
        if phone:
            state.locked_label = "FAKE"
            return "FAKE", 0.0, ""
        return "REAL", 0.0, ""

    if phone:
        state.phone_streak += 1
        state.live_streak = 0
    elif live:
        state.live_streak += 1
        state.phone_streak = max(0, state.phone_streak - 1)
    else:
        state.phone_streak = max(0, state.phone_streak - 1)
        state.live_streak = max(0, state.live_streak - 1)

    need = cfg.lock_frames

    if state.phone_streak >= need:
        state.locked_label = "FAKE"
        return "FAKE", 0.0, ""

    if state.live_streak >= need:
        state.locked_label = "REAL"
        return "REAL", 0.0, ""

    if phone:
        return "FAKE", 0.0, ""
    if live:
        return "REAL", 0.0, ""

    if ctx.frame_face_ratio < cfg.phone_frame_face_max:
        return "FAKE", 0.0, ""
    return "REAL", 0.0, ""
