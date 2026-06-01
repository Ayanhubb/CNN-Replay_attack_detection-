#!/usr/bin/env python3
"""
Face Anti-Spoofing — Real-Time Webcam Application
"""

import argparse
import logging
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import torch

_PROJECT_ROOT = Path(__file__).resolve().parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from config.settings import Config
from utils.logger import setup_logging
from utils.camera import CameraStream
from utils.overlay import draw_face, draw_overlay
from detection.face_detector import FaceDetector, FaceROI
from inference.model_loader import load_model
from inference.predictor import AntiSpoofPredictor, PredictionResult
from inference.liveness import LivenessAnalyzer
from inference.fusion import (
    fuse_verdict,
    reset_fusion,
    prune_faces,
    is_replay_scene,
    face_signature,
)

log = logging.getLogger(__name__)


def parse_args():
    p = argparse.ArgumentParser(description="Face Anti-Spoofing System")
    p.add_argument("--source", default=None, help="Camera index or RTSP URL")
    p.add_argument("--video", default=None, help="Video file path")
    p.add_argument("--no-liveness", action="store_true", help="Disable liveness checks")
    p.add_argument("--record", default=None, help="Save output video path")
    return p.parse_args()


def apply_fusion(
    pred: PredictionResult,
    liveness,
    cfg: Config,
    frame,
    face: FaceROI,
    scene_is_fake: bool,
) -> PredictionResult:
    label, _, detail = fuse_verdict(
        pred.avg_real,
        pred.avg_fake,
        liveness,
        cfg,
        pred.is_stable,
        frame=frame,
        face=face,
        face_id=face.face_id,
        scene_is_fake=scene_is_fake,
    )
    pred.label = label
    pred.confidence = 0.0
    pred.detail = detail
    return pred


def run(cfg: Config, args):
    setup_logging(cfg)
    log.info("Face Anti-Spoofing System Starting")

    device_str = "GPU" if cfg.is_cuda else "CPU"
    model = load_model(cfg)
    detector = FaceDetector(cfg)
    predictor = AntiSpoofPredictor(model, cfg)
    liveness = LivenessAnalyzer(cfg) if not args.no_liveness else None

    source = args.video or args.source
    if source is not None:
        try:
            source = int(source)
        except (ValueError, TypeError):
            pass
    else:
        source = cfg.camera_id

    cam = CameraStream(cfg, source=source).start()
    time.sleep(0.5)

    writer = None
    if args.record:
        fourcc = cv2.VideoWriter_fourcc(*"XVID")
        writer = cv2.VideoWriter(
            args.record, fourcc, 20.0, (cfg.camera_width, cfg.camera_height),
        )

    cfg.screenshot_dir.mkdir(parents=True, exist_ok=True)
    log.info("Ready. Press Q quit, R reset.")

    fps_timer = time.time()
    fps_count = 0
    display_fps = 0.0

    try:
        while True:
            frame = cam.read()
            if frame is None:
                time.sleep(0.01)
                continue

            display_frame = frame.copy()
            faces = detector.detect(frame)
            active_sigs = {face_signature(f) for f in faces}
            prune_faces(active_sigs)

            if len(faces) == 1:
                results = [predictor.predict(frame, faces[0])]
            elif len(faces) > 1:
                results = predictor.predict_batch(frame, faces)
            else:
                results = []

            frame_avg_fake = results[0].avg_fake if results else 0.5
            scene_fake = is_replay_scene(frame, faces, frame_avg_fake, cfg)

            for face, pred in zip(faces, results):
                live_report = (
                    liveness.analyze(frame, face) if liveness is not None else None
                )
                apply_fusion(pred, live_report, cfg, frame, face, scene_fake)
                draw_face(
                    display_frame, face, pred,
                    thickness=cfg.bbox_thickness,
                    font_scale=cfg.font_scale,
                )

            fps_count += 1
            elapsed = time.time() - fps_timer
            if elapsed >= 1.0:
                display_fps = fps_count / elapsed
                fps_count = 0
                fps_timer = time.time()

            draw_overlay(display_frame, display_fps, device_str, face_count=len(faces))
            cv2.imshow(cfg.window_name, display_frame)

            if writer is not None:
                writer.write(display_frame)

            key = cv2.waitKey(1) & 0xFF
            if key == cfg.key_quit:
                break
            elif key == cfg.key_screenshot:
                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                path = cfg.screenshot_dir / f"screenshot_{ts}.jpg"
                cv2.imwrite(str(path), display_frame)
                log.info("Screenshot saved: %s", path)
            elif key == cfg.key_reset:
                predictor.reset()
                reset_fusion()
                if liveness is not None:
                    liveness.reset()
                log.info("Reset.")

    except KeyboardInterrupt:
        pass
    finally:
        cam.stop()
        if writer is not None:
            writer.release()
        detector.release()
        cv2.destroyAllWindows()


def main():
    cfg = Config()
    args = parse_args()
    if args.no_liveness:
        cfg.enable_liveness = False
    run(cfg, args)


if __name__ == "__main__":
    main()
