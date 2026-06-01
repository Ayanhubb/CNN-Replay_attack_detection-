<<<<<<< HEAD
# Real vs Fake Face Anti-Spoofing

Real-time face liveness and presentation-attack detection using a **MobileNetV3-Small** classifier trained on the [Replay-Attack](https://www.idiap.ch/en/dataset/replayattack) dataset, plus heuristic fusion for webcam vs mobile-screen replay scenarios.

## Features

- **Training pipeline** — Jupyter notebook (`Real_vs_Fake_Face_Detection.ipynb`) for Colab/local training on Replay-Attack (full-frame 224×224, no face crop during training)
- **Live webcam app** — `face_antispoofing/` detects faces, runs CNN inference on full frames (matching training), and shows **REAL** or **FAKE** on each face
- **Temporal stability** — rolling CNN smoothing and per-face label lock after a few frames to reduce flicker
- **Fusion layer** — combines CNN scores with face-size and scene cues to separate live webcam users from phone/tablet replay
- **Optional liveness** — texture and blink checks (can be disabled with `--no-liveness`)

## Project structure

```
exel/
├── Real_vs_Fake_Face_Detection.ipynb   # Train / export model
├── Replay_attack.ipynb                 # Dataset exploration (optional)
└── face_antispoofing/
    ├── app.py                          # Main entry point
    ├── requirements.txt
    ├── model/                          # Place best_model.pth here
    ├── config/settings.py              # Thresholds and paths
    ├── inference/                      # Model, predictor, fusion, liveness
    ├── detection/                      # MediaPipe face detection
    └── utils/                          # Camera, overlay, logging
```

## Requirements

- Python 3.9+
- Webcam (or video file / RTSP via CLI)
- CUDA optional (FP16 used when available)

## Setup

1. Clone the repository:

   ```bash
   git clone https://github.com/YOUR_USERNAME/YOUR_REPO.git
   cd YOUR_REPO
   ```

2. Install dependencies:

   ```bash
   cd face_antispoofing
   pip install -r requirements.txt
   ```

3. **Model weights** — Train with `Real_vs_Fake_Face_Detection.ipynb` (or use your own checkpoint) and save the best weights as:

   ```
   face_antispoofing/model/best_model.pth
   ```

## Usage

From the `face_antispoofing` directory:

```bash
python app.py
```

| Key | Action |
|-----|--------|
| **Q** | Quit |
| **S** | Save screenshot |
| **R** | Reset predictor, fusion, and liveness state |

**CLI options:**

```bash
python app.py --source 0              # Webcam index (default: 0)
python app.py --video path/to/file.mp4  # Process a video file
python app.py --no-liveness             # CNN + fusion only
python app.py --record output.mp4       # Save annotated video
```

Tune behavior in `config/settings.py` (smoothing window, lock frames, live vs phone face-size thresholds, CNN cutoffs).

## How it works

1. **Face detection** — MediaPipe finds faces in the camera frame.
2. **CNN** — The full frame is resized to 224×224 and classified as REAL or FAKE (same preprocessing as training).
3. **Fusion** — Per-face state uses face size relative to the frame, CNN history, and optional structure cues to distinguish a person at the webcam from a face shown on a phone screen.
4. **Display** — Bounding box label shows only **REAL** or **FAKE** (no confidence percentage on screen).

## Limitations & disclaimer

This project is intended for **research and prototyping**, not production KYC or banking-grade liveness.

- The model is trained on **Replay-Attack**; performance on your webcam, lighting, and device may differ.
- Heuristic thresholds trade off false **REAL** (phone replay) vs false **FAKE** (live user). Adjust `config/settings.py` or **fine-tune** on your own clips (live webcam + mobile replay) for best results.
- For production use, retrain or fine-tune on domain-matched data and evaluate with proper metrics (APCER/BPCER, etc.).

## License

Add your license here (e.g. MIT) before publishing.

## Acknowledgments

- [Replay-Attack Dataset](https://www.idiap.ch/en/dataset/replayattack) — Idiap Research Institute
- PyTorch, OpenCV, MediaPipe
=======
# CNN-Replay_attack_detection-
Real-time face anti-spoofing with MobileNetV3 (Replay-Attack). Webcam app labels faces REAL/FAKE using CNN + fusion + optional liveness. Includes Colab training notebook.
>>>>>>> ecdfaa2b152f0743b7a6618dd896ed3a66810e7b
