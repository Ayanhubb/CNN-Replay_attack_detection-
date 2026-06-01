"""
Dynamic model loader: scans the model/ directory for the latest .pth file
and reconstructs the MobileNetV3-Small classifier head automatically.
"""

import logging
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torchvision.models as models

from config.settings import Config

log = logging.getLogger(__name__)


class FakeDetector(nn.Module):
    """MobileNetV3-Small with custom classifier (mirrors training code)."""

    def __init__(self, num_classes: int = 2, dropout: float = 0.3):
        super().__init__()
        self.backbone = models.mobilenet_v3_small(weights=None)

        in_features = self.backbone.classifier[0].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.Hardswish(),
            nn.Dropout(p=dropout),
            nn.Linear(512, 128),
            nn.Hardswish(),
            nn.Dropout(p=dropout * 0.5),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


def _find_latest_pth(model_dir: Path) -> Optional[Path]:
    """Return the most recently modified .pth file in model_dir."""
    pth_files = sorted(model_dir.glob("*.pth"), key=lambda p: p.stat().st_mtime, reverse=True)
    return pth_files[0] if pth_files else None


def load_model(cfg: Config) -> nn.Module:
    """
    Automatically load the latest .pth from cfg.model_dir.
    Handles both full-checkpoint dicts and bare state-dicts.
    """
    model_path = _find_latest_pth(cfg.model_dir)
    if model_path is None:
        raise FileNotFoundError(
            f"No .pth model found in {cfg.model_dir}. "
            f"Place your trained model there and restart."
        )

    log.info("Loading model from %s", model_path)
    checkpoint = torch.load(str(model_path), map_location=cfg.device, weights_only=False)

    # Determine state dict location
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
        class_names = checkpoint.get("class_names", cfg.class_names)
        num_classes = len(class_names)
    elif isinstance(checkpoint, dict) and any(k.startswith("backbone.") for k in checkpoint):
        state_dict = checkpoint
        num_classes = cfg.num_classes
    else:
        state_dict = checkpoint
        num_classes = cfg.num_classes

    model = FakeDetector(num_classes=num_classes, dropout=cfg.model_dropout)
    model.load_state_dict(state_dict, strict=False)
    model.to(cfg.device)
    model.eval()

    if cfg.use_half and cfg.is_cuda:
        model = model.half()
        log.info("Model converted to FP16 for faster inference")

    total_params = sum(p.numel() for p in model.parameters())
    log.info("Model loaded — %s params, device=%s", f"{total_params:,}", cfg.device)
    return model
