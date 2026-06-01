"""Logging setup with file + console output."""

import logging
import sys
from pathlib import Path
from datetime import datetime

from config.settings import Config


def setup_logging(cfg: Config, level: int = logging.INFO) -> logging.Logger:
    cfg.log_dir.mkdir(parents=True, exist_ok=True)

    log_file = cfg.log_dir / f"session_{datetime.now():%Y%m%d_%H%M%S}.log"

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    fh = logging.FileHandler(str(log_file), encoding="utf-8")
    fh.setLevel(level)
    fh.setFormatter(fmt)

    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(level)
    ch.setFormatter(fmt)

    root = logging.getLogger()
    root.setLevel(level)
    root.addHandler(fh)
    root.addHandler(ch)

    root.info("Logging to %s", log_file)
    return root
