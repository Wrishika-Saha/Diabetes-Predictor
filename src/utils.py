"""
utils.py
========
Shared utilities used across the pipeline: configuration constants,
logging setup, reproducibility helpers, and generic I/O functions
(joblib save/load, JSON save/load).

Keeping these in one place avoids duplicating "plumbing" code in every
module and makes the pipeline easier to configure from a single spot.
"""

from __future__ import annotations

import json
import logging
import random
from pathlib import Path
from typing import Any

import joblib
import numpy as np

# --------------------------------------------------------------------------- #
# Project paths
# --------------------------------------------------------------------------- #
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
SAVED_MODELS_DIR = ROOT_DIR / "saved_models"
SCREENSHOTS_DIR = ROOT_DIR / "screenshots"

DEFAULT_DATASET_PATH = DATA_DIR / "diabetes_dataset.csv"

# --------------------------------------------------------------------------- #
# Pipeline configuration (single source of truth)
# --------------------------------------------------------------------------- #
RANDOM_STATE = 42
TEST_SIZE = 0.20
GWO_N_WOLVES = 10
GWO_MAX_ITER = 20
TARGET_COLUMN = "diabetic"

# Artifact filenames produced by train.py and consumed by predict.py / app.py
MODEL_FILENAME = "best_model.pkl"
SCALER_FILENAME = "scaler.pkl"
ENCODERS_FILENAME = "label_encoders.pkl"
FEATURE_NAMES_FILENAME = "feature_names.json"
METRICS_FILENAME = "metrics.json"
BASELINE_METRICS_FILENAME = "baseline_metrics.json"


def set_global_seed(seed: int = RANDOM_STATE) -> None:
    """Seed every RNG we touch so runs are reproducible end-to-end."""
    random.seed(seed)
    np.random.seed(seed)


def get_logger(name: str) -> logging.Logger:
    """Return a configured module-level logger (idempotent)."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


def ensure_dirs() -> None:
    """Create output directories if they don't already exist."""
    for directory in (DATA_DIR, SAVED_MODELS_DIR, SCREENSHOTS_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def save_joblib(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, path)


def load_joblib(path: Path) -> Any:
    if not Path(path).exists():
        raise FileNotFoundError(
            f"Expected artifact not found at '{path}'. "
            "Run `python src/train.py` first to generate saved_models/."
        )
    return joblib.load(path)


def save_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=str)


def load_json(path: Path) -> Any:
    if not Path(path).exists():
        raise FileNotFoundError(f"Expected file not found at '{path}'.")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
