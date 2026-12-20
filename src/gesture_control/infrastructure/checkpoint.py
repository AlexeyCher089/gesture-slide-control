import math
import pickle
from pathlib import Path

import torch

from ..config import FULL_VIEW, HAND_VIEW, MODEL_ARCHITECTURE
from ..domain.gestures import LABELS

REQUIRED_FIELDS = {
    "architecture",
    "labels",
    "view",
    "threshold",
    "state_dict",
    "image_size",
    "mean",
    "std",
}
RGB_CHANNELS = 3
IMAGE_DIMENSIONS = 2


def finite_number(value: object) -> bool:
    return type(value) in (float, int) and math.isfinite(value)


def validate_preprocessing(checkpoint: dict) -> None:
    size = checkpoint["image_size"]
    if not isinstance(size, (list, tuple)) or len(size) != IMAGE_DIMENSIONS:
        raise ValueError("expected image_size as [height, width]")
    if any(type(side) is not int or side <= 0 for side in size):
        raise ValueError("image_size must contain positive integers")
    for field in ("mean", "std"):
        values = checkpoint[field]
        if not isinstance(values, (list, tuple)) or len(values) != RGB_CHANNELS:
            raise ValueError(f"{field} must have one value per RGB channel")
        if not all(finite_number(value) for value in values):
            raise ValueError(f"{field} must contain finite numbers")
    if min(checkpoint["std"]) <= 0:
        raise ValueError("std must be positive")


def validate_checkpoint(checkpoint: dict) -> None:
    if missing := REQUIRED_FIELDS.difference(checkpoint):
        raise ValueError(f"missing fields: {', '.join(sorted(missing))}")
    if checkpoint["architecture"] != MODEL_ARCHITECTURE:
        raise ValueError("expected MobileNetV3-Small weights from train_gestures.py")
    if checkpoint["view"] not in (FULL_VIEW, HAND_VIEW):
        raise ValueError("view must be full or hand")
    labels = checkpoint["labels"]
    if not isinstance(labels, (list, tuple)) or len(labels) != len(LABELS):
        raise ValueError("wrong number of gesture labels")
    if not all(label in labels for label in LABELS):
        raise ValueError("unknown or duplicate gesture labels")
    threshold = checkpoint["threshold"]
    if not finite_number(threshold) or not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1")
    if not isinstance(checkpoint["state_dict"], dict) or not checkpoint["state_dict"]:
        raise ValueError("expected a non-empty state_dict")
    validate_preprocessing(checkpoint)


def load_checkpoint(path: Path) -> dict:
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except (
        pickle.UnpicklingError,
        EOFError,
        RuntimeError,
        ValueError,
        IndexError,
        KeyError,
    ) as error:
        raise ValueError(f"Cannot read weights from {path}. Check the .pt file.") from error
    if not isinstance(checkpoint, dict):
        raise ValueError(f"Invalid weights in {path}: expected a checkpoint dictionary.")
    try:
        validate_checkpoint(checkpoint)
    except ValueError as error:
        raise ValueError(f"Invalid weights in {path}: {error}") from error
    return checkpoint
