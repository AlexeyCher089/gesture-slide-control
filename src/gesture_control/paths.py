from pathlib import Path

from .config import HAND_VIEW, MODEL_ARCHITECTURE

# Keep datasets and models outside site-packages, also when installed from a wheel.
ROOT = Path.cwd()
TRAINING_DIR = ROOT / "artifacts/gesture-training"
HAGRID_DIR = ROOT / "data/hagrid"
DEFAULT_WEIGHTS = TRAINING_DIR / f"{MODEL_ARCHITECTURE}_{HAND_VIEW}.pt"
DEFAULT_DETECTOR = ROOT / "artifacts/gesture-video/hand_landmarker.task"
