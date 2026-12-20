from importlib.metadata import distribution
from pathlib import Path

from gesture_control.paths import DEFAULT_DETECTOR, DEFAULT_WEIGHTS, HAGRID_DIR


def test_installed_commands():
    package = distribution("gesture-slide-control")
    scripts = {
        entry.name: entry for entry in package.entry_points if entry.group == "console_scripts"
    }
    for name in ("gesture-control", "prepare-hagrid", "train-gestures"):
        assert callable(scripts[name].load())


def test_models_and_dataset_are_relative_to_working_directory():
    root = Path.cwd()
    assert DEFAULT_WEIGHTS == root / "artifacts/gesture-training/mobilenet_v3_small_hand.pt"
    assert DEFAULT_DETECTOR == root / "artifacts/gesture-video/hand_landmarker.task"
    assert HAGRID_DIR == root / "data/hagrid"
