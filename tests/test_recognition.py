from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from torchvision.models import mobilenet_v3_small

from gesture_control.domain.gestures import Gesture, Prediction
from gesture_control.infrastructure import hand_detector
from gesture_control.infrastructure.classifier import GestureClassifier, GestureRecognizer


def point(x, y):
    return SimpleNamespace(x=x, y=y)


def test_hand_box_adds_margin_on_all_sides():
    landmarks = [point(0.25, 0.25), point(0.75, 0.75)]
    assert hand_detector.hand_box(landmarks, 200, 100) == (32, 7, 168, 93)


def test_hand_box_stays_inside_frame():
    landmarks = [point(0.01, 0.01), point(0.99, 0.99)]
    assert hand_detector.hand_box(landmarks, 200, 100) == (0, 0, 200, 100)


@pytest.mark.parametrize("data", [{}, {"architecture": "mobilenet_v3_small"}, None])
def test_incomplete_checkpoint_explains_the_problem(data, tmp_path):
    weights = tmp_path / "partial.pt"
    torch.save(data, weights)
    with pytest.raises(ValueError, match="partial.pt"):
        GestureClassifier(weights, torch.device("cpu"))


def test_corrupt_weights_report_file_name(tmp_path):
    weights = tmp_path / "broken.pt"
    weights.write_bytes(b"not a checkpoint")
    with pytest.raises(ValueError, match="broken.pt"):
        GestureClassifier(weights, torch.device("cpu"))


@pytest.mark.parametrize(
    "field, value",
    [
        ("labels", ["one", "one", "like", "stop", "no_command"]),
        ("view", "unknown"),
        ("threshold", float("nan")),
        ("threshold", 1.5),
        ("image_size", [0, 224]),
        ("mean", [0.5]),
        ("std", [0.5, 0, 0.5]),
        ("state_dict", {}),
        ("state_dict", {"invalid": torch.zeros(1)}),
    ],
)
def test_invalid_checkpoint_fields_are_identified(tmp_path, field, value):
    checkpoint = {
        "architecture": "mobilenet_v3_small",
        "labels": ["one", "peace", "like", "stop", "no_command"],
        "view": "hand",
        "threshold": 0.5,
        "image_size": [32, 32],
        "mean": [0.5] * 3,
        "std": [0.5] * 3,
        "state_dict": {"example": torch.zeros(1)},
    }
    checkpoint[field] = value
    weights = tmp_path / "invalid.pt"
    torch.save(checkpoint, weights)
    with pytest.raises(ValueError, match=field):
        GestureClassifier(weights, torch.device("cpu"))


@pytest.fixture
def recognizer(tmp_path, monkeypatch):
    # A controlled output tests the prediction logic independently of model accuracy.
    model = mobilenet_v3_small(weights=None, num_classes=5)
    with torch.no_grad():
        model.classifier[-1].weight.zero_()
        model.classifier[-1].bias.copy_(torch.tensor([0, 3, 0, 0, 0]))
    weights = tmp_path / "test.pt"
    torch.save(
        {
            "architecture": "mobilenet_v3_small",
            "labels": ["one", "peace", "like", "stop", "no_command"],
            "state_dict": model.state_dict(),
            "view": "hand",
            "threshold": 0.5,
            "image_size": [32, 32],
            "mean": [0.5] * 3,
            "std": [0.5] * 3,
        },
        weights,
    )
    detector_path = tmp_path / "detector.task"
    detector_path.write_bytes(b"test")
    detector = Mock()
    detector.detect_for_video.return_value.hand_landmarks = [[point(0.25, 0.25), point(0.75, 0.75)]]
    monkeypatch.setattr(
        hand_detector.mp.tasks.vision.HandLandmarker,
        "create_from_options",
        lambda options: detector,
    )
    finder = hand_detector.HandDetector(detector_path)
    classifier = GestureClassifier(weights, torch.device("cpu"))
    yield GestureRecognizer(finder, classifier)
    finder.close()
    detector.close.assert_called_once_with()


@pytest.mark.parametrize("hands", [[], [[point(0.5, 0.5)]]])
def test_missing_or_empty_hand_skips_classifier(recognizer, hands):
    recognizer.detector.detector.detect_for_video.return_value.hand_landmarks = hands
    recognizer.classifier.model = Mock()
    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    assert recognizer.predict(frame, 42) == Prediction(Gesture.NO_COMMAND)
    recognizer.classifier.model.assert_not_called()


def test_prediction_uses_label_order_and_confidence_threshold(recognizer):
    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    prediction = recognizer.predict(frame, 42)
    assert prediction.gesture == Gesture.PEACE
    assert prediction.confidence == pytest.approx(0.833925, abs=1e-5)
    assert prediction.box == (32, 7, 168, 93)
    recognizer.classifier.threshold = 0.9
    assert recognizer.predict(frame, 43) == Prediction(Gesture.NO_COMMAND, box=prediction.box)
