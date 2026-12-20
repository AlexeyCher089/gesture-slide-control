from pathlib import Path

import cv2
import torch
from numpy import ndarray
from PIL import Image

from ..config import HAND_VIEW
from ..domain.gestures import Box, Gesture, Prediction
from ..model import create_model, image_transform
from .checkpoint import load_checkpoint
from .hand_detector import HandDetector


class GestureClassifier:
    def __init__(self, weights: Path, device: torch.device, threshold: float | None = None) -> None:
        checkpoint = load_checkpoint(weights)
        self.labels = [Gesture(label) for label in checkpoint["labels"]]
        self.view = checkpoint["view"]
        self.device = device
        self.threshold = checkpoint["threshold"] if threshold is None else threshold
        self.transform = image_transform(
            tuple(checkpoint["image_size"]), checkpoint["mean"], checkpoint["std"]
        )
        self.model = create_model(len(self.labels))
        try:
            self.model.load_state_dict(checkpoint["state_dict"])
        except (RuntimeError, TypeError, AttributeError) as error:
            raise ValueError(f"Incompatible MobileNetV3-Small state_dict in {weights}") from error
        self.model.to(device).eval()

    @torch.inference_mode()
    def classify(self, rgb: ndarray, box: Box) -> Prediction:
        left, top, right, bottom = box
        pixels = rgb[top:bottom, left:right] if self.view == HAND_VIEW else rgb
        batch = self.transform(Image.fromarray(pixels)).unsqueeze(0).to(self.device)
        scores = self.model(batch).softmax(dim=1)
        confidence, index = scores[0].max(dim=0)
        score = confidence.item()
        if score < self.threshold:
            return Prediction(Gesture.NO_COMMAND, box=box)
        return Prediction(self.labels[index.item()], score, box)


class GestureRecognizer:
    def __init__(self, detector: HandDetector, classifier: GestureClassifier) -> None:
        self.detector = detector
        self.classifier = classifier

    def predict(self, frame: ndarray, timestamp_ms: int) -> Prediction:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        box = self.detector.find(rgb, timestamp_ms)
        if box is None:
            return Prediction(Gesture.NO_COMMAND)
        return self.classifier.classify(rgb, box)
