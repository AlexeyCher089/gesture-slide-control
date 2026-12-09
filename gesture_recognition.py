import hashlib
import math
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen

import cv2
import mediapipe as mp
import torch
from PIL import Image
from torch import nn
from torchvision import transforms
from torchvision.models import mobilenet_v3_small


ROOT = Path(__file__).resolve().parent
DEFAULT_WEIGHTS = ROOT / "artifacts/gesture-training/mobilenet_v3_small_hand.pt"
DEFAULT_DETECTOR = ROOT / "artifacts/gesture-video/hand_landmarker.task"
DETECTOR_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
DETECTOR_SHA256 = "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"
NO_COMMAND = "no_command"


def download_detector() -> None:
    DEFAULT_DETECTOR.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading hand detector to {DEFAULT_DETECTOR}", flush=True)
    with tempfile.TemporaryDirectory(dir=DEFAULT_DETECTOR.parent) as temp:
        downloaded = Path(temp) / DEFAULT_DETECTOR.name
        with urlopen(DETECTOR_URL, timeout=30) as response, downloaded.open("wb") as file:
            shutil.copyfileobj(response, file)
        with downloaded.open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        if digest != DETECTOR_SHA256:
            raise ValueError("MediaPipe hand detector checksum mismatch")
        downloaded.replace(DEFAULT_DETECTOR)


def hand_box(landmarks, width: int, height: int) -> tuple[int, int, int, int]:
    x = [point.x * width for point in landmarks]
    y = [point.y * height for point in landmarks]
    padding = 0.18 * max(max(x) - min(x), max(y) - min(y))
    return (
        max(0, math.floor(min(x) - padding)),
        max(0, math.floor(min(y) - padding)),
        min(width, math.ceil(max(x) + padding)),
        min(height, math.ceil(max(y) + padding)),
    )


class GestureRecognizer:
    def __init__(
        self, weights: Path, detector: Path, device: torch.device, threshold: float | None = None
    ):
        checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
        if checkpoint["architecture"] != "mobilenet_v3_small":
            raise ValueError("Expected MobileNetV3-Small weights from train_gestures.py")
        self.labels = checkpoint["labels"]
        self.view = checkpoint["view"]
        self.device = device
        self.threshold = checkpoint["threshold"] if threshold is None else threshold
        self.transform = transforms.Compose([
            transforms.Resize(tuple(checkpoint["image_size"]), antialias=True),
            transforms.ToTensor(),
            transforms.Normalize(checkpoint["mean"], checkpoint["std"]),
        ])
        self.model = mobilenet_v3_small(weights=None)
        self.model.classifier[-1] = nn.Linear(
            self.model.classifier[-1].in_features, len(self.labels)
        )
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.to(device).eval()

        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_buffer=detector.read_bytes()),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=1,
        )
        self.detector = mp.tasks.vision.HandLandmarker.create_from_options(options)

    def close(self) -> None:
        self.detector.close()

    @torch.inference_mode()
    def predict(self, frame, timestamp_ms: int):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self.detector.detect_for_video(image, timestamp_ms)
        if not result.hand_landmarks:
            return NO_COMMAND, None, None

        height, width = rgb.shape[:2]
        box = hand_box(result.hand_landmarks[0], width, height)
        left, top, right, bottom = box
        if left >= right or top >= bottom:
            return NO_COMMAND, None, None

        pixels = rgb[top:bottom, left:right] if self.view == "hand" else rgb
        batch = self.transform(Image.fromarray(pixels)).unsqueeze(0).to(self.device)
        scores = self.model(batch).softmax(dim=1)
        confidence, index = scores[0].max(dim=0)
        score = confidence.item()
        if score < self.threshold:
            return NO_COMMAND, None, box
        return self.labels[index.item()], score, box
