import math
from pathlib import Path

import mediapipe as mp
from mediapipe.tasks.python.components.containers.landmark import NormalizedLandmark
from numpy import ndarray

from ..domain.gestures import Box
from ..downloads import download_verified
from ..paths import DEFAULT_DETECTOR

HAND_PADDING_RATIO = 0.18
MAX_HANDS = 1
DOWNLOAD_TIMEOUT_SECONDS = 30
DETECTOR_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
DETECTOR_SHA256 = "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"


def download_detector() -> None:
    print(f"Downloading hand detector to {DEFAULT_DETECTOR}", flush=True)
    download_verified(DETECTOR_URL, DEFAULT_DETECTOR, DETECTOR_SHA256, DOWNLOAD_TIMEOUT_SECONDS)


def hand_box(landmarks: list[NormalizedLandmark], width: int, height: int) -> Box:
    x_coords = [point.x * width for point in landmarks]
    y_coords = [point.y * height for point in landmarks]
    left, right = min(x_coords), max(x_coords)
    top, bottom = min(y_coords), max(y_coords)
    padding = HAND_PADDING_RATIO * max(right - left, bottom - top)
    return (
        max(0, math.floor(left - padding)),
        max(0, math.floor(top - padding)),
        min(width, math.ceil(right + padding)),
        min(height, math.ceil(bottom + padding)),
    )


class HandDetector:
    def __init__(self, detector: Path) -> None:
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_buffer=detector.read_bytes()),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=MAX_HANDS,
        )
        self.detector = mp.tasks.vision.HandLandmarker.create_from_options(options)

    def close(self) -> None:
        self.detector.close()

    def find(self, rgb: ndarray, timestamp_ms: int) -> Box | None:
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self.detector.detect_for_video(image, timestamp_ms)
        if not result.hand_landmarks:
            return None

        height, width = rgb.shape[:2]
        box = hand_box(result.hand_landmarks[0], width, height)
        left, top, right, bottom = box
        if left >= right or top >= bottom:
            return None
        return box
