import math
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import cv2

from ..application.interfaces import Frame
from ..config import MS_PER_SECOND

FALLBACK_FPS = 30.0


class Camera:
    def __init__(self, capture: cv2.VideoCapture, source: Path | int) -> None:
        self.capture = capture
        self.source = source
        self.is_video = isinstance(source, Path)
        fps = capture.get(cv2.CAP_PROP_FPS)
        self.fps = fps if math.isfinite(fps) and fps > 0 else FALLBACK_FPS

    def frames(self) -> Iterator[Frame]:
        started = time.perf_counter()
        last_timestamp = -1
        index = 0
        while True:
            frame_started = time.perf_counter()
            ok, pixels = self.capture.read()
            if not ok:
                if index == 0 or not self.is_video:
                    raise OSError(f"Could not read a frame from: {self.source}")
                return

            elapsed = index / self.fps if self.is_video else time.perf_counter() - started
            timestamp = max(last_timestamp + 1, round(elapsed * MS_PER_SECOND))
            yield Frame(pixels, timestamp, frame_started)
            last_timestamp = timestamp
            index += 1


@contextmanager
def open_camera(source: Path | int) -> Iterator[Camera]:
    capture = cv2.VideoCapture(str(source) if isinstance(source, Path) else source)
    try:
        if not capture.isOpened():
            raise OSError(f"Could not open video source: {source}")
        yield Camera(capture, source)
    finally:
        capture.release()
