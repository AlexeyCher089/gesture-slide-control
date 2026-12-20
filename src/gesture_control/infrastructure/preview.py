import time
from pathlib import Path

import cv2
from numpy import ndarray

from ..application.interfaces import Frame
from ..config import MS_PER_SECOND
from ..domain.gestures import Prediction

WINDOW = "Gesture Slide Control"
VIDEO_CODEC = "mp4v"
VIDEO_EXTENSION = ".mp4"
MIN_WAIT_MS = 1
ESC_KEY = 27
EXIT_KEYS = {ord("q"), ESC_KEY}
KEY_CODE_MASK = 0xFF

# OpenCV uses BGR channel order.
HAND_BOX_COLOR = (80, 220, 100)
HAND_BOX_THICKNESS = 2
TEXT_COLOR = (255, 255, 255)  # White
OUTLINE_COLOR = (0, 0, 0)  # Black
TEXT_POSITION = (12, 30)
FONT_SCALE = 0.8
TEXT_THICKNESS = 2
OUTLINE_THICKNESS = 5


def show_prediction(frame: ndarray, prediction: Prediction) -> None:
    label, score, box = prediction.gesture.value, prediction.confidence, prediction.box
    if box is not None:
        left, top, right, bottom = box
        cv2.rectangle(
            frame, (left, top), (right - 1, bottom - 1), HAND_BOX_COLOR, HAND_BOX_THICKNESS
        )
    text = label if score is None else f"{label}  {score:.1%}"
    for color, thickness in ((OUTLINE_COLOR, OUTLINE_THICKNESS), (TEXT_COLOR, TEXT_THICKNESS)):
        cv2.putText(
            frame,
            text,
            TEXT_POSITION,
            cv2.FONT_HERSHEY_SIMPLEX,
            FONT_SCALE,
            color,
            thickness,
            cv2.LINE_AA,
        )


class Preview:
    def __init__(self, visible: bool, output: Path | None, fps: float, is_video: bool) -> None:
        self.visible = visible
        self.output = output
        self.fps = fps
        self.is_video = is_video
        self.writer = None
        if visible:
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)

    def close(self) -> None:
        if self.writer is not None:
            self.writer.release()
        if self.visible:
            cv2.destroyAllWindows()

    def record(self, pixels: ndarray) -> None:
        if self.output is None:
            return
        if self.writer is None:
            self.output.parent.mkdir(parents=True, exist_ok=True)
            height, width = pixels.shape[:2]
            self.writer = cv2.VideoWriter(
                str(self.output), cv2.VideoWriter_fourcc(*VIDEO_CODEC), self.fps, (width, height)
            )
            if not self.writer.isOpened():
                raise OSError(f"Could not write video to: {self.output}")
        self.writer.write(pixels)

    def show(self, frame: Frame, prediction: Prediction) -> bool:
        if self.visible or self.output is not None:
            show_prediction(frame.pixels, prediction)
            self.record(frame.pixels)
        if not self.visible:
            return True

        cv2.imshow(WINDOW, frame.pixels)
        delay = MIN_WAIT_MS
        if self.is_video:
            elapsed = time.perf_counter() - frame.started_at
            delay = max(MIN_WAIT_MS, round((1 / self.fps - elapsed) * MS_PER_SECOND))
        if (cv2.waitKey(delay) & KEY_CODE_MASK) in EXIT_KEYS:
            return False
        try:
            return cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) >= 1
        except cv2.error:
            return False
