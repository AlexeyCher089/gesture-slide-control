from collections.abc import Iterator
from dataclasses import dataclass
from typing import Protocol

from numpy import ndarray

from ..domain.commands import Command
from ..domain.gestures import Prediction


@dataclass(frozen=True)
class Frame:
    pixels: ndarray
    timestamp_ms: int
    started_at: float


class FrameSource(Protocol):
    def frames(self) -> Iterator[Frame]: ...


class Recognizer(Protocol):
    def predict(self, frame: ndarray, timestamp_ms: int) -> Prediction: ...


@dataclass(frozen=True)
class FocusRequired:
    message: str


class Presentation(Protocol):
    def focus_issue(self, command: Command) -> FocusRequired | None: ...

    def execute(self, command: Command) -> str | FocusRequired: ...


class VideoOutput(Protocol):
    def show(self, frame: Frame, prediction: Prediction) -> bool:
        """Return False when the user closes the preview."""
        ...
