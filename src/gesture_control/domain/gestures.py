from dataclasses import dataclass
from enum import StrEnum


class Gesture(StrEnum):
    ONE = "one"
    PEACE = "peace"
    LIKE = "like"
    STOP = "stop"
    NO_COMMAND = "no_command"


# Preserve the output order of the original five-class model.
LABELS = tuple(gesture.value for gesture in Gesture)
Box = tuple[int, int, int, int]


@dataclass(frozen=True)
class Prediction:
    gesture: Gesture
    confidence: float | None = None
    box: Box | None = None
