from .gestures import Gesture

GESTURE_HOLD_MS = 250
STOP_HOLD_MS = 900
RESET_HOLD_MS = 250
MAX_FRAME_GAP_MS = 500

HOLD_MS = {
    Gesture.LIKE: GESTURE_HOLD_MS,
    Gesture.ONE: GESTURE_HOLD_MS,
    Gesture.PEACE: GESTURE_HOLD_MS,
    Gesture.STOP: STOP_HOLD_MS,
    Gesture.NO_COMMAND: RESET_HOLD_MS,
}


class GestureGate:
    def __init__(self) -> None:
        self.candidate: Gesture | None = None
        self.candidate_since = 0
        self.held: Gesture | None = None
        self.last_frame_ms: int | None = None

    def interrupt(self) -> None:
        """A missing frame or lost focus is not evidence that the hand was lowered."""
        self.candidate = None

    def confirm(self, gesture: Gesture) -> None:
        self.held = gesture

    def update(self, label: str, timestamp_ms: int) -> Gesture | None:
        if self.last_frame_ms is not None:
            gap = timestamp_ms - self.last_frame_ms
            if gap < 0 or gap > MAX_FRAME_GAP_MS:
                self.interrupt()
        self.last_frame_ms = timestamp_ms
        gesture = Gesture(label) if label in HOLD_MS else Gesture.NO_COMMAND
        if gesture != self.candidate:
            self.candidate = gesture
            self.candidate_since = timestamp_ms
        if timestamp_ms - self.candidate_since < HOLD_MS[gesture]:
            return None
        if gesture == Gesture.NO_COMMAND:
            self.held = None
        elif gesture != self.held:
            return gesture
        return None
