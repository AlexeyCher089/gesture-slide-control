import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field

from ..domain.commands import GESTURE_COMMANDS
from ..domain.gesture_gate import GestureGate
from ..domain.gestures import Gesture, Prediction
from .interfaces import FocusRequired, FrameSource, Presentation, Recognizer, VideoOutput


@dataclass
class Statistics:
    frames: int = 0
    detected: int = 0
    processing_seconds: float = 0.0
    counts: Counter[Gesture] = field(default_factory=Counter)

    def record(self, prediction: Prediction, elapsed: float) -> None:
        self.processing_seconds += elapsed
        self.frames += 1
        self.detected += prediction.box is not None
        self.counts[prediction.gesture] += 1


class RecognitionService:
    def __init__(self, recognizer: Recognizer, presentation: Presentation | None = None) -> None:
        self.recognizer = recognizer
        self.presentation = presentation
        self.gate = GestureGate()
        self.stats = Statistics()
        self.focus_warning: FocusRequired | None = None

    def wait_for_focus(self, issue: FocusRequired) -> str | None:
        self.gate.interrupt()
        if issue == self.focus_warning:
            return None
        self.focus_warning = issue
        return issue.message

    def handle_prediction(self, label: str, timestamp_ms: int) -> str | None:
        if self.presentation is None:
            return None
        command = GESTURE_COMMANDS.get(label)
        if command is not None and label != self.gate.held:
            issue = self.presentation.focus_issue(command)
            if issue is not None:
                return self.wait_for_focus(issue)
        self.focus_warning = None
        gesture = self.gate.update(label, timestamp_ms)
        if gesture is None or command is None:
            return None
        result = self.presentation.execute(command)
        if isinstance(result, FocusRequired):
            return self.wait_for_focus(result)
        # Never replay a command automatically after an ambiguous COM error.
        self.gate.confirm(gesture)
        return result

    def run(
        self,
        source: FrameSource,
        output: VideoOutput,
        on_action: Callable[[Gesture, str], None] | None = None,
    ) -> None:
        for frame in source.frames():
            started = time.perf_counter()
            prediction = self.recognizer.predict(frame.pixels, frame.timestamp_ms)
            self.stats.record(prediction, time.perf_counter() - started)
            action = self.handle_prediction(prediction.gesture, frame.timestamp_ms)
            if action is not None and on_action is not None:
                on_action(prediction.gesture, action)
            if not output.show(frame, prediction):
                break
