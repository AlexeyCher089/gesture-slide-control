import pytest

from gesture_control.domain.gesture_gate import GestureGate
from gesture_control.domain.gestures import Gesture


@pytest.mark.parametrize(
    "label, hold_ms", [("one", 250), ("peace", 250), ("like", 250), ("stop", 900)]
)
def test_fires_once_at_hold_boundary(label, hold_ms):
    gate = GestureGate()
    start = 1000
    assert gate.update(label, start) is None
    if label == "stop":
        assert gate.update(label, start + 450) is None
    assert gate.update(label, start + hold_ms - 1) is None
    assert gate.update(label, start + hold_ms) == label
    gate.confirm(Gesture(label))
    assert gate.update(label, start + hold_ms + 100) is None
    assert gate.update(label, start + 3000) is None


def test_change_of_gesture_restarts_timer():
    gate = GestureGate()
    assert gate.update("one", 0) is None
    assert gate.update("peace", 200) is None
    assert gate.update("peace", 250) is None
    assert gate.update("peace", 450) == "peace"


def test_different_command_does_not_require_neutral_pause():
    gate = GestureGate()
    gate.update("one", 0)
    assert gate.update("one", 250) == "one"
    gate.confirm(Gesture.ONE)
    assert gate.update("peace", 300) is None
    assert gate.update("peace", 550) == "peace"


@pytest.mark.parametrize("pause_ms, expected", [(249, None), (250, "one")])
def test_repeat_requires_neutral_pause(pause_ms, expected):
    gate = GestureGate()
    gate.update("one", 0)
    assert gate.update("one", 250) == "one"
    gate.confirm(Gesture.ONE)
    assert gate.update("no_command", 300) is None
    assert gate.update("no_command", 300 + pause_ms) is None
    assert gate.update("one", 600) is None
    assert gate.update("one", 850) == expected


def test_unknown_gesture_is_neutral():
    gate = GestureGate()
    assert gate.update("unknown", 0) is None
    assert gate.update("unknown", 1000) is None


@pytest.mark.parametrize("gesture", ["one", "stop"])
def test_stalled_camera_requires_new_hold(gesture):
    gate = GestureGate()
    assert gate.update(gesture, 0) is None
    assert gate.update(gesture, 5000) is None
    if gesture == "stop":
        assert gate.update(gesture, 5450) is None
        assert gate.update(gesture, 5900) == gesture
    else:
        assert gate.update(gesture, 5250) == gesture


def test_stall_does_not_repeat_an_executed_command():
    gate = GestureGate()
    gate.update("one", 0)
    assert gate.update("one", 250) == "one"
    gate.confirm(Gesture.ONE)
    assert gate.update("one", 5000) is None
    assert gate.update("one", 5250) is None
