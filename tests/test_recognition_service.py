from unittest.mock import Mock, call

import numpy as np
import pytest

from gesture_control.application.interfaces import FocusRequired, Frame
from gesture_control.application.recognition_service import RecognitionService
from gesture_control.domain.commands import Command
from gesture_control.domain.gestures import Gesture, Prediction


@pytest.mark.parametrize(
    "gesture, command",
    [
        (Gesture.ONE, Command.NEXT_SLIDE),
        (Gesture.PEACE, Command.PREVIOUS_SLIDE),
        (Gesture.LIKE, Command.START_SHOW),
        (Gesture.STOP, Command.END_SHOW),
    ],
)
def test_held_gesture_dispatches_one_command(gesture, command):
    presentation = Mock()
    presentation.focus_issue.return_value = None
    presentation.execute.return_value = "done"
    recognizer = Mock()
    recognizer.predict.return_value = Prediction(gesture, 0.95, (0, 0, 10, 10))
    pixels = np.zeros((10, 10, 3), dtype=np.uint8)
    source = Mock()
    source.frames.return_value = iter(Frame(pixels, ms, 0) for ms in (0, 450, 900, 1350))
    output = Mock()
    output.show.return_value = True
    service = RecognitionService(recognizer, presentation)

    on_action = Mock()
    service.run(source, output, on_action=on_action)

    presentation.execute.assert_called_once_with(command)
    on_action.assert_called_once_with(gesture, "done")
    assert service.stats.counts == {gesture: 4}
    assert service.stats.detected == 4
    assert output.show.call_count == 4


def test_closing_preview_stops_reading_and_neutral_frames_do_not_trigger_commands():
    pixels = np.zeros((10, 10, 3), dtype=np.uint8)
    source = Mock()
    source.frames.return_value = iter(Frame(pixels, ms, 0) for ms in (0, 250, 500))
    output = Mock()
    output.show.side_effect = [True, False]
    presentation = Mock()
    recognizer = Mock()
    recognizer.predict.return_value = Prediction(Gesture.NO_COMMAND)

    RecognitionService(recognizer, presentation).run(source, output)

    assert recognizer.predict.call_args_list == [call(pixels, 0), call(pixels, 250)]
    presentation.execute.assert_not_called()


def test_focus_lost_during_dispatch_does_not_consume_gesture():
    presentation = Mock()
    presentation.focus_issue.return_value = None
    presentation.execute.side_effect = [FocusRequired("Focus lost"), "done"]
    service = RecognitionService(Mock(), presentation)
    assert service.handle_prediction("one", 0) is None
    assert service.handle_prediction("one", 250) == "Focus lost"
    assert service.handle_prediction("one", 300) is None
    assert service.handle_prediction("one", 549) is None
    assert service.handle_prediction("one", 550) == "done"
    assert service.handle_prediction("one", 850) is None
    assert presentation.execute.call_count == 2
