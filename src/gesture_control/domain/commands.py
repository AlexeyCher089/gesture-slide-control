from enum import StrEnum

from .gestures import Gesture


class Command(StrEnum):
    NEXT_SLIDE = "next_slide"
    PREVIOUS_SLIDE = "previous_slide"
    START_SHOW = "start_show"
    END_SHOW = "end_show"


GESTURE_COMMANDS = {
    Gesture.ONE: Command.NEXT_SLIDE,
    Gesture.PEACE: Command.PREVIOUS_SLIDE,
    Gesture.LIKE: Command.START_SHOW,
    Gesture.STOP: Command.END_SHOW,
}
