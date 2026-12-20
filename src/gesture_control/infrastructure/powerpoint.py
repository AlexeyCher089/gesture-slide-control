from typing import Any

import win32com.client
import win32gui
from pywintypes import com_error

from ..application.interfaces import FocusRequired
from ..domain.commands import Command

POWERPOINT_PROG_ID = "PowerPoint.Application"
EDITOR_WINDOW_CLASS = "PPTFrameClass"
SLIDESHOW_WINDOW_CLASS = "screenClass"
NEXT_SLIDE_STEP = 1
PREVIOUS_SLIDE_STEP = -1


def active_show(application: Any) -> Any | None:
    windows = application.SlideShowWindows
    if windows.Count == 1:
        return windows.Item(1)
    for index in range(1, windows.Count + 1):
        window = windows.Item(index)
        if window.Active:
            return window
    return None


def move_slide(show: Any, direction: int) -> str:
    view = show.View
    current = view.Slide.SlideIndex
    slides = show.Presentation.Slides
    target = current + direction
    while 1 <= target <= slides.Count:
        if not slides.Item(target).SlideShowTransition.Hidden:
            view.GotoSlide(target)
            return f"Slide {current} -> {target}."
        target += direction
    return f"No further slide in that direction (slide {current})."


def start_show(application: Any) -> str:
    if not application.Windows.Count:
        return "Open a presentation in desktop PowerPoint."
    window = application.ActiveWindow
    presentation = window.Presentation
    windows = application.SlideShowWindows
    shows = (windows.Item(index) for index in range(1, windows.Count + 1))
    if any(show.Presentation.FullName == presentation.FullName for show in shows):
        return "This presentation is already showing."
    slide = window.View.Slide.SlideIndex
    show = presentation.SlideShowSettings.Run()
    if show.View.Slide.SlideIndex != slide:
        show.View.GotoSlide(slide)
    return f"Slide show started at slide {slide}."


def control_show(show: Any, command: Command) -> str:
    if command == Command.END_SHOW:
        show.View.Exit()
        return "Slide show ended."
    if command == Command.NEXT_SLIDE:
        return move_slide(show, NEXT_SLIDE_STEP)
    if command == Command.PREVIOUS_SLIDE:
        return move_slide(show, PREVIOUS_SLIDE_STEP)
    raise ValueError(f"Unknown presentation command: {command}")


class PowerPointController:
    def focus_issue(self, command: Command) -> FocusRequired | None:
        try:
            foreground = win32gui.GetForegroundWindow()
            window_class = win32gui.GetClassName(foreground) if foreground else ""
        except win32gui.error:
            return FocusRequired("Cannot determine the active PowerPoint window.")
        if command == Command.START_SHOW:
            if window_class != EDITOR_WINDOW_CLASS:
                return FocusRequired(
                    "Bring the presentation editor to the foreground to start the show."
                )
        elif window_class != SLIDESHOW_WINDOW_CLASS:
            return FocusRequired("Bring the slide show window to the foreground.")
        return None

    def execute(self, command: Command) -> str | FocusRequired:
        try:
            application = win32com.client.GetActiveObject(POWERPOINT_PROG_ID)
        except com_error:
            return "Open a presentation in desktop PowerPoint."

        try:
            # Focus can change while the COM connection is being established.
            issue = self.focus_issue(command)
            if issue is not None:
                return issue
            if command == Command.START_SHOW:
                return start_show(application)

            show = active_show(application)
            if show is None:
                return FocusRequired("Bring the slide show window to the foreground.")
            return control_show(show, command)
        except (com_error, win32gui.error) as error:
            return f"PowerPoint could not complete {command}: {error}"
