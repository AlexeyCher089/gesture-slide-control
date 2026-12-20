import sys
from unittest.mock import Mock, call

import pytest

if sys.platform != "win32":
    pytest.skip("PowerPoint integration requires pywin32", allow_module_level=True)

from gesture_control.application.recognition_service import RecognitionService
from gesture_control.domain.commands import Command
from gesture_control.infrastructure import powerpoint as ppt


@pytest.fixture
def application(monkeypatch):
    app = Mock()
    monkeypatch.setattr(ppt.win32com.client, "GetActiveObject", lambda name: app)
    monkeypatch.setattr(ppt.win32gui, "GetForegroundWindow", lambda: 1)
    monkeypatch.setattr(ppt.win32gui, "GetClassName", lambda handle: "screenClass")
    app.SlideShowWindows.Count = 1
    show = app.SlideShowWindows.Item.return_value
    show.View.Slide.SlideIndex = 2
    slides = show.Presentation.Slides
    slides.Count = 4
    slides.Item.return_value.SlideShowTransition.Hidden = False
    return app


@pytest.mark.parametrize("gesture, target", [("one", 3), ("peace", 1)])
def test_sequence_moves_exactly_one_slide(application, gesture, target):
    controller = RecognitionService(Mock(), ppt.PowerPointController())
    view = application.SlideShowWindows.Item.return_value.View
    controller.handle_prediction(gesture, 0)
    controller.handle_prediction(gesture, 249)
    view.GotoSlide.assert_not_called()
    controller.handle_prediction(gesture, 250)
    controller.handle_prediction(gesture, 900)
    view.GotoSlide.assert_called_once_with(target)


@pytest.mark.parametrize("current, command", [(1, Command.PREVIOUS_SLIDE), (4, Command.NEXT_SLIDE)])
def test_no_wrap_at_presentation_edges(application, current, command):
    show = application.SlideShowWindows.Item.return_value
    show.View.Slide.SlideIndex = current
    ppt.PowerPointController().execute(command)
    show.View.GotoSlide.assert_not_called()
    show.Presentation.Slides.Item.assert_not_called()


def test_skips_hidden_slide(application):
    show = application.SlideShowWindows.Item.return_value
    slides = show.Presentation.Slides
    slides.Item.side_effect = lambda index: Mock(**{"SlideShowTransition.Hidden": index == 3})
    ppt.PowerPointController().execute(Command.NEXT_SLIDE)
    assert slides.Item.call_args_list == [call(3), call(4)]
    show.View.GotoSlide.assert_called_once_with(4)


def test_stop_exits_show(application):
    ppt.PowerPointController().execute(Command.END_SHOW)
    application.SlideShowWindows.Item.return_value.View.Exit.assert_called_once_with()


def test_only_active_show_moves_when_multiple_presentations_are_open(application):
    first = Mock(Active=False)
    second = Mock(Active=True)
    second.View.Slide.SlideIndex = 1
    second.Presentation.Slides.Count = 2
    second.Presentation.Slides.Item.return_value.SlideShowTransition.Hidden = False
    application.SlideShowWindows.Count = 2
    application.SlideShowWindows.Item.side_effect = {1: first, 2: second}.__getitem__

    ppt.PowerPointController().execute(Command.NEXT_SLIDE)

    first.View.GotoSlide.assert_not_called()
    second.View.GotoSlide.assert_called_once_with(2)


def test_no_active_show_leaves_presentations_open(application):
    first, second = Mock(Active=False), Mock(Active=False)
    application.SlideShowWindows.Count = 2
    application.SlideShowWindows.Item.side_effect = {1: first, 2: second}.__getitem__

    ppt.PowerPointController().execute(Command.END_SHOW)

    first.View.Exit.assert_not_called()
    second.View.Exit.assert_not_called()


def test_start_uses_selected_slide(application, monkeypatch):
    monkeypatch.setattr(ppt.win32gui, "GetClassName", lambda handle: "PPTFrameClass")
    application.Windows.Count = 1
    application.SlideShowWindows.Count = 0
    window = application.ActiveWindow
    window.View.Slide.SlideIndex = 3
    start = window.Presentation.SlideShowSettings.Run
    start.return_value.View.Slide.SlideIndex = 1
    ppt.PowerPointController().execute(Command.START_SHOW)
    start.assert_called_once_with()
    start.return_value.View.GotoSlide.assert_called_once_with(3)


@pytest.mark.parametrize("command", list(Command))
def test_background_presentation_is_untouched(application, monkeypatch, command):
    monkeypatch.setattr(ppt.win32gui, "GetClassName", lambda handle: "OtherWindow")
    application.Windows.Count = 1
    ppt.PowerPointController().execute(command)
    view = application.SlideShowWindows.Item.return_value.View
    view.GotoSlide.assert_not_called()
    view.Exit.assert_not_called()
    application.ActiveWindow.Presentation.SlideShowSettings.Run.assert_not_called()


def test_missing_powerpoint_returns_hint(application, monkeypatch):
    unavailable = Mock(side_effect=ppt.com_error(-1, "Unavailable", None, None))
    monkeypatch.setattr(ppt.win32com.client, "GetActiveObject", unavailable)
    assert "Open a presentation" in ppt.PowerPointController().execute(Command.START_SHOW)


def test_focus_return_requires_a_fresh_hold(application, monkeypatch):
    service = RecognitionService(Mock(), ppt.PowerPointController())
    view = application.SlideShowWindows.Item.return_value.View
    window = "OtherWindow"
    monkeypatch.setattr(ppt.win32gui, "GetClassName", lambda handle: window)
    for timestamp in (0, 250, 500, 750):
        service.handle_prediction("one", timestamp)
    window = "screenClass"
    service.handle_prediction("one", 800)
    service.handle_prediction("one", 1049)
    view.GotoSlide.assert_not_called()
    for timestamp in (1050, 1300, 1550):
        service.handle_prediction("one", timestamp)
    view.GotoSlide.assert_called_once_with(3)
