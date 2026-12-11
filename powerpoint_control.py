import win32com.client
import win32gui
from pywintypes import com_error


HOLD_MS = {"like": 250, "one": 250, "peace": 250, "stop": 900, "no_command": 250}


class GestureGate:
    def __init__(self) -> None:
        self.candidate = None
        self.candidate_since = 0
        self.held = None

    def update(self, label: str, timestamp_ms: int) -> str | None:
        if label not in HOLD_MS:
            label = "no_command"
        if label != self.candidate:
            self.candidate = label
            self.candidate_since = timestamp_ms
        if timestamp_ms - self.candidate_since < HOLD_MS[label]:
            return None
        if label == "no_command":
            self.held = None
        elif label != self.held:
            self.held = label
            return label
        return None


class PowerPointController:
    def __init__(self) -> None:
        self.gate = GestureGate()

    def handle_prediction(self, label: str, timestamp_ms: int) -> str | None:
        gesture = self.gate.update(label, timestamp_ms)
        if gesture is None:
            return None
        return self.execute(gesture)

    def execute(self, gesture: str) -> str:
        try:
            application = win32com.client.GetActiveObject("PowerPoint.Application")
        except com_error:
            return "Open a presentation in desktop PowerPoint."

        try:
            foreground = win32gui.GetForegroundWindow()
            window_class = win32gui.GetClassName(foreground) if foreground else ""
            windows = application.SlideShowWindows
            shows = [windows.Item(index) for index in range(1, windows.Count + 1)]
            if gesture == "like":
                return self.start_show(application, shows, window_class)

            if window_class != "screenClass":
                return "Bring the slide show window to the foreground."
            show = (
                shows[0] if len(shows) == 1
                else next((window for window in shows if window.Active), None)
            )
            if show is None:
                return "Bring the slide show window to the foreground."
            view = show.View
            if gesture == "stop":
                view.Exit()
                return "Slide show ended."

            direction = 1 if gesture == "one" else -1
            current = view.Slide.SlideIndex
            target = current + direction
            slides = show.Presentation.Slides
            while 1 <= target <= slides.Count:
                if not slides.Item(target).SlideShowTransition.Hidden:
                    view.GotoSlide(target)
                    return f"Slide {current} -> {target}."
                target += direction
            return f"No further slide in that direction (slide {current})."
        except (com_error, win32gui.error) as error:
            return f"PowerPoint could not complete {gesture}: {error}"

    @staticmethod
    def start_show(application, shows, window_class: str) -> str:
        if not application.Windows.Count:
            return "Open a presentation in desktop PowerPoint."
        if window_class != "PPTFrameClass":
            return "Bring the presentation editor to the foreground to start the show."
        window = application.ActiveWindow
        presentation = window.Presentation
        if any(show.Presentation.FullName == presentation.FullName for show in shows):
            return "This presentation is already showing."
        slide = window.View.Slide.SlideIndex
        show = presentation.SlideShowSettings.Run()
        if show.View.Slide.SlideIndex != slide:
            show.View.GotoSlide(slide)
        return f"Slide show started at slide {slide}."
