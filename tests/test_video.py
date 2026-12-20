import sys
from unittest.mock import Mock, call

import numpy as np
import pytest

from gesture_control import cli as main
from gesture_control.domain.gestures import Gesture, Prediction


@pytest.mark.parametrize("available, expected", [(True, "cuda"), (False, "cpu")])
def test_default_device_follows_cuda_availability(monkeypatch, available, expected):
    monkeypatch.setattr(main.torch.cuda, "is_available", lambda: available)
    assert main.build_parser().parse_args([]).device == expected


def test_explicit_cuda_requires_support(monkeypatch, capsys):
    monkeypatch.setattr(main.torch.cuda, "is_available", lambda: False)
    with pytest.raises(SystemExit) as exc:
        main.build_parser().parse_args(["--device", "cuda"])
    assert exc.value.code == 2
    assert "CUDA is unavailable" in capsys.readouterr().err


@pytest.fixture
def video_source(tmp_path, monkeypatch):
    source = tmp_path / "input.mp4"
    source.touch()
    weights = tmp_path / "model.pt"
    weights.touch()
    detector = tmp_path / "detector.task"
    detector.touch()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "main.py",
            "--video",
            str(source),
            "--weights",
            str(weights),
            "--detector",
            str(detector),
            "--no-preview",
            "--device",
            "cpu",
        ],
    )
    capture = Mock()
    capture.get.return_value = 25.0
    recognizer = Mock()
    detector = Mock()
    monkeypatch.setattr(main, "HandDetector", Mock(return_value=detector))
    monkeypatch.setattr(main, "GestureClassifier", Mock(return_value=Mock(threshold=0.5)))
    monkeypatch.setattr(main.torch, "set_num_threads", Mock())
    monkeypatch.setattr(main.cv2, "VideoCapture", lambda path: capture)
    monkeypatch.setattr(main, "GestureRecognizer", Mock(return_value=recognizer))
    return capture, recognizer, detector


def test_video_timestamps_and_cleanup(video_source, capsys):
    capture, recognizer, detector = video_source
    frame = np.zeros((60, 80, 3), dtype=np.uint8)
    capture.read.side_effect = [(True, frame)] * 3 + [(False, None)]
    recognizer.predict.return_value = Prediction(Gesture.ONE, 0.9, (10, 10, 20, 20))
    main.main()
    assert recognizer.predict.call_args_list == [call(frame, ms) for ms in (0, 40, 80)]
    assert "Frames: 3 | Hand detected: 3" in capsys.readouterr().out
    capture.release.assert_called_once_with()
    detector.close.assert_called_once_with()


def test_empty_video_is_an_error_and_releases_resources(video_source, capsys):
    capture, recognizer, detector = video_source
    capture.read.return_value = (False, None)
    with pytest.raises(SystemExit) as error:
        main.main()
    assert error.value.code == 1
    assert "Could not read a frame" in capsys.readouterr().err
    capture.release.assert_called_once_with()
    detector.close.assert_called_once_with()
    recognizer.predict.assert_not_called()


def test_recording_uses_fallback_fps_and_releases_writer(video_source, tmp_path, monkeypatch):
    capture, recognizer, detector = video_source
    capture.get.return_value = float("nan")
    frame = np.zeros((60, 80, 3), dtype=np.uint8)
    capture.read.side_effect = [(True, frame), (False, None)]
    recognizer.predict.return_value = Prediction(Gesture.ONE, 0.9, (10, 10, 20, 20))
    output = tmp_path / "output.mp4"
    sys.argv.extend(["--output", str(output)])
    writer_factory = Mock()
    monkeypatch.setattr(main.cv2, "VideoWriter", writer_factory)
    main.main()
    assert writer_factory.call_args.args[2:] == (30.0, (80, 60))
    writer_factory.return_value.write.assert_called_once_with(frame)
    assert frame.any()
    writer_factory.return_value.release.assert_called_once_with()


@pytest.mark.parametrize(
    "args, message",
    [
        (["--camera", "-1"], "Camera index"),
        (["--video", "missing.mp4"], "Video not found"),
        (["--weights", "missing.pt"], "Weights not found"),
    ],
)
def test_invalid_arguments_stop_before_opening_camera(args, message, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["main.py", *args])
    capture = Mock()
    monkeypatch.setattr(main.cv2, "VideoCapture", capture)
    with pytest.raises(SystemExit) as error:
        main.main()
    assert error.value.code == 2
    assert message in capsys.readouterr().err
    capture.assert_not_called()
