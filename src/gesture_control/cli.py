import argparse
import sys
from contextlib import ExitStack, closing
from pathlib import Path

import cv2
import torch

from .application.interfaces import Presentation
from .application.recognition_service import RecognitionService, Statistics
from .arguments import add_device_argument
from .config import MS_PER_SECOND
from .domain.gestures import Gesture
from .infrastructure.camera import open_camera
from .infrastructure.classifier import GestureClassifier, GestureRecognizer
from .infrastructure.hand_detector import HandDetector, download_detector
from .infrastructure.preview import VIDEO_EXTENSION, Preview
from .paths import DEFAULT_DETECTOR, DEFAULT_WEIGHTS

DEFAULT_CAMERA_INDEX = 0
MAX_INFERENCE_THREADS = 4


def print_statistics(stats: Statistics) -> None:
    if not stats.frames:
        return
    average_ms = stats.processing_seconds / stats.frames * MS_PER_SECOND
    print(
        f"Frames: {stats.frames} | Hand detected: {stats.detected} | "
        f"Mean processing: {average_ms:.1f} ms/frame"
    )
    counts = sorted(stats.counts.items())
    print("Predictions: " + ", ".join(f"{label}={count}" for label, count in counts))


def connect_powerpoint() -> Presentation:
    from .infrastructure.powerpoint import PowerPointController

    print("PowerPoint control enabled. Bring the presentation to the foreground.", flush=True)
    return PowerPointController()


def print_action(gesture: Gesture, message: str) -> None:
    print(f"PowerPoint [{gesture}] {message}", flush=True)


def run_video(args: argparse.Namespace, device: torch.device) -> None:
    source = args.video if args.video is not None else args.camera
    with ExitStack() as resources:
        camera = resources.enter_context(open_camera(source))
        if args.detector == DEFAULT_DETECTOR and not args.detector.is_file():
            download_detector()

        classifier = GestureClassifier(args.weights, device, args.threshold)
        controller = connect_powerpoint() if args.powerpoint else None
        detector = resources.enter_context(closing(HandDetector(args.detector)))
        preview = Preview(not args.no_preview, args.output, camera.fps, camera.is_video)
        resources.callback(preview.close)

        recognizer = GestureRecognizer(detector, classifier)
        service = RecognitionService(recognizer, controller)
        print(
            f"Source: {source} | Device: {device} | Threshold: {classifier.threshold:.2f}",
            flush=True,
        )
        try:
            service.run(camera, preview, on_action=print_action)
        except KeyboardInterrupt:
            print("\nStopped by user.")

    print_statistics(service.stats)
    if preview.writer is not None:
        print(f"Saved video: {args.output}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Recognize gestures from a webcam or a video file."
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--camera",
        type=int,
        default=DEFAULT_CAMERA_INDEX,
        help="Camera index (default: %(default)s).",
    )
    source.add_argument("--video", type=Path, help="Read frames from a video file.")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS, help="Trained .pt file.")
    parser.add_argument(
        "--detector", type=Path, default=DEFAULT_DETECTOR, help="MediaPipe .task file."
    )
    add_device_argument(parser)
    parser.add_argument("--threshold", type=float, help="Override the saved confidence threshold.")
    parser.add_argument(
        "--no-preview", action="store_true", help="Run without opening a preview window."
    )
    parser.add_argument(
        "--output", type=Path, help=f"Save the annotated frames to a new {VIDEO_EXTENSION} file."
    )
    parser.add_argument(
        "--powerpoint",
        action="store_true",
        help="Control the foreground PowerPoint window on Windows.",
    )
    return parser


def parse_arguments(parser: argparse.ArgumentParser) -> argparse.Namespace:
    args = parser.parse_args()
    if args.powerpoint and sys.platform != "win32":
        parser.error("PowerPoint control is available on Windows.")
    if args.video is not None and not args.video.is_file():
        parser.error(f"Video not found: {args.video}")
    if args.camera < 0:
        parser.error("Camera index must be non-negative.")
    if not args.weights.is_file():
        parser.error(f"Weights not found: {args.weights}")
    if args.detector != DEFAULT_DETECTOR and not args.detector.is_file():
        parser.error(f"Hand detector not found: {args.detector}")
    if args.threshold is not None and not 0 <= args.threshold <= 1:
        parser.error("Threshold must be between 0 and 1.")
    if args.output is not None and (
        args.output.suffix.lower() != VIDEO_EXTENSION or args.output.exists()
    ):
        parser.error(f"Output must be a new {VIDEO_EXTENSION} file.")
    return args


def main() -> None:
    parser = build_parser()
    args = parse_arguments(parser)
    device = torch.device(args.device)
    torch.set_num_threads(min(MAX_INFERENCE_THREADS, torch.get_num_threads()))
    try:
        run_video(args, device)
    except (OSError, ValueError, RuntimeError, cv2.error) as error:
        parser.exit(1, f"Gesture recognition failed: {error}\n")
