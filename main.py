import argparse
import math
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import torch

from gesture_recognition import (
    DEFAULT_DETECTOR,
    DEFAULT_WEIGHTS,
    GestureRecognizer,
    download_detector,
)


WINDOW = "Gesture Slide Control"


def show_prediction(frame, label, score, box) -> None:
    if box is not None:
        left, top, right, bottom = box
        cv2.rectangle(frame, (left, top), (right - 1, bottom - 1), (80, 220, 100), 2)
    text = label if score is None else f"{label}  {score:.1%}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(frame, text, (12, 30), font, 0.8, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(frame, text, (12, 30), font, 0.8, (255, 255, 255), 2, cv2.LINE_AA)


def run_video(args: argparse.Namespace, device: torch.device) -> None:
    source = str(args.video) if args.video is not None else args.camera
    capture = cv2.VideoCapture(source)
    recognizer = None
    writer = None
    preview_open = False
    frames = 0
    detected = 0
    processing_seconds = 0.0
    counts = Counter()
    try:
        if not capture.isOpened():
            raise OSError(f"Could not open video source: {source}")
        if not args.detector.is_file() and args.detector == DEFAULT_DETECTOR:
            download_detector()
        recognizer = GestureRecognizer(args.weights, args.detector, device, args.threshold)
        controller = None
        if args.powerpoint:
            from powerpoint_control import PowerPointController

            controller = PowerPointController()
            print("PowerPoint control enabled. Bring the presentation to the foreground.", flush=True)
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            fps = 30.0
        if not args.no_preview:
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
            preview_open = True
        print(f"Source: {source} | Device: {device} | Threshold: {recognizer.threshold:.2f}", flush=True)
        started = time.perf_counter()
        last_timestamp = -1
        while True:
            frame_started = time.perf_counter()
            ok, frame = capture.read()
            if not ok:
                if frames == 0 or args.video is None:
                    raise OSError(f"Could not read a frame from: {source}")
                break

            elapsed = frames / fps if args.video is not None else time.perf_counter() - started
            timestamp = max(last_timestamp + 1, round(elapsed * 1000))
            last_timestamp = timestamp
            inference_started = time.perf_counter()
            label, score, box = recognizer.predict(frame, timestamp)
            processing_seconds += time.perf_counter() - inference_started
            frames += 1
            detected += box is not None
            counts[label] += 1
            if controller is not None:
                action = controller.handle_prediction(label, timestamp)
                if action is not None:
                    print(f"PowerPoint [{label}] {action}", flush=True)

            if preview_open or args.output is not None:
                show_prediction(frame, label, score, box)
            if args.output is not None:
                if writer is None:
                    args.output.parent.mkdir(parents=True, exist_ok=True)
                    height, width = frame.shape[:2]
                    writer = cv2.VideoWriter(
                        str(args.output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
                    )
                    if not writer.isOpened():
                        raise OSError(f"Could not write video to: {args.output}")
                writer.write(frame)

            if preview_open:
                cv2.imshow(WINDOW, frame)
                delay = 1
                if args.video is not None:
                    delay = max(1, round((1 / fps - (time.perf_counter() - frame_started)) * 1000))
                if (cv2.waitKey(delay) & 0xFF) in (ord("q"), 27):
                    break
                try:
                    if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                        break
                except cv2.error:
                    break
    except KeyboardInterrupt:
        print("\nStopped by user.")
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if preview_open:
            cv2.destroyAllWindows()
        if recognizer is not None:
            recognizer.close()

    if frames:
        average_ms = processing_seconds / frames * 1000
        print(f"Frames: {frames} | Hand detected: {detected} | Mean processing: {average_ms:.1f} ms/frame")
        print("Predictions: " + ", ".join(f"{label}={count}" for label, count in sorted(counts.items())))
    if writer is not None:
        print(f"Saved video: {args.output}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Recognize gestures from a webcam or a video file.")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--camera", type=int, default=0, help="Camera index (default: 0).")
    source.add_argument("--video", type=Path, help="Read frames from a video file.")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS, help="Trained .pt file.")
    parser.add_argument("--detector", type=Path, default=DEFAULT_DETECTOR, help="MediaPipe .task file.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--threshold", type=float, help="Override the saved confidence threshold.")
    parser.add_argument("--no-preview", action="store_true", help="Run without opening a preview window.")
    parser.add_argument("--output", type=Path, help="Save the annotated frames to a new .mp4 file.")
    parser.add_argument(
        "--powerpoint", action="store_true",
        help="Control the foreground PowerPoint window on Windows.",
    )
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
    if args.output is not None and (args.output.suffix.lower() != ".mp4" or args.output.exists()):
        parser.error("Output must be a new .mp4 file.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this PyTorch installation.")
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    torch.set_num_threads(min(4, torch.get_num_threads()))
    try:
        run_video(args, device)
    except (OSError, ValueError, RuntimeError, cv2.error) as error:
        parser.exit(1, f"Gesture recognition failed: {error}\n")


if __name__ == "__main__":
    main()
