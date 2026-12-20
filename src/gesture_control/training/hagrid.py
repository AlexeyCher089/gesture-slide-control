import argparse
import csv
import json
import math
import random
import shutil
import tempfile
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import TypedDict

from PIL import Image

from ..config import FULL_VIEW, HAND_VIEW
from ..domain.gestures import LABELS, Gesture
from ..downloads import download_verified
from ..paths import HAGRID_DIR, ROOT
from . import DEFAULT_SEED, SPLITS

ARCHIVE_NAME = "hagrid-sample-30k-384p.zip"
ARCHIVE_URL = (
    f"https://huggingface.co/datasets/cj-mills/hagrid-sample-30k-384p/resolve/main/{ARCHIVE_NAME}"
)
ARCHIVE_SHA256 = "575efb79315ee0de1415bbbacb0ded975ad156cb7c43b1538f27a91c29134861"
DOWNLOAD_TIMEOUT_SECONDS = 90
BOUNDING_BOX_SIZE = 4
ANNOTATIONS_FOLDER = "ann_train_val"
IMAGES_FOLDER = "hagrid_30k"
GESTURE_FOLDER_PREFIX = "train_val_"

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15
HAND_JPEG_QUALITY = 95
COMMANDS = tuple(label for label in LABELS if label != Gesture.NO_COMMAND)


type BoundingBox = tuple[float, float, float, float]


class Annotation(TypedDict):
    user_id: str
    labels: list[str]
    bboxes: list[list[float]]


@dataclass(frozen=True)
class Sample:
    image_id: str
    member: str
    user_id: str
    label: str
    source_gesture: str
    bbox: BoundingBox


def download_archive(path: Path) -> None:
    print(f"Downloading HaGRID to {path}", flush=True)
    download_verified(ARCHIVE_URL, path, ARCHIVE_SHA256, DOWNLOAD_TIMEOUT_SECONDS)


def index_archive(archive: zipfile.ZipFile) -> tuple[dict[str, str], list[tuple[str, str, str]]]:
    annotation_files = {}
    image_files = []
    for member in sorted(archive.namelist()):
        path = PurePosixPath(member)
        if path.parent.name == ANNOTATIONS_FOLDER and path.suffix == ".json":
            annotation_files[path.stem] = member
        if path.parent.parent.name == IMAGES_FOLDER and path.suffix.lower() == ".jpg":
            image_files.append(
                (path.parent.name.removeprefix(GESTURE_FOLDER_PREFIX), path.stem, member)
            )

    missing = set(COMMANDS) - annotation_files.keys()
    if missing or not image_files:
        raise ValueError(
            f"Unexpected HaGRID archive layout. Missing annotations: {sorted(missing)}"
        )
    return annotation_files, image_files


def is_visible(box: list[float]) -> bool:
    if len(box) != BOUNDING_BOX_SIZE or not all(math.isfinite(value) for value in box):
        return False
    x, y, width, height = box
    if width <= 0 or height <= 0:
        return False
    return x < 1 and y < 1 and x + width > 0 and y + height > 0


def select_hand(entry: Annotation) -> tuple[str, BoundingBox] | None:
    hands = list(zip(entry["labels"], entry["bboxes"], strict=True))
    commands = {label for label, _ in hands if label in COMMANDS}
    # A single training image must have one unambiguous target.
    if len(commands) > 1:
        return None
    label = next(iter(commands), Gesture.NO_COMMAND.value)
    candidates = [
        box
        for hand_label, box in hands
        if (not commands or hand_label == label) and is_visible(box)
    ]
    if not candidates:
        return None
    x, y, width, height = max(candidates, key=lambda box: box[2] * box[3])
    return label, (x, y, width, height)


def read_samples(archive: zipfile.ZipFile) -> list[Sample]:
    annotation_files, image_files = index_archive(archive)
    annotations: dict[str, dict[str, Annotation]] = {
        gesture: json.loads(archive.read(member)) for gesture, member in annotation_files.items()
    }

    samples = {}
    for gesture, image_id, member in image_files:
        if not image_id.isascii() or not image_id.replace("-", "").isalnum():
            raise ValueError(f"Invalid image ID in archive: {image_id!r}")
        entry = annotations.get(gesture, {}).get(image_id)
        if not entry or not entry.get("user_id"):
            raise ValueError(f"Missing annotation or participant ID for {member}")
        selection = select_hand(entry)
        if selection is None:
            continue
        label, bbox = selection
        sample = Sample(image_id, member, entry["user_id"], label, gesture, bbox)
        previous = samples.setdefault(image_id, sample)
        if (previous.user_id, previous.label) != (sample.user_id, sample.label):
            raise ValueError(f"Conflicting annotations for {image_id}")
    return list(samples.values())


def split_samples(samples: list[Sample], seed: int) -> dict[str, list[Sample]]:
    rng = random.Random(seed)
    users = sorted({sample.user_id for sample in samples})
    rng.shuffle(users)
    train_end = round(len(users) * TRAIN_RATIO)
    val_end = round(len(users) * (TRAIN_RATIO + VALIDATION_RATIO))
    user_splits = {
        user: split
        for split, group in zip(
            SPLITS, (users[:train_end], users[train_end:val_end], users[val_end:]), strict=True
        )
        for user in group
    }
    by_label = defaultdict(list)
    for sample in samples:
        by_label[user_splits[sample.user_id], sample.label].append(sample)

    result = {}
    for split in SPLITS:
        absent = [label for label in LABELS if not by_label[split, label]]
        if absent:
            raise ValueError(f"{split} has no examples for: {', '.join(absent)}")
        command_samples = [sample for label in COMMANDS for sample in by_label[split, label]]
        negative_limit = max(len(by_label[split, label]) for label in COMMANDS)
        negatives = by_label[split, Gesture.NO_COMMAND.value]
        selected = rng.sample(negatives, min(negative_limit, len(negatives)))
        result[split] = sorted(command_samples + selected, key=lambda sample: sample.image_id)
    return result


def crop_box(bbox: BoundingBox, size: tuple[int, int]) -> tuple[int, int, int, int]:
    x, y, width, height = bbox
    image_width, image_height = size
    return (
        max(0, math.floor(x * image_width)),
        max(0, math.floor(y * image_height)),
        min(image_width, math.ceil((x + width) * image_width)),
        min(image_height, math.ceil((y + height) * image_height)),
    )


def save_image_pair(archive: zipfile.ZipFile, sample: Sample, frame: Path, hand: Path) -> None:
    with archive.open(sample.member) as source, frame.open("wb") as target:
        shutil.copyfileobj(source, target)
    with Image.open(frame) as image:
        image.crop(crop_box(sample.bbox, image.size)).convert("RGB").save(
            hand, quality=HAND_JPEG_QUALITY
        )


def write_split(archive: zipfile.ZipFile, output: Path, split: str, samples: list[Sample]) -> dict:
    print(f"{split}: preparing {len(samples)} image pairs", flush=True)
    frames = output / FULL_VIEW / split
    hands = output / HAND_VIEW / split
    frames.mkdir(parents=True)
    hands.mkdir(parents=True)

    with (output / f"{split}.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "image_id",
                "user_id",
                "label",
                "source_gesture",
                f"{FULL_VIEW}_path",
                f"{HAND_VIEW}_path",
            ]
        )
        for sample in samples:
            frame = frames / f"{sample.image_id}.jpg"
            hand = hands / frame.name
            save_image_pair(archive, sample, frame, hand)
            writer.writerow(
                [
                    sample.image_id,
                    sample.user_id,
                    sample.label,
                    sample.source_gesture,
                    frame.relative_to(output).as_posix(),
                    hand.relative_to(output).as_posix(),
                ]
            )

    counts = Counter(sample.label for sample in samples)
    return {
        "participants": len({sample.user_id for sample in samples}),
        "images": len(samples),
        "labels": {label: counts[label] for label in LABELS},
    }


def prepare_dataset(archive_path: Path, output: Path, seed: int) -> None:
    if output.exists():
        raise ValueError(f"{output} already exists. Use --output for a new run.")
    if not archive_path.is_file():
        download_archive(archive_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path) as archive:
        splits = split_samples(read_samples(archive), seed)
        with tempfile.TemporaryDirectory(dir=output.parent) as temp:
            prepared = Path(temp) / "prepared"
            summary = {
                "seed": seed,
                "labels": LABELS,
                "splits": {
                    split: write_split(archive, prepared, split, samples)
                    for split, samples in splits.items()
                },
            }
            (prepared / "summary.json").write_text(
                json.dumps(summary, indent=2) + "\n", encoding="utf-8"
            )
            prepared.rename(output)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare HaGRID image pairs for gesture classification."
    )
    parser.add_argument("--archive", type=Path, default=ROOT / "data" / ARCHIVE_NAME)
    parser.add_argument("--output", type=Path, default=HAGRID_DIR)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    try:
        prepare_dataset(args.archive, args.output, args.seed)
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        parser.exit(1, f"HaGRID preparation failed: {exc}\n")
    print(f"Prepared data: {args.output}")


if __name__ == "__main__":
    main()
