import argparse
import csv
import hashlib
import json
import math
import random
import shutil
import tempfile
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from urllib.request import urlopen

from PIL import Image


ROOT = Path(__file__).resolve().parent
ARCHIVE_NAME = "hagrid-sample-30k-384p.zip"
ARCHIVE_URL = (
    "https://huggingface.co/datasets/cj-mills/hagrid-sample-30k-384p/"
    f"resolve/main/{ARCHIVE_NAME}"
)
ARCHIVE_SHA256 = "575efb79315ee0de1415bbbacb0ded975ad156cb7c43b1538f27a91c29134861"
COMMANDS = ("one", "peace", "like", "stop")
LABELS = (*COMMANDS, "no_command")
SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class Sample:
    image_id: str
    member: str
    user_id: str
    label: str
    source_gesture: str
    bbox: tuple[float, float, float, float]


def download_archive(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading HaGRID to {path}", flush=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        downloaded = Path(temp) / ARCHIVE_NAME
        with urlopen(ARCHIVE_URL, timeout=90) as response, downloaded.open("wb") as file:
            shutil.copyfileobj(response, file, length=1024 * 1024)
        with downloaded.open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        if digest != ARCHIVE_SHA256:
            raise ValueError(f"HaGRID archive checksum mismatch: {digest}")
        downloaded.replace(path)


def read_samples(archive: zipfile.ZipFile) -> list[Sample]:
    annotation_files = {}
    image_files = []
    for member in sorted(archive.namelist()):
        path = PurePosixPath(member)
        if path.parent.name == "ann_train_val" and path.suffix == ".json":
            annotation_files[path.stem] = member
        if path.parent.parent.name == "hagrid_30k" and path.suffix.lower() == ".jpg":
            image_files.append((path.parent.name.removeprefix("train_val_"), path.stem, member))

    missing = set(COMMANDS) - annotation_files.keys()
    if missing or not image_files:
        raise ValueError(f"Unexpected HaGRID archive layout. Missing annotations: {sorted(missing)}")
    annotations = {
        gesture: json.loads(archive.read(member))
        for gesture, member in annotation_files.items()
    }

    samples = {}
    for gesture, image_id, member in image_files:
        if not image_id.isascii() or not image_id.replace("-", "").isalnum():
            raise ValueError(f"Invalid image ID in archive: {image_id!r}")
        entry = annotations.get(gesture, {}).get(image_id)
        if not entry or not entry.get("user_id"):
            raise ValueError(f"Missing annotation or participant ID for {member}")
        hands = list(zip(entry["labels"], entry["bboxes"], strict=True))
        commands = {label for label, _ in hands if label in COMMANDS}
        if len(commands) > 1:
            continue
        label = next(iter(commands), "no_command")
        candidates = [
            bbox for hand_label, bbox in hands
            if (not commands or hand_label == label)
            and len(bbox) == 4
            and all(math.isfinite(value) for value in bbox)
            and bbox[2] > 0 and bbox[3] > 0
            and bbox[0] < 1 and bbox[1] < 1
            and bbox[0] + bbox[2] > 0 and bbox[1] + bbox[3] > 0
        ]
        if candidates:
            bbox = max(candidates, key=lambda box: box[2] * box[3])
            sample = Sample(image_id, member, entry["user_id"], label, gesture, tuple(bbox))
            previous = samples.setdefault(image_id, sample)
            if (previous.user_id, previous.label) != (sample.user_id, sample.label):
                raise ValueError(f"Conflicting annotations for {image_id}")
    return list(samples.values())


def split_samples(samples: list[Sample], seed: int) -> dict[str, list[Sample]]:
    rng = random.Random(seed)
    users = sorted({sample.user_id for sample in samples})
    rng.shuffle(users)
    train_end = round(len(users) * 0.70)
    val_end = round(len(users) * 0.85)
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
        negatives = by_label[split, "no_command"]
        selected = rng.sample(negatives, min(negative_limit, len(negatives)))
        result[split] = sorted(command_samples + selected, key=lambda sample: sample.image_id)
    return result


def crop_box(
    bbox: tuple[float, float, float, float], size: tuple[int, int]
) -> tuple[int, int, int, int]:
    x, y, width, height = bbox
    image_width, image_height = size
    return (
        max(0, math.floor(x * image_width)),
        max(0, math.floor(y * image_height)),
        min(image_width, math.ceil((x + width) * image_width)),
        min(image_height, math.ceil((y + height) * image_height)),
    )


def write_split(
    archive: zipfile.ZipFile, output: Path, split: str, samples: list[Sample]
) -> dict:
    print(f"{split}: preparing {len(samples)} image pairs", flush=True)
    frames = output / "full" / split
    hands = output / "hand" / split
    frames.mkdir(parents=True)
    hands.mkdir(parents=True)

    with (output / f"{split}.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            ["image_id", "user_id", "label", "source_gesture", "full_path", "hand_path"]
        )
        for sample in samples:
            frame = frames / f"{sample.image_id}.jpg"
            hand = hands / frame.name
            with archive.open(sample.member) as source, frame.open("wb") as target:
                shutil.copyfileobj(source, target)
            with Image.open(frame) as image:
                image.crop(crop_box(sample.bbox, image.size)).convert("RGB").save(hand, quality=95)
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare HaGRID image pairs for gesture classification.")
    parser.add_argument("--archive", type=Path, default=ROOT / "data" / ARCHIVE_NAME)
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "hagrid")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    try:
        if args.output.exists():
            raise ValueError(f"{args.output} already exists. Use --output for a new run.")
        if not args.archive.is_file():
            download_archive(args.archive)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(args.archive) as archive:
            splits = split_samples(read_samples(archive), args.seed)
            with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
                prepared = Path(temp) / "prepared"
                summary = {
                    "seed": args.seed,
                    "labels": LABELS,
                    "splits": {
                        split: write_split(archive, prepared, split, samples)
                        for split, samples in splits.items()
                    },
                }
                (prepared / "summary.json").write_text(
                    json.dumps(summary, indent=2) + "\n", encoding="utf-8"
                )
                prepared.rename(args.output)
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        parser.exit(1, f"HaGRID preparation failed: {exc}\n")
    print(f"Prepared data: {args.output}")


if __name__ == "__main__":
    main()
