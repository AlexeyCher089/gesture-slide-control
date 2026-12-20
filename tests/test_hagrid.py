import csv
import json
import sys
from io import BytesIO
from zipfile import ZipFile

import pytest
from PIL import Image

from gesture_control.training import hagrid
from gesture_control.training.dataset import GestureDataset


@pytest.mark.parametrize(
    "bbox, expected",
    [
        ((0.25, 0.5, 0.5, 0.25), (50, 50, 150, 75)),
        ((-0.1, -0.1, 1.2, 1.2), (0, 0, 200, 100)),
        ((0.123, 0.125, 0.25, 0.25), (24, 12, 75, 38)),
    ],
)
def test_crop_converts_relative_box_to_pixels(bbox, expected):
    assert hagrid.crop_box(bbox, (200, 100)) == expected


@pytest.fixture
def samples():
    return [
        hagrid.Sample(f"{user}-{label}", "image.jpg", str(user), label, label, (0, 0, 1, 1))
        for user in range(20)
        for label in hagrid.LABELS
    ]


def test_each_person_belongs_to_one_split(samples):
    splits = hagrid.split_samples(samples, seed=42)
    users = {name: {s.user_id for s in group} for name, group in splits.items()}
    assert {name: len(ids) for name, ids in users.items()} == {"train": 14, "val": 3, "test": 3}
    assert users["train"].isdisjoint(users["val"])
    assert users["train"].isdisjoint(users["test"])
    assert users["val"].isdisjoint(users["test"])
    assert {s for group in splits.values() for s in group} == set(samples)


def test_same_seed_reproduces_split(samples):
    assert hagrid.split_samples(samples, seed=42) == hagrid.split_samples(samples, seed=42)


def test_missing_class_is_reported(samples):
    without_stop = [s for s in samples if s.label != "stop"]
    with pytest.raises(ValueError, match="no examples for: stop"):
        hagrid.split_samples(without_stop, seed=42)


def make_archive(path):
    image = BytesIO()
    Image.new("RGB", (40, 20), "white").save(image, "JPEG")
    with ZipFile(path, "w") as archive:
        for gesture in ("one", "peace", "like", "stop", "fist"):
            annotations = {}
            for user in range(20):
                image_id = f"{gesture}-{user}"
                annotations[image_id] = {
                    "user_id": str(user),
                    "labels": [gesture],
                    "bboxes": [[0.25, 0.25, 0.5, 0.5]],
                }
                archive.writestr(f"hagrid_30k/train_val_{gesture}/{image_id}.jpg", image.getvalue())
            archive.writestr(f"ann_train_val/{gesture}.json", json.dumps(annotations))


def test_prepare_creates_paired_images_and_training_csv(tmp_path, monkeypatch):
    archive = tmp_path / "sample.zip"
    output = tmp_path / "prepared"
    make_archive(archive)
    args = ["prepare_hagrid.py", "--archive", str(archive), "--output", str(output)]
    monkeypatch.setattr(sys, "argv", args)
    hagrid.main()

    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert summary["splits"]["train"]["images"] == 70
    with (output / "test.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 15
    neutral = next(row for row in rows if row["source_gesture"] == "fist")
    assert neutral["label"] == "no_command"
    with Image.open(output / neutral["full_path"]) as full:
        assert full.size == (40, 20)
    with Image.open(output / neutral["hand_path"]) as hand:
        assert hand.size == (20, 10)

    full_dataset = GestureDataset(output, "test", "full")
    hand_dataset = GestureDataset(output, "test", "hand")
    assert len(full_dataset) == len(hand_dataset) == len(rows)
    full_tensor, full_label = full_dataset[0]
    hand_tensor, hand_label = hand_dataset[0]
    assert full_tensor.shape == hand_tensor.shape == (3, 224, 224)
    assert full_label == hand_label == hagrid.LABELS.index(rows[0]["label"])


@pytest.mark.parametrize(
    "box",
    [
        [0, 0, 1],
        [0, 0, float("nan"), 1],
        [0, 0, 0, 1],
        [1.1, 0, 0.1, 0.2],
        [-0.5, 0, 0.2, 0.2],
    ],
)
def test_invalid_or_invisible_hand_is_excluded(box):
    entry = {"user_id": "1", "labels": ["one"], "bboxes": [box]}
    assert hagrid.select_hand(entry) is None


def test_largest_matching_hand_wins_over_neutral_hand():
    entry = {
        "user_id": "1",
        "labels": ["fist", "one", "one"],
        "bboxes": [[0, 0, 1, 1], [0, 0, 0.2, 0.2], [0.4, 0, 0.5, 0.5]],
    }
    assert hagrid.select_hand(entry) == ("one", (0.4, 0, 0.5, 0.5))


def test_ambiguous_commands_are_excluded(tmp_path):
    path = tmp_path / "sample.zip"
    entry = {
        "labels": ["one", "peace"],
        "user_id": "1",
        "bboxes": [[0, 0, 0.5, 1], [0.5, 0, 0.5, 1]],
    }
    with ZipFile(path, "w") as archive:
        archive.writestr("hagrid_30k/train_val_one/1.jpg", b"")
        archive.writestr("ann_train_val/one.json", json.dumps({"1": entry}))
        for label in ("peace", "like", "stop"):
            archive.writestr(f"ann_train_val/{label}.json", "{}")
        assert hagrid.read_samples(archive) == []
