import csv
import json
import sys

import pytest
import torch
from PIL import Image
from torch import nn

from gesture_control.training import dataset
from gesture_control.training import trainer as training


class TinyClassifier(nn.Module):
    """Keep the training loop real without downloading ImageNet weights."""

    def __init__(self):
        super().__init__()
        self.classifier = nn.Sequential(nn.Linear(3, 5))

    def forward(self, images):
        return self.classifier(images.mean(dim=(2, 3)))


def make_dataset(folder):
    for split in ("train", "val", "test"):
        with (folder / f"{split}.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["label", "full_path", "hand_path"])
            for index, label in enumerate(training.LABELS):
                path = folder / f"{split}-{label}.png"
                Image.new("RGB", (16, 16), (50 * index, 100, 0)).save(path)
                writer.writerow([label, path.name, path.name])


@pytest.mark.parametrize("rate", ["nan", "inf", "-inf", "0"])
def test_invalid_learning_rate_is_rejected_before_training(rate, tmp_path, monkeypatch, capsys):
    make_dataset(tmp_path)
    args = ["train_gestures.py", "--data", str(tmp_path), "--output", str(tmp_path / "run")]
    monkeypatch.setattr(sys, "argv", [*args, f"--lr={rate}"])
    with pytest.raises(SystemExit) as error:
        training.parse_config()
    assert error.value.code == 2
    assert "learning rate" in capsys.readouterr().err


def test_one_epoch_saves_both_models_and_matching_reports(tmp_path, monkeypatch):
    make_dataset(tmp_path)
    output = tmp_path / "results"
    monkeypatch.setattr(training, "create_model", lambda classes, weights: TinyClassifier())
    monkeypatch.setattr(dataset, "IMAGE_SIZE", (16, 16))
    monkeypatch.setattr(training, "IMAGE_SIZE", (16, 16))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_gestures.py",
            "--data",
            str(tmp_path),
            "--output",
            str(output),
            "--epochs",
            "1",
            "--workers",
            "0",
            "--device",
            "cpu",
        ],
    )
    training.main()

    report = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    with (output / "comparison.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert [row["view"] for row in rows] == ["full", "hand"]
    for row in rows:
        result = report["models"][row["view"]]
        assert result["best_epoch"] == 1
        assert len(result["history"]) == 1
        assert float(row["macro_f1"]) == result["test"]["macro_f1"]
        checkpoint = torch.load(output / result["checkpoint"], weights_only=True)
        assert checkpoint["view"] == row["view"]
        assert checkpoint["labels"] == list(training.LABELS)
        assert checkpoint["threshold"] == float(row["threshold"])
        TinyClassifier().load_state_dict(checkpoint["state_dict"])
