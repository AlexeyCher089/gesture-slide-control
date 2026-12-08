import argparse
import csv
import json
import multiprocessing
import random
from pathlib import Path

import torch
import torchvision
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

from prepare_hagrid import LABELS, ROOT, SPLITS


WEIGHTS = MobileNet_V3_Small_Weights.DEFAULT
IMAGE_SIZE = (224, 224)
NORMALIZATION = WEIGHTS.transforms()
NO_COMMAND = LABELS.index("no_command")
LABEL_IDS = {label: index for index, label in enumerate(LABELS)}


class GestureDataset(Dataset):
    def __init__(self, data_dir: Path, split: str, view: str):
        steps = [transforms.Resize(IMAGE_SIZE, antialias=True)]
        if split == "train":
            steps.append(transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15))
        steps.extend([
            transforms.ToTensor(),
            transforms.Normalize(NORMALIZATION.mean, NORMALIZATION.std),
        ])
        self.transform = transforms.Compose(steps)
        with (data_dir / f"{split}.csv").open(encoding="utf-8", newline="") as file:
            self.samples = [
                (data_dir / row[f"{view}_path"], LABEL_IDS[row["label"]])
                for row in csv.DictReader(file)
            ]
        if not self.samples:
            raise ValueError(f"{split}.csv contains no samples")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, label = self.samples[index]
        with Image.open(path) as image:
            return self.transform(image.convert("RGB")), label


def train_epoch(model, loader, optimizer, loss_fn, device, use_bfloat16):
    model.train()
    loss_sum = torch.zeros((), device=device)
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bfloat16):
            loss = loss_fn(model(images), labels)
        loss.backward()
        optimizer.step()
        loss_sum += loss.detach() * len(labels)
    return loss_sum.item() / len(loader.dataset)


@torch.inference_mode()
def predict(model, loader, device):
    model.eval()
    scores = []
    targets = []
    for images, labels in loader:
        scores.append(model(images.to(device, non_blocking=True)).softmax(dim=1).cpu())
        targets.append(labels)
    return torch.cat(scores), torch.cat(targets)


def measure(scores: torch.Tensor, targets: torch.Tensor, threshold: float) -> dict:
    confidence, predicted = scores.max(dim=1)
    predicted = predicted.masked_fill(confidence < threshold, NO_COMMAND)
    # Rows are true classes and columns are predicted classes.
    classes = len(LABELS)
    confusion = torch.bincount(
        targets * classes + predicted, minlength=classes**2
    ).reshape(classes, classes)
    correct = confusion.diag()
    actual = confusion.sum(dim=1)
    selected = confusion.sum(dim=0)
    precision = correct / selected.clamp_min(1)
    recall = correct / actual.clamp_min(1)
    f1 = 2 * correct / (actual + selected).clamp_min(1)
    false_commands = int(actual[NO_COMMAND] - correct[NO_COMMAND])
    return {
        "accuracy": float(correct.sum() / actual.sum()),
        "macro_f1": float(f1.mean()),
        "false_commands": false_commands,
        "no_command_examples": int(actual[NO_COMMAND]),
        "per_class": {
            label: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(actual[i]),
            }
            for i, label in enumerate(LABELS)
        },
        "confusion_matrix": confusion.tolist(),
    }


def train_view(view: str, args: argparse.Namespace, device: torch.device) -> dict:
    print(f"\n[{view}] initializing MobileNetV3-Small", flush=True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    datasets = {split: GestureDataset(args.data, split, view) for split in SPLITS}
    if len(datasets["train"]) < 2:
        raise ValueError("Training requires at least two images")
    loaders = {
        split: DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=split == "train",
            num_workers=args.workers,
            pin_memory=device.type == "cuda",
            persistent_workers=args.workers > 0 and split != "test",
            generator=torch.Generator().manual_seed(args.seed),
        )
        for split, dataset in datasets.items()
    }

    model = mobilenet_v3_small(weights=WEIGHTS)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, len(LABELS))
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    loss_fn = nn.CrossEntropyLoss()
    use_bfloat16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    history = []
    best_f1 = -1.0
    best_epoch = 0
    best_state = {}
    for epoch in range(1, args.epochs + 1):
        loss = train_epoch(model, loaders["train"], optimizer, loss_fn, device, use_bfloat16)
        scores, targets = predict(model, loaders["val"], device)
        val_f1 = measure(scores, targets, threshold=0.0)["macro_f1"]
        history.append({"epoch": epoch, "train_loss": loss, "val_macro_f1": val_f1})
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        scheduler.step()
        print(
            f"[{view}] {epoch:2d}/{args.epochs} loss={loss:.4f} val macro-F1={val_f1:.4f}",
            flush=True,
        )

    model.load_state_dict(best_state)
    val_scores, val_targets = predict(model, loaders["val"], device)
    candidates = [(step / 20, measure(val_scores, val_targets, step / 20)) for step in range(20)]
    threshold, validation = max(
        candidates, key=lambda pair: (pair[1]["macro_f1"], -pair[1]["false_commands"], -pair[0])
    )
    test_scores, test_targets = predict(model, loaders["test"], device)
    test = measure(test_scores, test_targets, threshold)
    checkpoint = {
        "architecture": "mobilenet_v3_small",
        "state_dict": best_state,
        "labels": list(LABELS),
        "view": view,
        "image_size": list(IMAGE_SIZE),
        "mean": list(NORMALIZATION.mean),
        "std": list(NORMALIZATION.std),
        "threshold": threshold,
    }
    checkpoint_path = args.output / f"mobilenet_v3_small_{view}.pt"
    temporary_path = checkpoint_path.with_suffix(".pt.tmp")
    torch.save(checkpoint, temporary_path)
    temporary_path.replace(checkpoint_path)
    print(f"[{view}] test macro-F1={test['macro_f1']:.4f}, threshold={threshold:.2f}", flush=True)
    return {
        "checkpoint": checkpoint_path.name,
        "best_epoch": best_epoch,
        "threshold": threshold,
        "history": history,
        "validation": validation,
        "test": test,
        "test_without_threshold": measure(test_scores, test_targets, threshold=0.0),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fine-tune MobileNetV3-Small on the paired full and hand HaGRID images."
    )
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "hagrid")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts" / "gesture-training")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=0.0003)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 2 or args.workers < 0 or args.lr <= 0:
        parser.error("Use positive epochs and learning rate, batch size >= 2, and workers >= 0.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this PyTorch installation.")
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    for split in SPLITS:
        if not (args.data / f"{split}.csv").is_file():
            parser.error(f"Missing {split}.csv in {args.data}. Run prepare_hagrid.py first.")
    if args.output.exists():
        parser.error(f"{args.output} already exists. Use --output for a new run.")
    args.output.mkdir(parents=True)

    print(f"Device: {torch.cuda.get_device_name(device) if device.type == 'cuda' else device}", flush=True)
    settings = {
        "data": str(args.data),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "workers": args.workers,
        "learning_rate": args.lr,
        "seed": args.seed,
        "device": str(device),
        "initial_weights": WEIGHTS.name,
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
    }
    results = {view: train_view(view, args, device) for view in ("full", "hand")}
    report = {"settings": settings, "labels": LABELS, "models": results}
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    with (args.output / "comparison.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "view", "best_epoch", "threshold", "accuracy", "macro_f1",
            "false_commands", "no_command_examples",
        ])
        for view, result in results.items():
            test = result["test"]
            writer.writerow([
                view, result["best_epoch"], result["threshold"], test["accuracy"], test["macro_f1"],
                test["false_commands"], test["no_command_examples"],
            ])
    print(f"Saved results to {args.output}", flush=True)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
