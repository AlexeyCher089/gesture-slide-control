import argparse
import math
import multiprocessing
import random
from dataclasses import dataclass
from pathlib import Path

import torch
import torchvision
from torch import nn
from torch.utils.data import DataLoader

from ..arguments import add_device_argument
from ..config import FULL_VIEW, HAND_VIEW, MODEL_ARCHITECTURE
from ..domain.gestures import LABELS
from ..model import create_model
from ..paths import HAGRID_DIR, TRAINING_DIR
from . import DEFAULT_SEED, SPLITS, TEST_SPLIT, TRAIN_SPLIT, VALIDATION_SPLIT
from .dataset import IMAGE_SIZE, NORMALIZATION, WEIGHTS, GestureDataset
from .metrics import NO_THRESHOLD, measure, select_threshold
from .reports import save_reports

DEFAULT_EPOCHS = 12
DEFAULT_BATCH_SIZE = 64
DEFAULT_WORKERS = 4
DEFAULT_LEARNING_RATE = 0.0003
MIN_BATCH_SIZE = 2


@dataclass(frozen=True)
class TrainingConfig:
    data: Path
    output: Path
    epochs: int
    batch_size: int
    workers: int
    lr: float
    seed: int
    device: torch.device


@dataclass
class TrainingResult:
    best_epoch: int
    best_state: dict[str, torch.Tensor]
    history: list[dict[str, float]]


def create_loaders(config: TrainingConfig, view: str) -> dict[str, DataLoader]:
    datasets = {split: GestureDataset(config.data, split, view) for split in SPLITS}
    if len(datasets[TRAIN_SPLIT]) < MIN_BATCH_SIZE:
        raise ValueError(f"Training requires at least {MIN_BATCH_SIZE} images")
    return {
        split: DataLoader(
            dataset,
            batch_size=config.batch_size,
            shuffle=split == TRAIN_SPLIT,
            num_workers=config.workers,
            pin_memory=config.device.type == "cuda",
            persistent_workers=config.workers > 0 and split != TEST_SPLIT,
            generator=torch.Generator().manual_seed(config.seed),
        )
        for split, dataset in datasets.items()
    }


def train_epoch(
    model: nn.Module, loader: DataLoader, optimizer: torch.optim.Optimizer, device: torch.device
) -> float:
    use_bfloat16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    model.train()
    loss_sum = torch.zeros((), device=device)
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bfloat16):
            loss = nn.functional.cross_entropy(model(images), labels)
        loss.backward()
        optimizer.step()
        loss_sum += loss.detach() * len(labels)
    return loss_sum.item() / len(loader.dataset)


@torch.inference_mode()
def predict(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    scores = []
    targets = []
    for images, labels in loader:
        scores.append(model(images.to(device, non_blocking=True)).softmax(dim=1).cpu())
        targets.append(labels)
    return torch.cat(scores), torch.cat(targets)


def fit(
    model: nn.Module, loaders: dict[str, DataLoader], config: TrainingConfig, view: str
) -> TrainingResult:
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)
    history: list[dict[str, float]] = []
    best_f1 = -float("inf")
    best_epoch = 0
    best_state = {}
    for epoch in range(1, config.epochs + 1):
        loss = train_epoch(model, loaders[TRAIN_SPLIT], optimizer, config.device)
        scores, targets = predict(model, loaders[VALIDATION_SPLIT], config.device)
        validation_f1 = measure(scores, targets, threshold=NO_THRESHOLD)["macro_f1"]
        history.append({"epoch": epoch, "train_loss": loss, "val_macro_f1": validation_f1})
        if validation_f1 > best_f1:
            best_f1 = validation_f1
            best_epoch = epoch
            best_state = {
                key: value.detach().cpu().clone() for key, value in model.state_dict().items()
            }
        scheduler.step()
        print(
            f"[{view}] {epoch:2d}/{config.epochs} loss={loss:.4f} val macro-F1={validation_f1:.4f}",
            flush=True,
        )
    model.load_state_dict(best_state)
    return TrainingResult(best_epoch, best_state, history)


def save_checkpoint(
    output: Path, view: str, state: dict[str, torch.Tensor], threshold: float
) -> Path:
    checkpoint = {
        "architecture": MODEL_ARCHITECTURE,
        "state_dict": state,
        "labels": list(LABELS),
        "view": view,
        "image_size": list(IMAGE_SIZE),
        "mean": list(NORMALIZATION.mean),
        "std": list(NORMALIZATION.std),
        "threshold": threshold,
    }
    checkpoint_path = output / f"{MODEL_ARCHITECTURE}_{view}.pt"
    temporary_path = checkpoint_path.with_suffix(".pt.tmp")
    torch.save(checkpoint, temporary_path)
    temporary_path.replace(checkpoint_path)
    return checkpoint_path


def train_view(view: str, config: TrainingConfig) -> dict:
    print(f"\n[{view}] initializing MobileNetV3-Small", flush=True)
    random.seed(config.seed)
    torch.manual_seed(config.seed)
    loaders = create_loaders(config, view)
    model = create_model(len(LABELS), weights=WEIGHTS).to(config.device)
    result = fit(model, loaders, config, view)

    val_scores, val_targets = predict(model, loaders[VALIDATION_SPLIT], config.device)
    threshold, validation = select_threshold(val_scores, val_targets)
    test_scores, test_targets = predict(model, loaders[TEST_SPLIT], config.device)
    test = measure(test_scores, test_targets, threshold)
    checkpoint_path = save_checkpoint(config.output, view, result.best_state, threshold)
    print(f"[{view}] test macro-F1={test['macro_f1']:.4f}, threshold={threshold:.2f}", flush=True)
    return {
        "checkpoint": checkpoint_path.name,
        "best_epoch": result.best_epoch,
        "threshold": threshold,
        "history": result.history,
        "validation": validation,
        "test": test,
        "test_without_threshold": measure(test_scores, test_targets, threshold=NO_THRESHOLD),
    }


def parse_config() -> TrainingConfig:
    parser = argparse.ArgumentParser(
        description="Fine-tune MobileNetV3-Small on the paired full and hand HaGRID images."
    )
    parser.add_argument("--data", type=Path, default=HAGRID_DIR)
    parser.add_argument("--output", type=Path, default=TRAINING_DIR)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--lr", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    add_device_argument(parser)
    args = parser.parse_args()
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("The learning rate must be finite and positive.")
    if args.epochs < 1 or args.batch_size < MIN_BATCH_SIZE or args.workers < 0:
        parser.error(f"Use positive epochs, batch size >= {MIN_BATCH_SIZE}, and workers >= 0.")
    args.device = torch.device(args.device)
    for split in SPLITS:
        if not (args.data / f"{split}.csv").is_file():
            parser.error(f"Missing {split}.csv in {args.data}. Run prepare_hagrid.py first.")
    if args.output.exists():
        parser.error(f"{args.output} already exists. Use --output for a new run.")
    return TrainingConfig(**vars(args))


def main() -> None:
    multiprocessing.freeze_support()
    config = parse_config()
    config.output.mkdir(parents=True)
    device = config.device
    print(
        f"Device: {torch.cuda.get_device_name(device) if device.type == 'cuda' else device}",
        flush=True,
    )
    settings = {
        "data": str(config.data),
        "epochs": config.epochs,
        "batch_size": config.batch_size,
        "workers": config.workers,
        "learning_rate": config.lr,
        "seed": config.seed,
        "device": str(device),
        "initial_weights": WEIGHTS.name,
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
    }
    results = {view: train_view(view, config) for view in (FULL_VIEW, HAND_VIEW)}
    save_reports(config.output, settings, results)


if __name__ == "__main__":
    main()
