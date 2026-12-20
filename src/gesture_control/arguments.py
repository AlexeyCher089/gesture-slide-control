import argparse

import torch

from .config import AUTO_DEVICE, DEVICE_CHOICES


def add_device_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--device", choices=DEVICE_CHOICES, default=AUTO_DEVICE, type=device_name)


def device_name(value: str) -> str:
    if value == AUTO_DEVICE:
        return "cuda" if torch.cuda.is_available() else "cpu"
    if value == "cuda" and not torch.cuda.is_available():
        raise argparse.ArgumentTypeError("CUDA is unavailable in this PyTorch installation.")
    return value
