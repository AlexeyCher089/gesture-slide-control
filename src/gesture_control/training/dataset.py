import csv
from pathlib import Path

from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.models import MobileNet_V3_Small_Weights

from ..domain.gestures import LABELS
from ..model import image_transform
from . import TRAIN_SPLIT

WEIGHTS = MobileNet_V3_Small_Weights.DEFAULT
IMAGE_SIZE = (224, 224)
BRIGHTNESS_JITTER = 0.2
CONTRAST_JITTER = 0.2
SATURATION_JITTER = 0.15
NORMALIZATION = WEIGHTS.transforms()
LABEL_IDS = {label: index for index, label in enumerate(LABELS)}


class GestureDataset(Dataset):
    def __init__(self, data_dir: Path, split: str, view: str) -> None:
        augmentation = None
        if split == TRAIN_SPLIT:
            augmentation = transforms.ColorJitter(
                brightness=BRIGHTNESS_JITTER,
                contrast=CONTRAST_JITTER,
                saturation=SATURATION_JITTER,
            )
        self.transform = image_transform(
            IMAGE_SIZE, NORMALIZATION.mean, NORMALIZATION.std, augmentation
        )
        with (data_dir / f"{split}.csv").open(encoding="utf-8", newline="") as file:
            self.samples = [
                (data_dir / row[f"{view}_path"], LABEL_IDS[row["label"]])
                for row in csv.DictReader(file)
            ]
        if not self.samples:
            raise ValueError(f"{split}.csv contains no samples")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[Tensor, int]:
        path, label = self.samples[index]
        with Image.open(path) as image:
            return self.transform(image.convert("RGB")), label
