from collections.abc import Sequence

from torch import nn
from torchvision import transforms
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small


def image_transform(
    size: tuple[int, int],
    mean: Sequence[float],
    std: Sequence[float],
    augmentation: transforms.ColorJitter | None = None,
) -> transforms.Compose:
    steps = [transforms.Resize(size, antialias=True)]
    if augmentation is not None:
        steps.append(augmentation)
    steps.extend([transforms.ToTensor(), transforms.Normalize(mean, std)])
    return transforms.Compose(steps)


def create_model(classes: int, weights: MobileNet_V3_Small_Weights | None = None) -> nn.Module:
    model = mobilenet_v3_small(weights=weights)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, classes)
    return model
