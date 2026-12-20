import torch

from ..domain.gestures import LABELS, Gesture

NO_COMMAND = LABELS.index(Gesture.NO_COMMAND)
NO_THRESHOLD = 0.0
# Uniform grid on [0, 1): 0.00, 0.05, ..., 0.95.
THRESHOLD_STEPS = 20


def measure(scores: torch.Tensor, targets: torch.Tensor, threshold: float) -> dict:
    confidence, predicted = scores.max(dim=1)
    predicted = predicted.masked_fill(confidence < threshold, NO_COMMAND)
    # Rows are true classes and columns are predicted classes.
    classes = len(LABELS)
    confusion = torch.bincount(targets * classes + predicted, minlength=classes**2).reshape(
        classes, classes
    )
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


def select_threshold(scores: torch.Tensor, targets: torch.Tensor) -> tuple[float, dict]:
    thresholds = (step / THRESHOLD_STEPS for step in range(THRESHOLD_STEPS))
    candidates = [(value, measure(scores, targets, value)) for value in thresholds]
    # Prefer fewer false commands, then the lower threshold when F1 ties.
    return max(
        candidates,
        key=lambda pair: (pair[1]["macro_f1"], -pair[1]["false_commands"], -pair[0]),
    )
