import pytest
import torch

from gesture_control.training.metrics import measure


def test_perfect_predictions():
    result = measure(torch.eye(5), torch.arange(5), threshold=0.5)
    assert result["accuracy"] == 1
    assert result["macro_f1"] == 1
    assert result["false_commands"] == 0


def test_false_command_affects_both_classes():
    # Five correct predictions and one neutral frame classified as "one".
    scores = torch.eye(5)[[0, 1, 2, 3, 4, 0]]
    targets = torch.tensor([0, 1, 2, 3, 4, 4])
    result = measure(scores, targets, threshold=0.0)
    assert result["accuracy"] == pytest.approx(5 / 6)
    assert result["macro_f1"] == pytest.approx((3 + 2 / 3 + 2 / 3) / 5)
    assert result["false_commands"] == 1
    assert result["no_command_examples"] == 2
    assert result["per_class"]["one"]["precision"] == 0.5
    assert result["per_class"]["no_command"]["recall"] == 0.5
    assert result["confusion_matrix"][4] == [1, 0, 0, 0, 1]


@pytest.mark.parametrize("threshold, false_commands", [(0.5, 1), (0.51, 0)])
def test_only_scores_below_threshold_are_rejected(threshold, false_commands):
    scores = torch.tensor([[0.5, 0.2, 0.1, 0.1, 0.1]])
    result = measure(scores, torch.tensor([4]), threshold)
    assert result["false_commands"] == false_commands
    assert result["per_class"]["peace"]["f1"] == 0
