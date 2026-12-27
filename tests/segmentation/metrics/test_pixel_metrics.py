from collections.abc import Callable
from typing import Any

import pytest
import torch

from segmentation.metrics import confusion_counts, dice_score, iou_score, precision, recall, specificity


@pytest.fixture
def example(logits_from_labels: Callable[..., torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    target: torch.Tensor = torch.tensor([[[[0, 1, 1], [2, 2, 0]]]])  # (B, 1, H, W) as produced by the dataloader
    prediction: torch.Tensor = torch.tensor([[[0, 1, 0], [2, 1, 0]]])
    return logits_from_labels(prediction), target


@pytest.fixture
def expected_scores() -> dict[Callable[..., dict[str, Any]], list[float]]:
    """
    Hand-computed per-class scores of `example` (4 classes, class 3 absent):

        ground truth        prediction
        [[0, 1, 1],         [[0, 1, 0],
         [2, 2, 0]]          [2, 1, 0]]

                    TP  FP  FN  TN   dice   IoU   precision  recall  specificity
        class 0      2   1   0   3   4/5    2/3   2/3        1       3/4
        class 1      1   1   1   3   1/2    1/3   1/2        1/2     3/4
        class 2      1   0   1   4   2/3    1/2   1          1/2     1
        class 3      0   0   0   6   1*     1*    1*         1*      1     (* absent -> eps/eps)
    """
    return {
        dice_score: [4 / 5, 1 / 2, 2 / 3, 1.0],
        iou_score: [2 / 3, 1 / 3, 1 / 2, 1.0],
        precision: [2 / 3, 1 / 2, 1.0, 1.0],
        recall: [1.0, 1 / 2, 1 / 2, 1.0],
        specificity: [3 / 4, 3 / 4, 1.0, 1.0],
    }


def test_confusion_counts_match_hand_computation(example: tuple[torch.Tensor, torch.Tensor]) -> None:
    logits, target = example
    counts: dict[str, torch.Tensor] = confusion_counts(logits, target, num_classes=4)
    assert counts["tp"][0].tolist() == [2, 1, 1, 0]
    assert counts["fp"][0].tolist() == [1, 1, 0, 0]
    assert counts["fn"][0].tolist() == [0, 1, 1, 0]
    assert counts["tn"][0].tolist() == [3, 3, 4, 6]


@pytest.mark.parametrize("metric", [dice_score, iou_score, precision, recall, specificity],
                         ids=lambda metric: metric.__name__)
def test_per_class_values_match_hand_computation(
    metric: Callable[..., dict[str, Any]],
    example: tuple[torch.Tensor, torch.Tensor],
    expected_scores: dict[Callable[..., dict[str, Any]], list[float]],
) -> None:
    logits, target = example
    result: dict[str, Any] = metric(logits, target, num_classes=4)

    assert set(result) == {"per_class", "mean"}
    for class_index, expected in enumerate(expected_scores[metric]):
        assert result["per_class"][class_index] == pytest.approx(expected, abs=1e-5), f"class {class_index}"


@pytest.mark.parametrize("metric", [dice_score, iou_score, precision, recall, specificity],
                         ids=lambda metric: metric.__name__)
def test_mean_averages_all_classes_including_background(
    metric: Callable[..., dict[str, Any]],
    example: tuple[torch.Tensor, torch.Tensor],
    expected_scores: dict[Callable[..., dict[str, Any]], list[float]],
) -> None:
    logits, target = example
    result: dict[str, Any] = metric(logits, target, num_classes=4)
    assert result["mean"] == pytest.approx(sum(expected_scores[metric]) / 4, abs=1e-5)


@pytest.mark.parametrize("metric", [dice_score, iou_score, precision, recall, specificity],
                         ids=lambda metric: metric.__name__)
def test_perfect_prediction_scores_one(
    metric: Callable[..., dict[str, Any]],
    logits_from_labels: Callable[..., torch.Tensor],
) -> None:
    target: torch.Tensor = torch.randint(0, 4, (2, 1, 16, 16))
    result: dict[str, Any] = metric(logits_from_labels(target.squeeze(1)), target, num_classes=4)
    assert result["mean"] == pytest.approx(1.0, abs=1e-5)


@pytest.mark.parametrize("metric", [dice_score, iou_score, precision, recall],
                         ids=lambda metric: metric.__name__)
def test_completely_wrong_prediction_scores_zero_for_present_classes(
    metric: Callable[..., dict[str, Any]],
    logits_from_labels: Callable[..., torch.Tensor],
) -> None:
    target: torch.Tensor = torch.tensor([[[[0, 0], [1, 1]]]])
    prediction: torch.Tensor = torch.tensor([[[1, 1], [0, 0]]])
    result: dict[str, Any] = metric(logits_from_labels(prediction, 2), target, num_classes=2)
    assert result["per_class"][0] == pytest.approx(0.0, abs=1e-5)
    assert result["per_class"][1] == pytest.approx(0.0, abs=1e-5)


def test_batch_score_is_mean_of_per_sample_scores(logits_from_labels: Callable[..., torch.Tensor]) -> None:
    target: torch.Tensor = torch.randint(0, 4, (3, 1, 8, 8))
    prediction: torch.Tensor = torch.randint(0, 4, (3, 8, 8))

    batch: dict[str, Any] = dice_score(logits_from_labels(prediction), target, 4)
    singles: list[dict[str, Any]] = [
        dice_score(logits_from_labels(prediction[index:index + 1]), target[index:index + 1], 4) for index in range(3)
    ]
    for class_index in range(4):
        expected: float = sum(single["per_class"][class_index] for single in singles) / 3
        assert batch["per_class"][class_index] == pytest.approx(expected, abs=1e-6)


def test_dice_and_iou_are_consistent(example: tuple[torch.Tensor, torch.Tensor]) -> None:
    """For a single sample, IoU = Dice / (2 - Dice)."""
    logits, target = example
    dice: dict[int, float] = dice_score(logits, target, 4)["per_class"]
    iou: dict[int, float] = iou_score(logits, target, 4)["per_class"]
    for class_index in range(4):
        assert iou[class_index] == pytest.approx(dice[class_index] / (2 - dice[class_index]), abs=1e-5)
