import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from segmentation.metrics import (
    brats_region_dice,
    confusion_counts,
    dice_score,
    get_metric,
    hd95,
    iou_score,
    precision,
    recall,
    specificity,
)


def logits_from_labels(labels: torch.Tensor, num_classes: int = 4) -> torch.Tensor:
    """(B, H, W) labels -> (B, C, H, W) logits whose argmax equals labels."""
    return F.one_hot(labels, num_classes).permute(0, 3, 1, 2).float() * 10.0


@pytest.fixture
def example() -> tuple[torch.Tensor, torch.Tensor]:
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
def test_perfect_prediction_scores_one(metric: Callable[..., dict[str, Any]]) -> None:
    target: torch.Tensor = torch.randint(0, 4, (2, 1, 16, 16))
    result: dict[str, Any] = metric(logits_from_labels(target.squeeze(1)), target, num_classes=4)
    assert result["mean"] == pytest.approx(1.0, abs=1e-5)


@pytest.mark.parametrize("metric", [dice_score, iou_score, precision, recall],
                         ids=lambda metric: metric.__name__)
def test_completely_wrong_prediction_scores_zero_for_present_classes(metric: Callable[..., dict[str, Any]]) -> None:
    target: torch.Tensor = torch.tensor([[[[0, 0], [1, 1]]]])
    prediction: torch.Tensor = torch.tensor([[[1, 1], [0, 0]]])
    result: dict[str, Any] = metric(logits_from_labels(prediction, 2), target, num_classes=2)
    assert result["per_class"][0] == pytest.approx(0.0, abs=1e-5)
    assert result["per_class"][1] == pytest.approx(0.0, abs=1e-5)


def test_batch_score_is_mean_of_per_sample_scores() -> None:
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


def square_mask(size: int = 40, top: int = 10, left: int = 10, side: int = 10) -> torch.Tensor:
    """(1, size, size) labels with a side x side square of class 1."""
    labels: torch.Tensor = torch.zeros(1, size, size, dtype=torch.long)
    labels[0, top:top + side, left:left + side] = 1
    return labels


def test_hd95_is_zero_for_perfect_prediction() -> None:
    target: torch.Tensor = square_mask()
    result: dict[str, Any] = hd95(logits_from_labels(target, 2), target.unsqueeze(1), num_classes=2)
    assert result["per_class"][1] == 0.0


@pytest.mark.parametrize("shift", [1, 3, 5])
def test_hd95_equals_shift_of_translated_object(shift: int) -> None:
    target: torch.Tensor = square_mask()
    prediction: torch.Tensor = square_mask(left=10 + shift)
    result: dict[str, Any] = hd95(logits_from_labels(prediction, 2), target.unsqueeze(1), num_classes=2)
    assert result["per_class"][1] == pytest.approx(shift)


def test_hd95_respects_pixel_spacing() -> None:
    target: torch.Tensor = square_mask()
    prediction: torch.Tensor = square_mask(left=13)
    result: dict[str, Any] = hd95(logits_from_labels(prediction, 2), target.unsqueeze(1), num_classes=2,
                                  spacing=(2.0, 2.0))
    assert result["per_class"][1] == pytest.approx(6.0)


def test_hd95_missing_prediction_gets_image_diagonal() -> None:
    target: torch.Tensor = square_mask()
    empty: torch.Tensor = torch.zeros_like(target)
    result: dict[str, Any] = hd95(logits_from_labels(empty, 2), target.unsqueeze(1), num_classes=2)
    assert result["per_class"][1] == pytest.approx(math.hypot(39, 39))


def test_hd95_class_absent_everywhere_scores_zero() -> None:
    target: torch.Tensor = torch.zeros(1, 1, 16, 16, dtype=torch.long)
    result: dict[str, Any] = hd95(logits_from_labels(target.squeeze(1), 3), target, num_classes=3)
    assert result["per_class"][1] == 0.0
    assert result["per_class"][2] == 0.0


@pytest.mark.parametrize(
    "name, fn",
    [("dice_score", dice_score), ("iou_score", iou_score), ("precision", precision),
     ("recall", recall), ("specificity", specificity), ("hd95", hd95), ("DICE_SCORE", dice_score)],
)
def test_get_metric_resolves_names(name: str, fn: Callable[..., dict[str, Any]]) -> None:
    assert get_metric(name) is fn


def test_get_metric_unknown_name_raises() -> None:
    with pytest.raises(ValueError, match="Unknown metric"):
        get_metric("accuracy")


def test_region_dice_builds_regions_from_labels() -> None:
    """GT: core(1) + edema(2) + enhancing(3); prediction confuses core with enhancing.

    WT  = {1,2,3}: identical tumour outline           -> 1.0
    TC  = {1,3}  : identical core outline             -> 1.0
    ET  = {3}    : prediction 2 pixels, target 1, overlap 1     -> 2*1 / (2+1) = 2/3
    """
    target: torch.Tensor = torch.tensor([[0, 1, 3, 2, 2, 0]])
    prediction: torch.Tensor = torch.tensor([[0, 3, 3, 2, 2, 0]])
    result: dict[str, Any] = brats_region_dice(prediction, target)

    assert result["per_class"] == pytest.approx({"WT": 1.0, "TC": 1.0, "ET": 2 / 3})
    assert result["mean"] == pytest.approx((1.0 + 1.0 + 2 / 3) / 3)


def test_region_dice_ignores_background() -> None:
    """A huge, perfectly predicted background must not lift the score."""
    target: torch.Tensor = torch.zeros(1, 100, 100, dtype=torch.long)
    target[0, 0, :4] = 3
    prediction: torch.Tensor = torch.zeros_like(target)
    prediction[0, 0, 4:8] = 3  # tumour predicted in the wrong place
    result: dict[str, Any] = brats_region_dice(prediction, target)
    assert result["per_class"]["ET"] == 0.0
    assert result["mean"] == 0.0


def test_region_dice_empty_region_convention() -> None:
    target: torch.Tensor = torch.tensor([0, 2, 2, 0])            # no core, no enhancing tumour
    assert brats_region_dice(target, target)["per_class"] == {"WT": 1.0, "TC": 1.0, "ET": 1.0}

    false_positive: torch.Tensor = torch.tensor([0, 2, 3, 0])  # predicts enhancing tumour that isn't there
    assert brats_region_dice(false_positive, target)["per_class"]["ET"] == 0.0


def test_region_dice_is_computed_over_the_whole_volume() -> None:
    """Per-volume Dice pools all slices, it is not the mean of per-slice scores."""
    target: torch.Tensor = torch.zeros(2, 4, 4, dtype=torch.long)
    prediction: torch.Tensor = torch.zeros_like(target)
    target[0, :2, :2] = 3                   # slice 0: 4 tumour pixels, all found
    prediction[0, :2, :2] = 3
    prediction[1, 0, 0] = 3                   # slice 1: 1 false-positive pixel
    assert brats_region_dice(prediction, target)["per_class"]["ET"] == pytest.approx(2 * 4 / (5 + 4))


def test_region_dice_accepts_numpy() -> None:
    labels: np.ndarray = np.array([[0, 1], [2, 3]])
    assert brats_region_dice(labels, labels)["mean"] == 1.0


def test_region_dice_shape_mismatch_raises() -> None:
    with pytest.raises(ValueError, match="Shape mismatch"):
        brats_region_dice(torch.zeros(2, 2), torch.zeros(3, 3))
