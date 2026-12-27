import math
from collections.abc import Callable
from typing import Any

import pytest
import torch

from segmentation.metrics import hd95


def square_mask(size: int = 40, top: int = 10, left: int = 10, side: int = 10) -> torch.Tensor:
    """(1, size, size) labels with a side x side square of class 1."""
    labels: torch.Tensor = torch.zeros(1, size, size, dtype=torch.long)
    labels[0, top:top + side, left:left + side] = 1
    return labels


def test_hd95_is_zero_for_perfect_prediction(logits_from_labels: Callable[..., torch.Tensor]) -> None:
    target: torch.Tensor = square_mask()
    result: dict[str, Any] = hd95(logits_from_labels(target, 2), target.unsqueeze(1), num_classes=2)
    assert result["per_class"][1] == 0.0


@pytest.mark.parametrize("shift", [1, 3, 5])
def test_hd95_equals_shift_of_translated_object(shift: int, logits_from_labels: Callable[..., torch.Tensor]) -> None:
    target: torch.Tensor = square_mask()
    prediction: torch.Tensor = square_mask(left=10 + shift)
    result: dict[str, Any] = hd95(logits_from_labels(prediction, 2), target.unsqueeze(1), num_classes=2)
    assert result["per_class"][1] == pytest.approx(shift)


def test_hd95_respects_pixel_spacing(logits_from_labels: Callable[..., torch.Tensor]) -> None:
    target: torch.Tensor = square_mask()
    prediction: torch.Tensor = square_mask(left=13)
    result: dict[str, Any] = hd95(logits_from_labels(prediction, 2), target.unsqueeze(1), num_classes=2,
                                  spacing=(2.0, 2.0))
    assert result["per_class"][1] == pytest.approx(6.0)


def test_hd95_missing_prediction_gets_image_diagonal(logits_from_labels: Callable[..., torch.Tensor]) -> None:
    target: torch.Tensor = square_mask()
    empty: torch.Tensor = torch.zeros_like(target)
    result: dict[str, Any] = hd95(logits_from_labels(empty, 2), target.unsqueeze(1), num_classes=2)
    assert result["per_class"][1] == pytest.approx(math.hypot(39, 39))


def test_hd95_class_absent_everywhere_scores_zero(logits_from_labels: Callable[..., torch.Tensor]) -> None:
    target: torch.Tensor = torch.zeros(1, 1, 16, 16, dtype=torch.long)
    result: dict[str, Any] = hd95(logits_from_labels(target.squeeze(1), 3), target, num_classes=3)
    assert result["per_class"][1] == 0.0
    assert result["per_class"][2] == 0.0
