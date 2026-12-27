from typing import Any

import numpy as np
import pytest
import torch

from segmentation.metrics import brats_region_dice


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
