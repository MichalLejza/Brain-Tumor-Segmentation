import pytest
import torch

from segmentation.config import LossConfig
from segmentation.training import CombinedLoss, DiceLoss, FocalLoss, build_loss


@pytest.fixture
def loss_types() -> dict[str, dict[str, float]]:
    return {"dice": {"eps": 1e-5}, "focal": {"gamma": 3.0}, "combined": {"dice_weight": 0.7, "focal_weight": 0.3}}


def test_build_dice_loss(loss_types: dict[str, dict[str, float]]) -> None:
    loss: torch.nn.Module = build_loss(LossConfig(type="dice", types=loss_types))
    assert isinstance(loss, DiceLoss) and loss.eps == pytest.approx(1e-5)


def test_build_focal_loss(loss_types: dict[str, dict[str, float]]) -> None:
    loss: torch.nn.Module = build_loss(LossConfig(type="focal", types=loss_types))
    assert isinstance(loss, FocalLoss) and loss.gamma == pytest.approx(3.0)


def test_build_combined_loss_reuses_component_params(loss_types: dict[str, dict[str, float]]) -> None:
    loss: torch.nn.Module = build_loss(LossConfig(type="combined", types=loss_types))
    assert isinstance(loss, CombinedLoss)
    assert (loss.dice_weight, loss.focal_weight) == pytest.approx((0.7, 0.3))
    assert loss.dice_loss.eps == pytest.approx(1e-5)
    assert loss.focal_loss.gamma == pytest.approx(3.0)


def test_build_loss_unknown_type_raises() -> None:
    with pytest.raises(ValueError, match="Unknown loss"):
        build_loss(LossConfig(type="tversky", types={"tversky": {}}))


def test_build_loss_missing_config_raises() -> None:
    with pytest.raises(ValueError, match="missing"):
        build_loss(None)
