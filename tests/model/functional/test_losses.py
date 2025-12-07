import torch
import pytest

from src.model.functional.losses import (
    GeneralizedDiceLoss,
    FocalLoss,
    CombinedLoss
)


@pytest.fixture
def dummy_random_prediction():
    num_classes = 5
    height, width = 218, 182

    y_true = torch.randint(low=0, high=num_classes, size=(1, height, width))
    y_pred = torch.randn((1, num_classes, height, width), dtype=torch.float32) * 2.0

    return y_true, y_pred, num_classes


@pytest.fixture
def dummy_perfect_prediction():
    num_classes = 5
    height, width = 218, 182

    y_true = torch.randint(low=0, high=num_classes, size=(1, height, width))
    y_pred = torch.zeros((1, num_classes, height, width), dtype=torch.float32)
    y_pred.scatter_(1, y_true.unsqueeze(1), 10.0)

    return y_true, y_pred, num_classes


def test_ideal_dice_loss(dummy_perfect_prediction):
    y_true, y_pred, num_classes = dummy_perfect_prediction
    loss_fn = GeneralizedDiceLoss()
    loss = loss_fn(y_pred, y_true)

    assert loss.dim() == 0
    assert loss >= 0
    assert torch.isclose(loss, torch.tensor(0.0), atol=1e-2)

def test_random_dice_loss(dummy_random_prediction):
    y_true, y_pred, num_classes = dummy_random_prediction
    loss_fn = GeneralizedDiceLoss()
    loss = loss_fn(y_pred, y_true)

    assert loss.dim() == 0
    assert loss > 0.0
    assert loss <= 1.0

def test_ideal_focal_loss(dummy_perfect_prediction):
    y_true, y_pred, num_classes = dummy_perfect_prediction
    loss_fn = FocalLoss(gamma=2.0)
    loss = loss_fn(y_pred, y_true)

    assert loss.dim() == 0
    assert loss >= 0
    assert torch.isclose(loss, torch.tensor(0.0), atol=1e-3)


def test_random_focal_loss(dummy_random_prediction):
    y_true, y_pred, num_classes = dummy_random_prediction
    loss_fn = FocalLoss(gamma=2.0)
    loss = loss_fn(y_pred, y_true)

    assert loss.dim() == 0
    assert loss > 0.0

def test_ideal_combined_loss(dummy_perfect_prediction):
    y_true, y_pred, num_classes = dummy_perfect_prediction
    loss_fn = CombinedLoss(gamma=2.0, dice_weight=0.5, focal_weight=0.5)
    loss = loss_fn(y_pred, y_true)

    assert loss.dim() == 0
    assert loss >= 0
    assert torch.isclose(loss, torch.tensor(0.0), atol=1e-2)

def test_random_combined_loss(dummy_random_prediction):
    y_true, y_pred, num_classes = dummy_random_prediction
    loss_fn = CombinedLoss(gamma=2.0, dice_weight=0.5, focal_weight=0.5)
    loss = loss_fn(y_pred, y_true)

    assert loss.dim() == 0
    assert loss > 0.0