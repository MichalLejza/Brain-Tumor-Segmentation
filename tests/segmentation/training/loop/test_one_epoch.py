from collections.abc import Callable
from typing import Any

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from segmentation.metrics import dice_score, iou_score
from segmentation.models import UNet
from segmentation.training import CombinedLoss
from segmentation.training.loop import train_one_epoch, validate_one_epoch


def metric_functions() -> dict[str, Callable[..., dict[str, Any]]]:
    """The metrics computed in these tests."""
    return {"dice_score": dice_score, "iou_score": iou_score}


def copy_parameters(model: UNet) -> list[torch.Tensor]:
    return [parameter.detach().clone() for parameter in model.parameters()]


def train(model: UNet, loader: DataLoader, optimizer: torch.optim.Optimizer,
          **overrides: Any) -> tuple[float, dict[str, dict[str, Any]]]:
    """Run train_one_epoch with test defaults; keyword arguments override single parameters."""
    defaults: dict[str, Any] = dict(
        model=model, loader=loader, train_metrics=metric_functions(), device=torch.device("cpu"),
        optimizer=optimizer, mixed_precision=False, loss_fn=CombinedLoss(), scaler=None, num_classes=4,
    )
    return train_one_epoch(**{**defaults, **overrides})


def test_train_one_epoch_updates_weights(model: UNet, loader: DataLoader) -> None:
    before: list[torch.Tensor] = copy_parameters(model)
    train(model, loader, torch.optim.Adam(model.parameters(), lr=1e-3))
    assert any(not torch.equal(old, new) for old, new in zip(before, model.parameters()))


def test_train_one_epoch_returns_loss_and_metrics(model: UNet, loader: DataLoader) -> None:
    loss, metrics = train(model, loader, torch.optim.Adam(model.parameters()))

    assert isinstance(loss, float) and loss > 0
    assert set(metrics) == set(metric_functions())
    for result in metrics.values():
        assert 0.0 <= result["mean"] <= 1.0
        assert set(result["per_class"]) == {0, 1, 2, 3}


def test_model_learns_simple_task(model: UNet, loader: DataLoader) -> None:
    """Loss must drop substantially when training repeatedly on the same data."""
    optimizer: torch.optim.Optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    first_loss, _metrics = train(model, loader, optimizer)
    for _repetition in range(15):
        last_loss, last_metrics = train(model, loader, optimizer)

    assert last_loss < 0.5 * first_loss
    assert last_metrics["dice_score"]["per_class"][1] > 0.8


def test_mixed_precision_requires_scaler(model: UNet, loader: DataLoader) -> None:
    with pytest.raises(ValueError, match="GradScaler"):
        train(model, loader, torch.optim.Adam(model.parameters()), mixed_precision=True)


def test_train_one_epoch_empty_loader(model: UNet) -> None:
    empty: DataLoader = DataLoader(TensorDataset(torch.empty(0, 4, 32, 32), torch.empty(0, 1, 32, 32)))
    loss, metrics = train(model, empty, torch.optim.Adam(model.parameters()))
    assert loss == 0.0
    assert metrics["dice_score"] == {"mean": 0.0, "per_class": {}}


def validate(model: UNet, loader: DataLoader) -> tuple[float, dict[str, dict[str, Any]]]:
    return validate_one_epoch(model=model, loader=loader, val_metrics=metric_functions(),
                              device=torch.device("cpu"), loss_fn=CombinedLoss(), num_classes=4)


def test_validation_does_not_change_model(model: UNet, loader: DataLoader) -> None:
    """No weight updates and no BatchNorm running-stat updates (eval mode)."""
    before: dict[str, torch.Tensor] = {key: value.clone() for key, value in model.state_dict().items()}
    validate(model, loader)
    after: dict[str, torch.Tensor] = model.state_dict()
    assert all(torch.equal(before[key], after[key]) for key in before)
    assert not model.training


def test_validation_returns_loss_and_metrics(model: UNet, loader: DataLoader) -> None:
    loss, metrics = validate(model, loader)
    assert loss > 0
    assert set(metrics) == set(metric_functions())


def test_validation_is_deterministic(model: UNet, loader: DataLoader) -> None:
    assert validate(model, loader) == validate(model, loader)


def test_validation_empty_loader(model: UNet) -> None:
    empty: DataLoader = DataLoader(TensorDataset(torch.empty(0, 4, 32, 32), torch.empty(0, 1, 32, 32)))
    assert validate(model, empty) == (0.0, {name: {"mean": 0.0, "per_class": {}} for name in metric_functions()})
