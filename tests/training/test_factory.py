from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch
from torch.optim.lr_scheduler import LRScheduler

from segmentation.config import (
    ConfigContent,
    LossConfig,
    MetricConfig,
    OptimizerConfig,
    SchedulerConfig,
    load_config,
)
from segmentation.losses import CombinedLoss, DiceLoss, FocalLoss
from segmentation.metrics import dice_score, hd95
from segmentation.models import UNet
from segmentation.training.factory import (
    build_loss,
    build_metrics,
    build_model,
    build_optimizer,
    build_scheduler,
)


@pytest.fixture
def config(config_path: Path) -> ConfigContent:
    return load_config(config_path)


@pytest.fixture
def model() -> torch.nn.Module:
    return torch.nn.Linear(4, 2)


def test_build_model_from_repository_config(config: ConfigContent) -> None:
    model: torch.nn.Module = build_model(config.model, config.activations)

    assert isinstance(model, UNet)
    assert len(model.encoder.blocks) == len(config.model.encoder_channels)
    assert model.final_conv.out_channels == config.model.output_classes
    assert isinstance(model.encoder.blocks[0].conv_block.block[2], torch.nn.SiLU)


def test_built_model_runs_forward(config: ConfigContent) -> None:
    config.model.encoder_channels, config.model.middle_channels = [8, 16], 32
    config.model.decoder_channels = [16, 8]
    model: torch.nn.Module = build_model(config.model, config.activations)
    assert model(torch.randn(1, 4, 32, 32)).shape == (1, 4, 32, 32)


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


@pytest.fixture
def optimizers() -> dict[str, dict[str, Any]]:
    return {
        "adam": {"lr": 0.001, "weight_decay": 0.01, "betas": [0.8, 0.9]},
        "sgd": {"lr": 0.1, "momentum": 0.9, "weight_decay": 0.0},
        "rmsprop": {"lr": 0.01, "alpha": 0.95, "momentum": 0.1, "weight_decay": 0.0},
    }


def test_build_adam(model: torch.nn.Module, optimizers: dict[str, dict[str, Any]]) -> None:
    optimizer: torch.optim.Optimizer = build_optimizer(model, OptimizerConfig(type="adam", optimizers=optimizers))
    group: dict[str, Any] = optimizer.param_groups[0]
    assert isinstance(optimizer, torch.optim.Adam)
    assert group["lr"] == 0.001 and group["weight_decay"] == 0.01
    assert group["betas"] == (0.8, 0.9)


def test_build_sgd(model: torch.nn.Module, optimizers: dict[str, dict[str, Any]]) -> None:
    optimizer: torch.optim.Optimizer = build_optimizer(model, OptimizerConfig(type="sgd", optimizers=optimizers))
    assert isinstance(optimizer, torch.optim.SGD)
    assert optimizer.param_groups[0]["momentum"] == 0.9


def test_build_rmsprop(model: torch.nn.Module, optimizers: dict[str, dict[str, Any]]) -> None:
    optimizer: torch.optim.Optimizer = build_optimizer(model, OptimizerConfig(type="rmsprop", optimizers=optimizers))
    assert isinstance(optimizer, torch.optim.RMSprop)
    assert optimizer.param_groups[0]["alpha"] == 0.95


def test_optimizer_covers_all_model_parameters(config: ConfigContent) -> None:
    model: torch.nn.Module = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.Linear(8, 2))
    optimizer: torch.optim.Optimizer = build_optimizer(model, config.optimizer)
    optimized: set[int] = {id(parameter) for group in optimizer.param_groups for parameter in group["params"]}
    assert optimized == {id(parameter) for parameter in model.parameters()}


def test_build_optimizer_type_not_in_config_raises(
    model: torch.nn.Module,
    optimizers: dict[str, dict[str, Any]],
) -> None:
    with pytest.raises(ValueError, match="not found"):
        build_optimizer(model, OptimizerConfig(type="adamw", optimizers=optimizers))


def test_build_metrics_preserves_names_and_order() -> None:
    metrics: dict[str, Callable[..., dict[str, Any]]] = build_metrics(MetricConfig(metrics=["hd95", "dice_score"]))
    assert list(metrics) == ["hd95", "dice_score"]
    assert metrics["hd95"] is hd95 and metrics["dice_score"] is dice_score


def test_build_metrics_unknown_name_raises() -> None:
    with pytest.raises(ValueError, match="accuracy"):
        build_metrics(MetricConfig(metrics=["accuracy"]))


@pytest.fixture
def schedulers() -> dict[str, dict[str, float]]:
    return {"cosine": {"min_lr": 1e-6},
            "one_cycle": {"max_lr": 0.01, "pct_start": 0.3, "div_factor": 25, "final_div_factor": 1e4}}


@pytest.fixture
def optimizer(model: torch.nn.Module) -> torch.optim.Optimizer:
    return torch.optim.SGD(model.parameters(), lr=0.1)


def test_build_cosine_scheduler_anneals_over_all_epochs(
    optimizer: torch.optim.Optimizer,
    schedulers: dict[str, dict[str, float]],
) -> None:
    scheduler: LRScheduler | None = build_scheduler(optimizer, SchedulerConfig("cosine", schedulers),
                                                     epochs=10, steps_per_epoch=5)
    assert isinstance(scheduler, torch.optim.lr_scheduler.CosineAnnealingLR)
    for _epoch in range(10):
        optimizer.step()
        scheduler.step()
    assert optimizer.param_groups[0]["lr"] == pytest.approx(1e-6)


def test_build_one_cycle_scheduler(optimizer: torch.optim.Optimizer, schedulers: dict[str, dict[str, float]]) -> None:
    scheduler: LRScheduler | None = build_scheduler(optimizer, SchedulerConfig("one_cycle", schedulers),
                                                     epochs=4, steps_per_epoch=5)
    assert isinstance(scheduler, torch.optim.lr_scheduler.OneCycleLR)
    assert scheduler.total_steps == 20
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.01 / 25)


@pytest.mark.parametrize("disabled", ["none", "null", "off"])
def test_disabled_scheduler_returns_none(
    optimizer: torch.optim.Optimizer,
    disabled: str,
    schedulers: dict[str, dict[str, float]],
) -> None:
    assert build_scheduler(optimizer, SchedulerConfig(disabled, schedulers), 10, 5) is None


def test_missing_scheduler_config_returns_none(optimizer: torch.optim.Optimizer) -> None:
    assert build_scheduler(optimizer, None, 10, 5) is None


def test_scheduler_type_not_in_config_raises(
    optimizer: torch.optim.Optimizer,
    schedulers: dict[str, dict[str, float]],
) -> None:
    with pytest.raises(ValueError, match="not found"):
        build_scheduler(optimizer, SchedulerConfig("step", schedulers), 10, 5)
