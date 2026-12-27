from pathlib import Path
from typing import Any

import pytest
import torch

from segmentation.config import ConfigContent, OptimizerConfig, load_config
from segmentation.training import build_optimizer


@pytest.fixture
def config(config_path: Path) -> ConfigContent:
    return load_config(config_path)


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
