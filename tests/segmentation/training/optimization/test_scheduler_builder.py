import pytest
import torch
from torch.optim.lr_scheduler import LRScheduler

from segmentation.config import SchedulerConfig
from segmentation.training import build_scheduler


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
