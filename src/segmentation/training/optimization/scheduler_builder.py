import torch
from torch.optim.lr_scheduler import LRScheduler

from segmentation.config import SchedulerConfig


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    scheduler_config: SchedulerConfig,
    epochs: int,
    steps_per_epoch: int,
) -> LRScheduler | None:
    """
    Build a learning-rate scheduler based on configuration.

    Supported scheduler types (by `scheduler_config.type`):
      - "cosine"    -> torch.optim.lr_scheduler.CosineAnnealingLR
      - "one_cycle" -> torch.optim.lr_scheduler.OneCycleLR
      - "none"/"null"/"off" or missing config -> returns None

    Parameters are taken from:
        scheduler_config.schedulers[scheduler_type]

    :param optimizer: Optimizer instance whose learning rate will be scheduled.
    :param scheduler_config: Scheduler configuration object.
    :param epochs: Number of training epochs.
    :param steps_per_epoch: Number of optimizer steps per epoch (needed for OneCycleLR).
    :return: Scheduler instance or None if disabled.
    :raises ValueError: If scheduler type is unknown or missing from configuration.
    """
    if scheduler_config is None or scheduler_config.type in ("none", "null", "off"):
        return None

    scheduler_type: str = scheduler_config.type
    all_schedulers: dict = scheduler_config.schedulers

    if scheduler_type not in all_schedulers:
        raise ValueError(
            f"Scheduler type '{scheduler_type}' not found in scheduler.schedulers section."
        )

    scheduler_params: dict = all_schedulers[scheduler_type]

    if scheduler_type == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=int(epochs),
            eta_min=float(scheduler_params.get("min_lr", 1e-6)),
        )

    elif scheduler_type == "one_cycle":
        return torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=float(scheduler_params.get("max_lr", 1e-3)),
            steps_per_epoch=steps_per_epoch,
            epochs=epochs,
            pct_start=float(scheduler_params.get("pct_start", 0.3)),
            anneal_strategy="cos",
            div_factor=float(scheduler_params.get("div_factor", 25)),
            final_div_factor=float(scheduler_params.get("final_div_factor", 1e4)),
        )

    else:
        raise ValueError(f"Unknown scheduler type: {scheduler_type}")
