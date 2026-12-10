from collections.abc import Callable
from typing import Any

import torch
from torch import nn
from torch.optim.lr_scheduler import LRScheduler

from segmentation.config import (
    ActivationConfig,
    LossConfig,
    MetricConfig,
    ModelConfig,
    OptimizerConfig,
    SchedulerConfig,
)
from segmentation.losses import CombinedLoss, DiceLoss, FocalLoss
from segmentation.metrics import get_metric
from segmentation.models.unet import UNet


def build_model(model_config: ModelConfig, activation_config: ActivationConfig) -> nn.Module:
    """
    Build a U-Net model instance from configuration objects.

    The function maps configuration fields onto the UNet constructor, including:
      - channel definitions (input/output/encoder/middle/decoder)
      - activation settings for encoder and decoder parts
      - normalization and dropout configuration
      - weight initialization strategy

    :param model_config: Model configuration object (channels, normalization, dropout, initializer, etc.).
    :param activation_config: Activation configuration object for encoder and decoder.
    :return: Initialized nn.Module (UNet).
    """
    return UNet(
        input_channels=model_config.input_channels,
        output_channels=model_config.output_classes,
        encoder_channels=model_config.encoder_channels,
        middle_channels=model_config.middle_channels,
        decoder_channels=model_config.decoder_channels,
        activation_encoder=activation_config.encoder,
        activation_decoder=activation_config.decoder,
        normalization=model_config.normalization,
        dropout=model_config.dropout,
        initializer=model_config.initializer,
    )


def build_loss(loss_config: LossConfig) -> nn.Module:
    """
    Build a loss function module based on the provided loss configuration.

    Supported loss types (by `loss_config.type`):
      - "dice"      -> DiceLoss
      - "focal"     -> FocalLoss
      - "combined"  -> CombinedLoss (Dice + Focal with configurable weights)

    Notes:
      - Parameters are taken from `loss_config.types[loss_type]`.
      - For "combined", dice/focal internal params may be looked up from
        `loss_config.types["dice"]` and `loss_config.types["focal"]`.

    :param loss_config: Loss configuration object describing which loss to use and its parameters.
    :return: Loss module instance.
    :raises ValueError: If loss_config is missing or loss type is unknown.
    """
    if loss_config is None:
        raise ValueError("Loss configuration is missing.")

    loss_type: str = loss_config.type
    all_types: dict = loss_config.types
    loss_params: dict = all_types[loss_type]

    if loss_type == "dice":
        eps: float = float(loss_params.get("eps", 1e-6))
        return DiceLoss(eps=eps)

    elif loss_type == "focal":
        gamma: float = float(loss_params.get("gamma", 0.5))
        return FocalLoss(gamma=gamma)

    elif loss_type == "combined":
        dice_weight: float = float(loss_params.get("dice_weight", 0.5))
        focal_weight: float = float(loss_params.get("focal_weight", 0.5))

        # The combined loss takes eps and gamma from the standalone dice/focal blocks.
        dice_params: dict = all_types.get("dice", {})
        focal_params: dict = all_types.get("focal", {})

        eps: float = float(dice_params.get("eps", 1e-6))
        gamma: float = float(focal_params.get("gamma", 0.5))

        return CombinedLoss(
            eps=eps,
            gamma=gamma,
            dice_weight=dice_weight,
            focal_weight=focal_weight,
        )

    else:
        raise ValueError(f"Unknown loss type: {loss_config.type}")


def build_optimizer(model: nn.Module, optimizer_config: OptimizerConfig) -> torch.optim.Optimizer:
    """
    Build an optimizer for the given model based on configuration.

    Supported optimizer types (by `optimizer_config.type`):
      - "adam"    -> torch.optim.Adam
      - "sgd"     -> torch.optim.SGD
      - "rmsprop" -> torch.optim.RMSprop

    Parameters are taken from:
        optimizer_config.optimizers[optimizer_type]

    :param model: Model whose parameters will be optimized.
    :param optimizer_config: Optimizer configuration object.
    :return: torch.optim.Optimizer instance.
    :raises ValueError: If optimizer_config is missing or optimizer type is unknown.
    """
    if optimizer_config is None:
        raise ValueError("Optimizer configuration is missing.")

    optimizer_type: str = optimizer_config.type
    all_types: dict = optimizer_config.optimizers

    if optimizer_type not in all_types:
        raise ValueError(
            f"Optimizer type '{optimizer_type}' not found in optimizer.optimizers section."
        )

    optimizer_params: dict = all_types[optimizer_type]

    if optimizer_type == "adam":
        return torch.optim.Adam(
            params=model.parameters(),
            lr=float(optimizer_params.get("lr", 1e-3)),
            weight_decay=float(optimizer_params.get("weight_decay", 0.0)),
            betas=tuple(optimizer_params.get("betas", (0.9, 0.999))),
        )

    elif optimizer_type == "sgd":
        return torch.optim.SGD(
            params=model.parameters(),
            lr=float(optimizer_params.get("lr", 1e-3)),
            weight_decay=float(optimizer_params.get("weight_decay", 0.0)),
            momentum=float(optimizer_params.get("momentum", 0.0)),
        )

    elif optimizer_type == "rmsprop":
        return torch.optim.RMSprop(
            params=model.parameters(),
            lr=float(optimizer_params.get("lr", 1e-3)),
            alpha=float(optimizer_params.get("alpha", 0.99)),
            momentum=float(optimizer_params.get("momentum", 0.0)),
            weight_decay=float(optimizer_params.get("weight_decay", 0.0)),
        )

    else:
        raise ValueError(f"Unknown optimizer type: {optimizer_type}")


def build_metrics(metrics_config: MetricConfig) -> dict[str, Callable[..., dict[str, Any]]]:
    """
    Build a dictionary of metric functions based on configuration.

    The function uses `get_metric(name)` to resolve each metric name into a callable.
    Returned mapping format:
        {
            "metric_name": metric_fn,
            ...
        }

    :param metrics_config: Metric configuration containing a list of metric names.
    :return: Dictionary mapping metric name to metric function.
    :raises ValueError: If a metric name is invalid.
    """
    metrics: dict[str, Callable[..., dict[str, Any]]] = {}
    for name in metrics_config.metrics:
        try:
            metrics[name] = get_metric(name)
        except ValueError as error:
            raise ValueError(f"Invalid metric '{name}' in config: {error}") from error
    return metrics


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
