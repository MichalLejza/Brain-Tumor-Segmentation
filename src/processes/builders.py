from typing import Callable

import torch
from torch import nn

from src.model.core.model import UNet
from src.model.functional.losses import CombinedLoss, DiceLoss, FocalLoss
from src.model.functional.metrics import get_metric
from src.config_load.model_load import *


def build_model(model_config: ModelConfig, activation_config: ActivationConfig) -> nn.Module:
    """

    :param model_config:
    :param activation_config:
    :return:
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
        dropout=model_config.dropout["rate"],
        initializer=model_config.initializer
    )

def build_loss(loss_config: LossConfig) -> nn.Module:
    """

    :param loss_config:
    :return:
    """
    if loss_config is None:
        raise ValueError("Loss configuration is missing.")

    loss_type = loss_config.type
    all_types = loss_config.types
    loss_params = all_types[loss_type]

    if loss_type == "dice":
        eps: float = float(loss_params.get("eps", 1e-6))
        return DiceLoss(eps=eps)
    elif loss_type == "focal":
        gamma: float = float(loss_params.get("gamma", 0.5))
        return FocalLoss(gamma=gamma)
    elif loss_type == "combined":
        dice_weight: float = float(loss_params.get("dice_weight", 0.5))
        focal_weight: float = float(loss_params.get("focal_weight", 0.5))
        dice_params = all_types.get("dice", {})
        focal_params = all_types.get("focal", {})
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

def build_optimizer(model, optimizer_config: OptimizerConfig) -> torch.optim.Optimizer:
    """

    :param model:
    :param optimizer_config:
    :return:
    """
    if optimizer_config is None:
        raise ValueError("Optimizer configuration is missing.")

    optimizer_type = optimizer_config.type
    all_types = optimizer_config.optimizers

    if optimizer_type not in all_types:
        raise ValueError(
            f"Optimizer type '{optimizer_type}' not found in optimizer.optimizers section."
        )

    optimizer_params = all_types[optimizer_type]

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

def build_metrics(metrics_config: MetricConfig) -> dict[str, Callable]:
    """

    :param metrics_config:
    :return:
    """
    metrics: dict[str, Callable] = {}

    for name in metrics_config.metrics:
        try:
            metric_fn = get_metric(name)
        except ValueError as e:
            raise ValueError(f"Invalid metric '{name}' in config: {e}")
        metrics[name] = metric_fn

    return metrics

def build_scheduler(optimizer: torch.optim.Optimizer, scheduler_config: SchedulerConfig, epochs: int, steps_per_epoch: int):
    """

    :param steps_per_epoch:
    :param epochs:
    :param optimizer:
    :param scheduler_config:
    :return:
    """
    if scheduler_config is None or scheduler_config.type in ("none", "null", "off"):
        return None
    scheduler_type = scheduler_config.type
    all_schedulers = scheduler_config.schedulers

    if scheduler_type not in all_schedulers:
        raise ValueError(f"Scheduler type '{scheduler_type}' not found in scheduler.schedulers section.")

    scheduler_params = all_schedulers[scheduler_type]

    if scheduler_type == "cosine_warm_restart":
        return torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer,
            T_0=int(scheduler_params.get("t0", 10)),
            T_mult=int(scheduler_params.get("t_mult", 1)),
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
