from typing import Callable

import torch
from torch import nn

from src.model.core.model import UNet
from src.model.functional.losses import CombinedLoss
from src.model.functional.metrics import get_metric
from src.config_load.model_load import *


def build_model(model_config: Model, activation_config: Activations) -> nn.Module:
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
        dropout=model_config.dropout,
        initializer=model_config.initializer
    )

def build_loss(loss_config: LossFunction) -> nn.Module:
    """

    :param loss_config:
    :return:
    """
    if loss_config.type == "combined":
        return CombinedLoss(gamma=loss_config.gamma, dice_weight=loss_config.dice_weight, focal_weight=loss_config.focal_weight)
    else:
        raise ValueError(f"Unknown loss type: {loss_config.type}")

def build_optimizer(model, optimizer_config: Optimizer) -> torch.optim.Optimizer:
    """

    :param model:
    :param optimizer_config:
    :return:
    """
    if optimizer_config.type == "adam":
        return torch.optim.Adam(
            params=model.parameters(),
            lr=optimizer_config.lr,
            weight_decay=optimizer_config.weight_decay,
            betas=tuple(optimizer_config.betas),
        )
    elif optimizer_config.type== "sgd":
        return torch.optim.SGD(
            params=model.parameters(),
            lr=optimizer_config.lr,
            weight_decay=optimizer_config.weight_decay,
            momentum=optimizer_config.momentum,
        )
    else:
        raise ValueError(f"Unknown optimizer type: {optimizer_config.type}")

def build_metrics(metrics_config: Metrics) -> dict[str, Callable]:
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

def build_scheduler(optimizer: torch.optim.Optimizer, scheduler_config: Scheduler):
    """

    :param optimizer:
    :param scheduler_config:
    :return:
    """
    if scheduler_config.type in ("none", "null", "off"):
        return None
    if scheduler_config.type == "reduce_lr_on_plateau":
        factor = scheduler_config.factor
        patience = scheduler_config.patience
        min_lr = scheduler_config.min_lr
        return torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=factor, patience=patience, min_lr=min_lr)
    if scheduler_config.type == "step_lr":
        step_size = scheduler_config.step_size
        gamma = scheduler_config.gamma
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)

    raise ValueError(f"Unknown scheduler type '{scheduler_config.type}'.")
