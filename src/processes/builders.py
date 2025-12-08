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

def build_scheduler(optimizer: torch.optim.Optimizer, scheduler_config: Scheduler, epochs: int, steps_per_epoch: int):
    """

    :param steps_per_epoch:
    :param epochs:
    :param optimizer:
    :param scheduler_config:
    :return:
    """
    if scheduler_config.type in ("none", "null", "off"):
        return None

    if scheduler_config.type == "cosine_warm_restarts":
        return torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer,
            T_0=scheduler_config.schedulers["cosine_warm_restart"]["t0"],
            T_mult=scheduler_config.schedulers["cosine_warm_restart"]["t_mult"],
            eta_min=float(scheduler_config.schedulers["cosine_warm_restart"]["min_lr"])
        )
    elif scheduler_config.type == "one_cycle":
        return torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=float(scheduler_config.schedulers["one_cycle"]["max_lr"]),
            steps_per_epoch=steps_per_epoch,
            epochs=epochs,
            pct_start=scheduler_config.schedulers["one_cycle"]["pct_start"],
            anneal_strategy="cos",
            div_factor=scheduler_config.schedulers["one_cycle"]["div_factor"],
            final_div_factor=float(scheduler_config.schedulers["one_cycle"]["final_div_factor"])
        )

    raise ValueError(f"Unknown scheduler type '{scheduler_config.type}'.")
