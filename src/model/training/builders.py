from typing import Callable

import torch
from torch import nn

from src.dataset_handler.datahandler import DataHandler
from src.model.core.model import UNet
from src.model.training.losses import DiceLoss, DiceBCELoss
from src.model.training.metrics import get_metric


def build_model(config: dict) -> nn.Module:
    return UNet(
        input_channels=config["input_channels"],
        output_channels=config["output_channels"],
        encoder_channels=config["encoder_channels"],
        middle_channels=config["middle_channels"],
        decoder_channels=config["decoder_channels"],
        activation_encoder=config["activation"]["encoder"],
        activation_decoder=config["activation"]["decoder"],
        output_activation=config["activation"]["output"],
        dropout_enabled=config["dropout"]["enabled"],
        dropout=config["dropout"]["rate"],
        initializer=config["initializer"],
    )

def build_loss(config: dict) -> nn.Module:
    loss_type: str = config.get("type", "dice").lower()

    if loss_type == "dice":
        return DiceLoss()
    elif loss_type == "dice_bce":
        dice_weight = config.get("dice_weight", 0.7)
        bce_weight = config.get("bce_weight", 0.3)
        return DiceBCELoss(
            alpha=dice_weight,
            beta=bce_weight,
        )
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")


def build_optimizer(model, config: dict) -> torch.optim.Optimizer:
    optimizer_type: str = config.get("type", "adam").lower()

    lr: float = config.get("lr", 1e-3)
    weight_decay: float = config.get("weight_decay", 0)

    if optimizer_type == "adam":
        betas= config.get("betas")
        return torch.optim.Adam(
            params=model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
            betas=tuple(betas)
        )
    elif optimizer_type == "sgd":
        momentum: float = config.get("momentum", 0.9)
        return torch.optim.SGD(
            params=model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
            momentum=momentum,
            nesterov=True
        )
    else:
        raise ValueError(f"Unknown optimizer type: {optimizer_type}")

def build_metrics(config: list[str]) -> dict[str, Callable]:
    if not config:
        raise ValueError("No metrics specified in config['metrics'].")

    metrics: dict[str, Callable] = {}

    for name in config:
        try:
            metric_fn = get_metric(name)
        except ValueError as e:
            raise ValueError(f"Invalid metric '{name}' in config: {e}")
        metrics[name] = metric_fn

    return metrics

def build_scheduler(optimizer: torch.optim.Optimizer, config: dict):
    sched_type = config.get("type", "none").lower()

    if sched_type in ("none", "null", "off"):
        return None

    if sched_type == "reduce_lr_on_plateau":
        factor = config.get("factor", 0.1)
        patience = config.get("patience", 3)
        min_lr = config.get("min_lr", 1e-7)

        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=factor,
            patience=patience,
            min_lr=min_lr
        )

    if sched_type == "step_lr":
        step_size = config.get("step_size", 10)
        gamma = config.get("gamma", 0.1)

        return torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=step_size,
            gamma=gamma
        )

    if sched_type == "cosine_annealing":
        t_max = config.get("t_max", 50)
        min_lr = config.get("min_lr", 0.0)

        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=t_max,
            eta_min=min_lr
        )

    raise ValueError(
        f"Unknown scheduler type '{sched_type}'. "
        f"Supported types: reduce_lr_on_plateau, step_lr, cosine_annealing, none"
    )

def build_data_handler() -> tuple:
    data_handler = DataHandler()
    data_loaders = (data_handler.get_loader("train"), data_handler.get_loader("test"))
    return data_loaders
