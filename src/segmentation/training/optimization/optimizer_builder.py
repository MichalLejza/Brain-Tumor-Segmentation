import torch
from torch import nn

from segmentation.config import OptimizerConfig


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
