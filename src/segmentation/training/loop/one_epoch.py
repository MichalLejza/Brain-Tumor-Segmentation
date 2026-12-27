from collections.abc import Callable
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from segmentation.training.loop.metric_averaging import add_batch_metrics, average_metrics, create_metric_totals


def optimization_step(loss: torch.Tensor, optimizer: torch.optim.Optimizer,
                      scaler: torch.amp.GradScaler | None, mixed_precision: bool) -> None:
    """
    Backpropagate `loss` and update the weights, through the GradScaler under mixed precision.

    :raises ValueError: If mixed precision is on but no scaler is given.
    """
    if not mixed_precision:
        loss.backward()
        optimizer.step()
        return
    if scaler is None:
        raise ValueError("mixed_precision=True requires a GradScaler instance.")
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()


def train_one_epoch(*,
                    model: nn.Module,
                    loader: DataLoader,
                    train_metrics: dict[str, Callable[..., dict[str, Any]]],
                    device: torch.device,
                    optimizer: torch.optim.Optimizer,
                    mixed_precision: bool,
                    loss_fn: nn.Module,
                    scaler: torch.amp.GradScaler | None,
                    num_classes: int
                    ) -> tuple[float, dict[str, dict[str, Any]]]:
    """
    Train the model for one pass over the loader.

    :param model: Model to train; switched to train mode.
    :param loader: Yields (images, masks) batches.
    :param train_metrics: Metric name -> function returning {"mean", "per_class"}.
    :param device: Device to run on.
    :param optimizer: Optimizer updating the model.
    :param mixed_precision: Run forward and loss under autocast and scale gradients.
    :param loss_fn: Loss module.
    :param scaler: GradScaler, required when `mixed_precision` is True.
    :param num_classes: Number of classes passed to the metrics.
    :return: (mean batch loss, metric name -> {"mean", "per_class"}); zeros for an empty loader.
    :raises ValueError: If mixed precision is on but no scaler is given.
    """
    model.train()
    running_loss: float = 0.0
    totals: dict[str, dict[str, Any]] = create_metric_totals(list(train_metrics))

    progress_bar: tqdm = tqdm(loader, desc="Training", leave=False)
    for batch_number, (loaded_images, loaded_masks) in enumerate(progress_bar, start=1):
        images: torch.Tensor = loaded_images.to(device, non_blocking=True)
        masks: torch.Tensor = loaded_masks.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=mixed_precision):
            outputs: torch.Tensor = model(images)
            loss: torch.Tensor = loss_fn(outputs, masks)
        optimization_step(loss, optimizer, scaler, mixed_precision)

        running_loss += float(loss.item())
        with torch.no_grad():
            add_batch_metrics(totals, train_metrics, outputs.detach(), masks, num_classes)
        progress_bar.set_postfix({"loss": running_loss / batch_number})

    batch_count: int = len(loader)
    return running_loss / max(batch_count, 1), average_metrics(totals, batch_count)


def validate_one_epoch(*, model: nn.Module, loader: DataLoader, val_metrics: dict[str, Callable[..., dict[str, Any]]],
                       device: torch.device, loss_fn: nn.Module,
                       num_classes: int) -> tuple[float, dict[str, dict[str, Any]]]:
    """
    Evaluate the model on a whole loader without gradients.

    :param model: Model to evaluate; switched to eval mode.
    :param loader: Yields (images, masks) batches.
    :param val_metrics: Metric name -> function returning {"mean", "per_class"}.
    :param device: Device to run on.
    :param loss_fn: Loss module.
    :param num_classes: Number of classes passed to the metrics.
    :return: (mean batch loss, metric name -> {"mean", "per_class"}); zeros for an empty loader.
    """
    model.eval()
    running_loss: float = 0.0
    totals: dict[str, dict[str, Any]] = create_metric_totals(list(val_metrics))

    with torch.no_grad():
        progress_bar: tqdm = tqdm(loader, desc="Validating", leave=False)
        for batch_number, (loaded_images, loaded_masks) in enumerate(progress_bar, start=1):
            images: torch.Tensor = loaded_images.to(device, non_blocking=True)
            masks: torch.Tensor = loaded_masks.to(device, non_blocking=True)

            outputs: torch.Tensor = model(images)
            running_loss += float(loss_fn(outputs, masks).item())
            add_batch_metrics(totals, val_metrics, outputs, masks, num_classes)
            progress_bar.set_postfix({"loss": running_loss / batch_number})

    batch_count: int = len(loader)
    return running_loss / max(batch_count, 1), average_metrics(totals, batch_count)
