from collections.abc import Callable
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from segmentation.training.metric_totals import add_batch_metrics, average_metrics, create_metric_totals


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
