from typing import Callable, Any
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm


def validate_one_epoch(*, model: nn.Module, loader: DataLoader, val_metrics: dict[str, Callable[..., dict[str, Any]]],
                       device: torch.device, loss_fn: nn.Module, num_classes: int) -> tuple[float, dict[str, dict[str, Any]]]:
    """
    Run validation for a single epoch and aggregate loss + metrics over the whole loader.

    The function:
      - switches the model to eval() mode,
      - disables gradient computation (torch.no_grad),
      - iterates over (images, masks) batches from `loader`,
      - computes model outputs and validation loss,
      - computes metrics from `val_metrics` and aggregates them safely.

    Metrics contract:
      - Each metric function in `val_metrics` is expected to return a dict with keys:
          - "mean": scalar value for the batch
          - "per_class": mapping {class_index: value} for the batch
      - Some classes may be absent in a given batch, so per-class aggregation is tracked
        with per-class counts to avoid bias.

    Returned structure:
      (epoch_loss, epoch_metrics)
        epoch_loss: float
        epoch_metrics: dict where each metric name maps to:
            {
              "mean": float,
              "per_class": dict[int, float]
            }

    Notes:
      - If the loader is empty, the function returns zeros for loss and metrics.

    :param model: Model to validate.
    :param loader: DataLoader yielding batches of (images, masks).
    :param val_metrics: Mapping from metric name to metric callable.
                        (Uses built-in `callable` to avoid typing.Callable.)
    :param device: Target device for computation (CPU/CUDA).
    :param loss_fn: Loss module used to compute validation loss.
    :param num_classes: Number of classes passed to metric functions.
    :return: Tuple(epoch_loss, epoch_metrics).
    """

    model.eval()

    running_loss: float = 0.0
    total_batches: int = len(loader)

    # Track sums and counts to avoid bias when classes are absent in some batches
    metrics_sum: dict[str, dict[str, Any]] = {
        name: {"mean": 0.0, "per_class": {}, "per_class_count": {}}
        for name in val_metrics
    }

    if total_batches == 0:
        return 0.0, {name: {"mean": 0.0, "per_class": {}} for name in val_metrics}

    with torch.no_grad():
        pbar = tqdm(loader, desc="Validating", leave=False)

        for batch_idx, (images, masks) in enumerate(pbar, start=1):
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            outputs: torch.Tensor = model(images)
            loss: torch.Tensor = loss_fn(outputs, masks)

            running_loss += float(loss.item())
            pbar.set_postfix({"loss": running_loss / batch_idx})

            # Metrics
            for metric_name, metric_fn in val_metrics.items():
                metric_dict = metric_fn(outputs, masks, num_classes=num_classes)

                mean_value = float(metric_dict["mean"])
                metrics_sum[metric_name]["mean"] += mean_value

                for cls_idx, cls_value in metric_dict["per_class"].items():
                    cls_idx = int(cls_idx)
                    cls_value = float(cls_value)

                    if cls_idx not in metrics_sum[metric_name]["per_class"]:
                        metrics_sum[metric_name]["per_class"][cls_idx] = 0.0
                        metrics_sum[metric_name]["per_class_count"][cls_idx] = 0

                    metrics_sum[metric_name]["per_class"][cls_idx] += cls_value
                    metrics_sum[metric_name]["per_class_count"][cls_idx] += 1

    epoch_loss: float = running_loss / total_batches

    epoch_metrics: dict[str, dict[str, Any]] = {}
    for name in val_metrics:
        mean_avg: float = metrics_sum[name]["mean"] / total_batches

        per_class_avg: dict[int, float] = {}
        for cls, total in metrics_sum[name]["per_class"].items():
            count: int = metrics_sum[name]["per_class_count"][cls]
            per_class_avg[cls] = total / max(count, 1)

        epoch_metrics[name] = {"mean": mean_avg, "per_class": per_class_avg}

    return epoch_loss, epoch_metrics
