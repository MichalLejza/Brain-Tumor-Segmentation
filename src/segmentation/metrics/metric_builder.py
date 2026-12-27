from collections.abc import Callable
from typing import Any

from segmentation.config import MetricConfig
from segmentation.metrics.hausdorff_distance import hd95
from segmentation.metrics.pixel_metrics import dice_score, iou_score, precision, recall, specificity


def get_metric(name: str) -> Callable[..., dict[str, Any]]:
    """
    Look up a metric function by its config name (case-insensitive).

    :raises ValueError: If the name is unknown.
    """
    metrics_by_name: dict[str, Callable[..., dict[str, Any]]] = {
        "dice_score": dice_score,
        "iou_score": iou_score,
        "recall": recall,
        "precision": precision,
        "specificity": specificity,
        "hd95": hd95,
    }
    metric_name: str = name.lower()
    if metric_name not in metrics_by_name:
        raise ValueError(f"Unknown metric: {metric_name}")
    return metrics_by_name[metric_name]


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
