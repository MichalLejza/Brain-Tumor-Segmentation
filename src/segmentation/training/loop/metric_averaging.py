from collections.abc import Callable
from typing import Any

import torch


def create_metric_totals(metric_names: list[str]) -> dict[str, dict[str, Any]]:
    """
    Empty running totals for a set of metrics, filled by :func:`add_batch_metrics`.

    Per-class values are counted separately from the batch count, so a class that some
    metric leaves out of a batch does not bias its average.
    """
    return {name: {"mean_sum": 0.0, "per_class_sum": {}, "per_class_count": {}} for name in metric_names}


def add_batch_metrics(
    totals: dict[str, dict[str, Any]],
    metric_functions: dict[str, Callable[..., dict[str, Any]]],
    outputs: torch.Tensor,
    masks: torch.Tensor,
    num_classes: int,
) -> None:
    """
    Compute every metric on one batch and add the results to `totals` in place.

    :param totals: Running totals from :func:`create_metric_totals`.
    :param metric_functions: Metric name -> function returning {"mean", "per_class"}.
    :param outputs: Model logits of shape (B, C, H, W), detached from the graph.
    :param masks: Ground-truth labels of shape (B, 1, H, W).
    :param num_classes: Number of classes passed to each metric.
    """
    for metric_name, metric_function in metric_functions.items():
        result: dict[str, Any] = metric_function(outputs, masks, num_classes=num_classes)
        metric_totals: dict[str, Any] = totals[metric_name]
        metric_totals["mean_sum"] += float(result["mean"])
        for class_index, class_value in result["per_class"].items():
            key: int = int(class_index)
            metric_totals["per_class_sum"][key] = metric_totals["per_class_sum"].get(key, 0.0) + float(class_value)
            metric_totals["per_class_count"][key] = metric_totals["per_class_count"].get(key, 0) + 1


def average_metrics(totals: dict[str, dict[str, Any]], batch_count: int) -> dict[str, dict[str, Any]]:
    """
    Turn running totals into epoch averages.

    :param totals: Running totals filled by :func:`add_batch_metrics`.
    :param batch_count: Number of batches seen; 0 gives a mean of 0.0 and no per-class values.
    :return: Metric name -> {"mean": float, "per_class": {class_index: float}}.
    """
    averages: dict[str, dict[str, Any]] = {}
    for metric_name, metric_totals in totals.items():
        per_class: dict[int, float] = {
            class_index: class_sum / metric_totals["per_class_count"][class_index]
            for class_index, class_sum in metric_totals["per_class_sum"].items()
        }
        averages[metric_name] = {"mean": metric_totals["mean_sum"] / max(batch_count, 1), "per_class": per_class}
    return averages
