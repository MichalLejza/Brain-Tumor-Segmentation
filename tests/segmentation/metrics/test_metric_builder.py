from collections.abc import Callable
from typing import Any

import pytest

from segmentation.config import MetricConfig
from segmentation.metrics import (
    build_metrics,
    dice_score,
    get_metric,
    hd95,
    iou_score,
    precision,
    recall,
    specificity,
)


@pytest.mark.parametrize(
    "name, fn",
    [("dice_score", dice_score), ("iou_score", iou_score), ("precision", precision),
     ("recall", recall), ("specificity", specificity), ("hd95", hd95), ("DICE_SCORE", dice_score)],
)
def test_get_metric_resolves_names(name: str, fn: Callable[..., dict[str, Any]]) -> None:
    assert get_metric(name) is fn


def test_get_metric_unknown_name_raises() -> None:
    with pytest.raises(ValueError, match="Unknown metric"):
        get_metric("accuracy")


def test_build_metrics_preserves_names_and_order() -> None:
    metrics: dict[str, Callable[..., dict[str, Any]]] = build_metrics(MetricConfig(metrics=["hd95", "dice_score"]))
    assert list(metrics) == ["hd95", "dice_score"]
    assert metrics["hd95"] is hd95 and metrics["dice_score"] is dice_score


def test_build_metrics_unknown_name_raises() -> None:
    with pytest.raises(ValueError, match="accuracy"):
        build_metrics(MetricConfig(metrics=["accuracy"]))
