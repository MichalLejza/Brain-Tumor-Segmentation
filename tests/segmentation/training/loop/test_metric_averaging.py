from typing import Any

import pytest
import torch

from segmentation.training.loop.metric_averaging import add_batch_metrics, average_metrics, create_metric_totals


def scripted_metric(results: list[dict[str, Any]]) -> Any:
    """A metric function that returns the given results one batch at a time."""
    remaining: list[dict[str, Any]] = list(results)
    return lambda outputs, masks, num_classes: remaining.pop(0)


def test_average_over_batches() -> None:
    metric: Any = scripted_metric([{"mean": 0.2, "per_class": {0: 0.1, 1: 0.3}},
                                   {"mean": 0.4, "per_class": {0: 0.3, 1: 0.5}}])
    totals: dict[str, dict[str, Any]] = create_metric_totals(["score"])
    for _batch in range(2):
        add_batch_metrics(totals, {"score": metric}, torch.zeros(1), torch.zeros(1), num_classes=2)

    averages: dict[str, dict[str, Any]] = average_metrics(totals, batch_count=2)
    assert averages["score"]["mean"] == pytest.approx(0.3)
    assert averages["score"]["per_class"] == pytest.approx({0: 0.2, 1: 0.4})


def test_class_missing_from_a_batch_is_averaged_over_its_own_count() -> None:
    metric: Any = scripted_metric([{"mean": 0.5, "per_class": {0: 0.5, 1: 0.9}},
                                   {"mean": 0.5, "per_class": {0: 0.5}}])
    totals: dict[str, dict[str, Any]] = create_metric_totals(["score"])
    for _batch in range(2):
        add_batch_metrics(totals, {"score": metric}, torch.zeros(1), torch.zeros(1), num_classes=2)

    assert average_metrics(totals, batch_count=2)["score"]["per_class"][1] == pytest.approx(0.9)


def test_no_batches_gives_zero_mean_and_no_classes() -> None:
    assert average_metrics(create_metric_totals(["score"]), batch_count=0) == {
        "score": {"mean": 0.0, "per_class": {}}
    }
