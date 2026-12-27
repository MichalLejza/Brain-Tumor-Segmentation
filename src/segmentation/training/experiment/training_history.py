import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any


def split_values(split_results: dict[str, Any],
                 class_keys: tuple[str, ...]) -> Iterator[tuple[str, str, float | None]]:
    """
    Flatten one split of an epoch_N.json file into (bucket, metric name, value) triples.

    The bucket is "mean" or a class key. The loss only has a mean, so its per-class
    entries are None, which keeps every series the same length.
    """
    yield "mean", "loss", split_results.get("loss")
    for class_key in class_keys:
        yield class_key, "loss", None
    for metric_name, metric_values in split_results.get("metrics", {}).items():
        yield "mean", metric_name, metric_values.get("mean")
        per_class: dict[str, float] = metric_values.get("per_class", {})
        for class_key in class_keys:
            yield class_key, metric_name, per_class.get(class_key)


def load_data(experiment_path: str, class_keys: tuple[str, ...] = ("0", "1", "2", "3")) -> dict[str, Any]:
    """
    Load the training history written by the trainer (metrics/epoch_N.json) for plotting.

    :param experiment_path: Experiment directory containing the ``metrics`` folder.
    :param class_keys: Class indices as stored in the JSON files.
    :return: {"epoch": [1, 2, ...],
              "train" | "val": {"mean" | class_key: {metric_name: [value per epoch]}}}.
             The loss is stored as metric "loss"; a value missing in some epoch is None.
    """
    epoch_files: list[Path] = sorted(
        (Path(experiment_path) / "metrics").glob("epoch_*.json"),
        key=lambda path: int(path.stem.split("_")[1]),
    )
    history: dict[str, Any] = {
        "epoch": [],
        "train": {bucket: {} for bucket in ("mean", *class_keys)},
        "val": {bucket: {} for bucket in ("mean", *class_keys)},
    }
    for epoch_index, epoch_file in enumerate(epoch_files):
        content: dict[str, Any] = json.loads(epoch_file.read_text(encoding="utf-8"))
        history["epoch"].append(content.get("epoch"))
        for split in ("train", "val"):
            split_results: dict[str, Any] = content.get("metrics", {}).get(split, {})
            for bucket, metric_name, value in split_values(split_results, class_keys):
                history[split][bucket].setdefault(metric_name, [None] * epoch_index).append(value)
            # A metric absent from this epoch still gets an entry, so all series stay aligned.
            for series_by_metric in history[split].values():
                for series in series_by_metric.values():
                    series.extend([None] * (epoch_index + 1 - len(series)))
    return history
