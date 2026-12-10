import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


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


def draw_lines(axis: plt.Axes, series: pd.DataFrame, metric: str, title: str, palette: dict[str, str],
               legend_lower: bool) -> None:
    """
    Draw one line per column of `series` against its "epoch" column.

    :param legend_lower: Put the legend in the lower right corner (for rising curves),
                         otherwise in the upper right (for falling curves such as the loss).
    """
    long_format: pd.DataFrame = series.melt(id_vars="epoch", var_name="type", value_name="value")
    sns.lineplot(data=long_format, x="epoch", y="value", hue="type", linewidth=2, palette=palette,
                 errorbar=None, ax=axis)
    axis.set_xlabel("Epoch")
    axis.set_ylabel(metric)
    axis.set_title(title)
    axis.legend(loc="lower right" if legend_lower else "upper right")


def plot(name: str, metric: str, values: pd.DataFrame, palette: dict[str, str], lower: bool = True) -> None:
    """
    Show one line chart.

    :param values: DataFrame with an "epoch" column plus one column per line.
    :param lower: Legend in the lower right instead of the upper right.
    """
    sns.set_theme(style="darkgrid", context="paper")
    figure, axis = plt.subplots(figsize=(6, 5))
    draw_lines(axis, values, metric, name, palette, lower)
    figure.tight_layout()
    plt.show()


def plot_train_val_side_by_side(name: str, metric: str, values: dict[str, Any], palette: dict[str, str],
                                lower_train: bool = True, lower_val: bool = True, train_title: str | None = None,
                                val_title: str | None = None) -> None:
    """
    Show training and validation curves next to each other.

    :param values: {"epoch": [...], "train": {line_name: [...]}, "val": {line_name: [...]}}.
    :raises KeyError: If "train" or "val" is missing.
    :raises ValueError: If either split has no lines.
    """
    for split in ("train", "val"):
        if split not in values:
            raise KeyError(f"Missing key '{split}' in values. Available: {list(values)}")
        if not isinstance(values[split], dict) or not values[split]:
            raise ValueError(f"values['{split}'] must be a non-empty dict[str, list[float]].")

    sns.set_theme(style="darkgrid", context="paper")
    figure, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=False)
    for axis, split, title, legend_lower in ((axes[0], "train", train_title or "Train", lower_train),
                                             (axes[1], "val", val_title or "Validation", lower_val)):
        series: pd.DataFrame = pd.DataFrame({"epoch": values["epoch"], **values[split]})
        draw_lines(axis, series, metric, title, palette, legend_lower)
    figure.suptitle(name, y=1.02)
    figure.tight_layout()
    plt.show()


def plot_run_comparison(histories: dict[str, dict[str, Any]], bucket: str, metric: str, lower: bool, name: str,
                        palette: dict[str, str]) -> None:
    """
    Compare one metric across several training runs, e.g. the ReLU, SiLU and ELU models.

    :param histories: Run label -> history from :func:`load_data`; all runs need the same epochs.
    :param bucket: "mean" or a class key.
    :param metric: Metric name, or "loss".
    :param lower: Legend in the lower right instead of the upper right.
    :param name: Figure title; also used as prefix of the panel titles.
    :param palette: Run label -> line color.
    """
    first_history: dict[str, Any] = next(iter(histories.values()))
    values: dict[str, Any] = {
        "epoch": first_history["epoch"],
        "train": {label: history["train"][bucket][metric] for label, history in histories.items()},
        "val": {label: history["val"][bucket][metric] for label, history in histories.items()},
    }
    plot_train_val_side_by_side(name=name, metric=metric, values=values, palette=palette, lower_train=lower,
                                lower_val=lower, train_title=f"{name}_train", val_title=f"{name}_val")
