from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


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

    :param histories: Run label -> history from :func:`segmentation.training.load_data`; all runs need the same epochs.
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
