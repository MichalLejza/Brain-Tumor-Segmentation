import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os
import json
from typing import Any, Dict, Optional


def load_data(path: str) -> Dict[str, Any]:
    """
    Load per-epoch metric JSON files from a model experiment directory.

    Scans ``<path>/metrics/`` for files named ``epoch_<N>.json`` and builds a
    nested dictionary containing epoch indices and train/val metrics split by
    mean and per-class (0–3) buckets.

    :param path: Root directory of the experiment (must contain a ``metrics/`` subdirectory).
    :return: Dictionary with keys ``epoch``, ``train``, and ``val``.
    """
    data: Dict[str, Any] = {
        "epoch": [],
        "train": {"mean": {}, "0": {}, "1": {}, "2": {}, "3": {}},
        "val": {"mean": {}, "0": {}, "1": {}, "2": {}, "3": {}},
    }

    metrics_dir = os.path.join(path, "metrics")
    files = sorted(
        [fn for fn in os.listdir(metrics_dir) if fn.lower().endswith(".json")],
        key=lambda x: int(x.split("_")[1].split(".")[0])
    )

    def _ensure_list(split: str, bucket: str, metric_name: str, target_len: int) -> None:
        """Ensure the metric list exists in the store and is padded to ``target_len`` with None."""
        store = data[split][bucket]
        if metric_name not in store:
            store[metric_name] = [None] * target_len
        else:
            missing = target_len - len(store[metric_name])
            if missing > 0:
                store[metric_name].extend([None] * missing)

    def _append_value(split: str, bucket: str, metric_name: str, value: Optional[float]) -> None:
        """Pad the metric list to the current epoch length, then append ``value``."""
        target_len = len(data["epoch"]) - 1
        _ensure_list(split, bucket, metric_name, target_len)
        data[split][bucket][metric_name].append(value)

    def _process_split(content: Dict[str, Any], split: str) -> None:
        """Extract all metrics from a single epoch's JSON content for one split (train/val)."""
        split_obj = content.get("metrics", {}).get(split, {})

        # 1) include loss as a "loss" metric
        loss_val = split_obj.get("loss", None)
        _append_value(split, "mean", "loss", loss_val)
        for cls in ["0", "1", "2", "3"]:
            _append_value(split, cls, "loss", None)  # loss is not a per-class metric

        # 2) remaining metrics
        metrics_obj = split_obj.get("metrics", {})
        for metric_name, metric_payload in metrics_obj.items():
            mean_val = metric_payload.get("mean", None)
            _append_value(split, "mean", metric_name, mean_val)

            per_class = metric_payload.get("per_class", {})
            for cls in ["0", "1", "2", "3"]:
                cls_val = per_class.get(cls, None)
                _append_value(split, cls, metric_name, cls_val)

        # 3) pad any metrics that exist globally but were absent this epoch with None
        target_len = len(data["epoch"])  # po dopisaniu epoki
        for bucket in ["mean", "0", "1", "2", "3"]:
            store = data[split][bucket]
            for metric_name, lst in store.items():
                if len(lst) < target_len:
                    lst.extend([None] * (target_len - len(lst)))

    for file in files:
        file_path = os.path.join(metrics_dir, file)
        with open(file_path, "r", encoding="utf-8") as f:
            content = json.load(f)

        data["epoch"].append(content.get("epoch"))

        _process_split(content, "train")
        _process_split(content, "val")

    return data


def plot(name: str, metric: str, values: pd.DataFrame, palette: dict[str, str], lower: bool = True) -> None:
    """
    Plot a single metric curve from a wide-format DataFrame.

    :param name: Figure title.
    :param metric: Y-axis label (metric name).
    :param values: DataFrame with an ``epoch`` column and one column per series to plot.
    :param palette: Mapping from series name to colour string.
    :param lower: If True, place the legend in the lower-right corner; otherwise upper-right.
    """
    df_long = values.melt(
        id_vars="epoch",
        var_name="type",
        value_name="value"
    )

    sns.set_theme(style="darkgrid", context="paper")

    plt.figure(figsize=(6, 5))
    sns.lineplot(
        data=df_long,
        x="epoch",
        y="value",
        hue="type",
        linewidth=2,
        palette=palette,
        errorbar=None
    )

    plt.xlabel("Epoch")
    plt.ylabel(metric)
    plt.title(name)
    if lower:
        plt.legend(loc="lower right")
    else:
        plt.legend(loc="upper right")

    plt.tight_layout()
    plt.show()


def plot_train_val_side_by_side(name: str, metric: str, values: dict, palette: dict[str, str],
                                lower_train: bool = True, lower_val: bool = True, train_title: str | None = None,
                                val_title: str | None = None,) -> None:
    """
    Plot train and validation curves for one metric side-by-side on a shared figure.

    :param name: Figure super-title.
    :param metric: Y-axis label (metric name).
    :param values: Dictionary with keys ``epoch``, ``train``, and ``val``; each split maps
                   series name to a list of float values.
    :param palette: Mapping from series name to colour string.
    :param lower_train: If True, place the train legend in the lower-right corner.
    :param lower_val: If True, place the validation legend in the lower-right corner.
    :param train_title: Override title for the train subplot (defaults to ``"Train"``).
    :param val_title: Override title for the validation subplot (defaults to ``"Validation"``).
    """
    def _to_long_df(split_key: str) -> pd.DataFrame:
        """Convert the split sub-dict into a long-format DataFrame suitable for seaborn."""
        if split_key not in values:
            raise KeyError(f"Brakuje klucza '{split_key}' w values. Dostępne: {list(values.keys())}")

        epoch = values["epoch"]
        series_dict = values[split_key]

        if not isinstance(series_dict, dict) or len(series_dict) == 0:
            raise ValueError(f"values['{split_key}'] musi być niepustym dict[str, list[float]].")

        df = pd.DataFrame({"epoch": epoch, **series_dict})
        return df.melt(id_vars="epoch", var_name="type", value_name="value")

    df_train_long = _to_long_df("train")
    df_val_long = _to_long_df("val")

    sns.set_theme(style="darkgrid", context="paper")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=False)

    # TRAIN
    sns.lineplot(
        data=df_train_long,
        x="epoch",
        y="value",
        hue="type",
        linewidth=2,
        palette=palette,
        errorbar=None,
        ax=axes[0],
    )
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel(metric)
    axes[0].set_title(train_title or "Train")
    axes[0].legend(loc="lower right" if lower_train else "upper right")

    # VAL
    sns.lineplot(
        data=df_val_long,
        x="epoch",
        y="value",
        hue="type",
        linewidth=2,
        palette=palette,
        errorbar=None,
        ax=axes[1],
    )
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel(metric)
    axes[1].set_title(val_title or "Validation")
    axes[1].legend(loc="lower right" if lower_val else "upper right")

    fig.suptitle(name, y=1.02)

    plt.tight_layout()
    plt.show()


def plot_graph(data_silu, data_elu, data_relu, over, metric, lower, name, palette) -> None:
    """
    Compare SiLU, ELU, and ReLU activation results for one metric side-by-side.

    :param data_silu: Loaded experiment data for the SiLU model (output of ``load_data``).
    :param data_elu: Loaded experiment data for the ELU model.
    :param data_relu: Loaded experiment data for the ReLU model.
    :param over: Bucket key to slice from each model's data (e.g. ``"mean"`` or ``"0"``).
    :param metric: Metric name to extract from each bucket.
    :param lower: Passed to ``plot_train_val_side_by_side`` as legend position flag.
    :param name: Base title for the figure.
    :param palette: Mapping from series name to colour string.
    """
    data = {
        "epoch": data_relu["epoch"],
        "train": {
            "ELU": data_elu["train"][over][metric],
            "SiLU": data_silu["train"][over][metric],
            "ReLU": data_relu["train"][over][metric]
        },
        "val": {
            "ELU": data_elu["val"][over][metric],
            "SiLU": data_silu["val"][over][metric],
            "ReLU": data_relu["val"][over][metric]
        }
    }
    plot_train_val_side_by_side(name=name, metric=metric, values=data, palette=palette, lower_val=lower,
                                lower_train=lower, train_title=name + "_train", val_title=name + "_val", )