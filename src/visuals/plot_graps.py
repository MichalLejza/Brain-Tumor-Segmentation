import json

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os
import json
from typing import Any, Dict, Optional


def load_data(path: str) -> Dict[str, Any]:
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
        store = data[split][bucket]
        if metric_name not in store:
            store[metric_name] = [None] * target_len
        else:
            missing = target_len - len(store[metric_name])
            if missing > 0:
                store[metric_name].extend([None] * missing)

    def _append_value(split: str, bucket: str, metric_name: str, value: Optional[float]) -> None:
        target_len = len(data["epoch"]) - 1  # indeks epoki właśnie dodanej
        _ensure_list(split, bucket, metric_name, target_len)
        data[split][bucket][metric_name].append(value)

    def _process_split(content: Dict[str, Any], split: str) -> None:
        split_obj = content.get("metrics", {}).get(split, {})

        # 1) loss jako metryka "loss"
        loss_val = split_obj.get("loss", None)
        _append_value(split, "mean", "loss", loss_val)
        for cls in ["0", "1", "2", "3"]:
            _append_value(split, cls, "loss", None)  # loss nie jest per_class

        # 2) pozostałe metryki
        metrics_obj = split_obj.get("metrics", {})
        for metric_name, metric_payload in metrics_obj.items():
            mean_val = metric_payload.get("mean", None)
            _append_value(split, "mean", metric_name, mean_val)

            per_class = metric_payload.get("per_class", {})
            for cls in ["0", "1", "2", "3"]:
                cls_val = per_class.get(cls, None)
                _append_value(split, cls, metric_name, cls_val)

        # 3) wyrównanie brakujących metryk w tej epoce:
        # jeśli jakaś metryka istnieje globalnie, ale w tej epoce jej nie było, dopisz None.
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



def plot(name: str, metric: str, values: dict[str, list[float]], palette: dict[str, str], output_path: str, lower: bool = True) -> None:
    df = pd.DataFrame({
        "epoch": values["epoch"],
        "ELU": values["ELU"],
        "SiLU": values["SiLU"],
        "ReLU": values["ReLU"],
    })

    df_long = df.melt(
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
    plt.savefig(os.path.join(output_path, f"{name}.jpg"), dpi=300)
    plt.close()



def plot_train_val_side_by_side(
    name: str,
    metric: str,
    values: dict,
    palette: dict[str, str],
    output_path: str,
    lower_train: bool = True,
    lower_val: bool = True,
    train_title: str | None = None,
    val_title: str | None = None,
) -> None:
    def _to_long_df(split_key: str) -> pd.DataFrame:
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

    # Ustawienia stylu jak u Ciebie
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
    axes[1].set_ylabel(metric)  # sharey=True, ale label zostawiam dla spójności
    axes[1].set_title(val_title or "Validation")
    axes[1].legend(loc="lower right" if lower_val else "upper right")

    # Tytuł całego obrazka
    fig.suptitle(name, y=1.02)

    plt.tight_layout()
    os.makedirs(output_path, exist_ok=True)
    plt.savefig(os.path.join(output_path, f"{name}.jpg"), dpi=300, bbox_inches="tight")
    plt.close(fig)

if __name__ == '__main__':
    data_silu = load_data("/home/michal/PycharmProjects/PracaInzynierska/data/U-NET-SILU")
    data_elu = load_data("/home/michal/PycharmProjects/PracaInzynierska/data/U-NET-ELU")
    data_relu = load_data("/home/michal/PycharmProjects/PracaInzynierska/data/U-NET-10")

    print(data_silu["val"]["0"].keys())

    over = "mean"
    metric = "hd95"
    lower = True
    name = "HD95"

    singke_data = {
        "epoch": data_relu["epoch"],
        "ELU": data_elu["val"][over][metric],
        "SiLU": data_silu["val"][over][metric],
        "ReLU": data_relu["val"][over][metric]
    }



    palette = {
        "ReLU": "#1f77b4",  # niebieski – stabilny baseline
        "ELU": "#ff7f0e",  # pomarańczowy – wyraźny kontrast
        "SiLU": "#2ca02c",  # zielony – nowocześniejsza aktywacja
    }

    plot(name=name,
         metric=metric,
         values=singke_data,
         output_path="/home/michal/Desktop/plots",
         lower=False,
         palette=palette)
