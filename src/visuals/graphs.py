import json
import os
from pathlib import Path

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt


def load_loss(run_dir: str) -> dict:
    metrics_dir = os.path.join(run_dir, "metrics")

    metrics: dict = {}

    for file in os.listdir(metrics_dir):
        metrics_file = os.path.join(metrics_dir, file)
        with open(metrics_file) as json_file:
            metrics_content = json.load(json_file)
        metrics[metrics_content["epoch"]] = {}
        metrics[metrics_content["epoch"]]["train"] = metrics_content["metrics"]["train"]["loss"]
        metrics[metrics_content["epoch"]]["val"] = metrics_content["metrics"]["val"]["loss"]

    return metrics

def load_mean_values(run_dir: str) -> dict:
    metrics_dir = os.path.join(run_dir, "metrics")

    metrics: dict = {}

    for file in os.listdir(metrics_dir):
        metrics_file = os.path.join(metrics_dir, file)
        with open(metrics_file) as json_file:
            metrics_content = json.load(json_file)
        metrics[metrics_content["epoch"]] = {}
        metrics[metrics_content["epoch"]]["train"] = {}
        for metric, value in metrics_content["metrics"]["train"]["metrics"].items():
            metrics[metrics_content["epoch"]]["train"][metric] = value["mean"]

        metrics[metrics_content["epoch"]]["val"] = {}
        for metric, value in metrics_content["metrics"]["val"]["metrics"].items():
            metrics[metrics_content["epoch"]]["val"][metric] = value["mean"]

    return metrics


def load_class_values(run_dir: str) -> dict:
    metrics_dir = os.path.join(run_dir, "metrics")

    metrics: dict = {}

    for file in os.listdir(metrics_dir):
        metrics_file = os.path.join(metrics_dir, file)
        with open(metrics_file) as json_file:
            metrics_content = json.load(json_file)
        metrics[metrics_content["epoch"]] = {}
        metrics[metrics_content["epoch"]]["train"] = {}

        for metric, value in metrics_content["metrics"]["train"]["metrics"].items():
            metrics[metrics_content["epoch"]]["train"][metric] = {}
            for class_id, class_value in value["per_class"].items():
                metrics[metrics_content["epoch"]]["train"][metric][class_id] = class_value

        metrics[metrics_content["epoch"]]["val"] = {}
        for metric, value in metrics_content["metrics"]["val"]["metrics"].items():
            metrics[metrics_content["epoch"]]["val"][metric] = {}
            for class_id, class_value in value["per_class"].items():
                metrics[metrics_content["epoch"]]["val"][metric][class_id] = class_value

    return metrics


def plot_loss_plots(run_dir: str, output_dir) -> None:
    loss_values: dict = load_loss(run_dir)
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, "loss"), exist_ok=True)

    # Konwersja do DataFrame
    loss_df = pd.DataFrame.from_dict(loss_values, orient='index')
    loss_df.index.name = 'epoch'
    loss_df = loss_df.sort_index()

    # Wykres - tylko strata treningowa
    plt.figure()
    sns.lineplot(x=loss_df.index, y=loss_df['train'], marker="o")
    plt.title("Train Loss per Epoch")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "loss", "train_loss.png"))
    plt.close()

    # Wykres - tylko strata walidacyjna
    plt.figure()
    sns.lineplot(x=loss_df.index, y=loss_df['val'], marker="o", color="orange")
    plt.title("Validation Loss per Epoch")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "loss", "val_loss.png"))
    plt.close()

    # Wykres - oba na jednym
    plt.figure()
    sns.lineplot(x=loss_df.index, y=loss_df['train'], label='Train', marker="o")
    sns.lineplot(x=loss_df.index, y=loss_df['val'], label='Validation', marker="o", color="orange")
    plt.title("Train and Validation Loss per Epoch")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "loss", "combined_loss.png"))
    plt.close()


def plot_mean_metrics(run_dir: str, output_dir) -> None:
    metrics: dict = load_mean_values(run_dir)
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, "mean_metrics"), exist_ok=True)

    # Konwersja do DataFrame
    records = []
    for epoch, data in metrics.items():
        for phase in ['train', 'val']:
            for metric_name, value in data[phase].items():
                records.append({
                    "epoch": epoch,
                    "phase": phase,
                    "metric": metric_name,
                    "value": value
                })

    df = pd.DataFrame(records)
    df = df.sort_values("epoch")

    # Wykresy dla metryk treningowych
    train_df = df[df["phase"] == "train"]
    for metric in train_df["metric"].unique():
        plt.figure()
        sns.lineplot(
            data=train_df[train_df["metric"] == metric],
            x="epoch", y="value", marker="o"
        )
        plt.title(f"Train {metric} per Epoch")
        plt.xlabel("Epoch")
        plt.ylabel(metric)
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "mean_metrics", f"train_{metric}.png"))
        plt.close()

    # Wykresy dla metryk walidacyjnych
    val_df = df[df["phase"] == "val"]
    for metric in val_df["metric"].unique():
        plt.figure()
        sns.lineplot(
            data=val_df[val_df["metric"] == metric],
            x="epoch", y="value", marker="o", color="orange"
        )
        plt.title(f"Validation {metric} per Epoch")
        plt.xlabel("Epoch")
        plt.ylabel(metric)
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "mean_metrics", f"val_{metric}.png"))
        plt.close()

    # Wspólne wykresy dla każdej metryki (train + val)
    for metric in train_df["metric"].unique():
        plt.figure()
        sns.lineplot(
            data=df[df["metric"] == metric],
            x="epoch", y="value", hue="phase", marker="o"
        )
        plt.title(f"{metric} (Train vs Validation)")
        plt.xlabel("Epoch")
        plt.ylabel(metric)
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "mean_metrics", f"combined_{metric}.png"))
        plt.close()

def plot_metrics_per_class(run_dir: str, output_dir) -> None:
    metrics: dict = load_class_values(run_dir)
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, "per_class_metrics"), exist_ok=True)

    records = []
    for epoch, epoch_data in metrics.items():
        for phase in ['train', 'val']:
            phase_data = epoch_data.get(phase, {})
            for metric_name, class_values in phase_data.items():
                if isinstance(class_values, dict):  # tylko te metryki, które mają klasy
                    for cls, value in class_values.items():
                        records.append({
                            "epoch": epoch,
                            "phase": phase,
                            "metric": metric_name,
                            "class": int(cls),
                            "value": value
                        })

    if not records:
        print("Brak danych do wizualizacji metryk klasowych.")
        return

    df = pd.DataFrame.from_records(records)

    if "epoch" not in df.columns:
        print("Dane nie zawierają kolumny 'epoch'. Sprawdź strukturę słownika.")
        return

    df = df.sort_values("epoch")

    # Wykresy: dla każdej klasy osobno, każda metryka osobno
    for cls in sorted(df["class"].unique()):
        for metric in sorted(df["metric"].unique()):
            subset = df[(df["class"] == cls) & (df["metric"] == metric)]
            plt.figure()
            sns.lineplot(data=subset, x="epoch", y="value", hue="phase", marker="o")
            plt.title(f"Class {cls} - {metric} (Train vs Val)")
            plt.xlabel("Epoch")
            plt.ylabel(metric)
            plt.grid(True)
            plt.tight_layout()
            fname = f"class_{cls}_{metric}.png"
            plt.savefig(os.path.join(output_dir, "per_class_metrics", fname))
            plt.close()

    # Wykresy: dla każdej klasy, wszystkie metryki razem (bez hd95)
    for cls in sorted(df["class"].unique()):
        class_subset = df[(df["class"] == cls) & (df["metric"] != "hd95")]
        if class_subset.empty:
            continue
        g = sns.FacetGrid(class_subset, col="phase", height=4, aspect=1.5, sharey=False)
        g.map_dataframe(sns.lineplot, x="epoch", y="value", hue="metric", marker="o")
        g.set_titles(col_template="Phase: {col_name}")
        g.set_axis_labels("Epoch", "Value")
        g.add_legend()
        plt.suptitle(f"Class {cls} - All Metrics (excluding hd95)", y=1.05, fontsize=14)
        plt.tight_layout()
        fname = f"class_{cls}_all_metrics.png"
        g.savefig(os.path.join(output_dir, "per_class_metrics", fname))
        plt.close()



if __name__ == '__main__':
    run_name = "U-NET-SILU"
    plot_loss_plots(run_dir=f"/home/michal/PycharmProjects/PracaInzynierska/data/{run_name}",
                    output_dir=f"/home/michal/Desktop/plots/{run_name}")
    plot_mean_metrics(run_dir=f"/home/michal/PycharmProjects/PracaInzynierska/data/{run_name}",
                    output_dir=f"/home/michal/Desktop/plots/{run_name}")
    plot_metrics_per_class(run_dir=f"/home/michal/PycharmProjects/PracaInzynierska/data/{run_name}",
                    output_dir=f"/home/michal/Desktop/plots/{run_name}")