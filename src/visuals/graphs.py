import json
from pathlib import Path

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

sns.set_theme(
    style="whitegrid",
    context="talk"
)

def load_history_df(metrics_dir: str) -> pd.DataFrame:
    rows = []

    for file in sorted(Path(metrics_dir).glob("*.json")):
        with open(file, "r") as f:
            data = json.load(f)

        epoch = data["epoch"]

        rows.append({
            "epoch": epoch,
            "train_loss": data["metrics"]["train"]["loss"],
            "val_loss": data["metrics"]["val"]["loss"],
            "train_dice": data["metrics"]["train"]["metrics"]["dice_score"]["mean"],
            "val_dice": data["metrics"]["val"]["metrics"]["dice_score"]["mean"],
            "train_iou": data["metrics"]["train"]["metrics"]["iou_score"]["mean"],
            "val_iou": data["metrics"]["val"]["metrics"]["iou_score"]["mean"],
            "val_hd95": data["metrics"]["val"]["metrics"]["hd95"]["mean"],
        })

    return pd.DataFrame(rows)