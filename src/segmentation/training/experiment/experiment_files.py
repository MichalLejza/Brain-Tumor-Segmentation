import json
import re
from pathlib import Path

import torch
from torch import nn
from torch.optim.lr_scheduler import LRScheduler


def generate_unique_dir(base_path: str, name: str) -> str:
    """
    Create (and return) a unique directory path under `base_path` for a given experiment name.

    If the directory `<base_path>/<name>` does not exist, it is created and returned.
    If it already exists, the function appends an incrementing suffix until it finds
    a free name:

        runs/Experiment       -> exists
        runs/Experiment-1     -> exists
        runs/Experiment-2     -> created and returned

    Notes:
      - The directory is created with parents=True.
      - The function returns the path as a string for convenience in logging/config.

    :param base_path: Base directory where the experiment directories should be created.
    :param name: Desired directory name (e.g., experiment name).
    :return: Full path to the created directory as a string.
    """
    base: Path = Path(base_path) / name

    if not base.exists():
        base.mkdir(parents=True)
        return str(base)

    counter: int = 1
    while True:
        new_dir: Path = Path(f"{base_path}/{name}-{counter}")
        if not new_dir.exists():
            new_dir.mkdir(parents=True)
            return str(new_dir)
        counter += 1


def create_experiment_dir(dir_path: str, run_name: str) -> str:
    """
    Create a new experiment directory with a unique name and a standard subfolder structure.

    The directory name is made unique using `generate_unique_dir`, which appends an incrementing
    suffix when a directory already exists (e.g., Experiment, Experiment-1, Experiment-2, ...).

    Inside the experiment directory, the function ensures the following subdirectories exist:
      - weights       : saved model weights (state_dict)
      - metrics       : JSON files with epoch-level metrics
      - checkpoints   : training checkpoints (model/optimizer/scheduler/scaler states)

    :param dir_path: Base directory where experiment directories are created.
    :param run_name: Desired experiment run name.
    :return: Absolute/relative path (as string) to the created experiment directory.
    """
    experiment_path: str = generate_unique_dir(base_path=dir_path, name=run_name)

    for folder in ["weights", "metrics", "checkpoints"]:
        Path(experiment_path, folder).mkdir(parents=True, exist_ok=True)

    print(f"[EXPERIMENT] Directory created at: {experiment_path}")
    return experiment_path


def save_weights(experiment_path: str, filename: str, model: nn.Module) -> None:
    """
    Save model weights (state_dict) to the experiment's weights directory.

    :param experiment_path: Root experiment directory created by `create_experiment_dir`.
    :param filename: Output filename (e.g., "epoch_1.pt", "best.pt").
    :param model: Model whose state_dict will be saved.
    :return: None
    """
    weights_path: Path = Path(experiment_path) / "weights" / filename
    torch.save(model.state_dict(), weights_path)


def save_checkpoint(
    experiment_path: str,
    filename: str,
    epoch: int,
    best_metric: float,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: LRScheduler | None,
    scaler: torch.amp.GradScaler | None,
    epochs_without_improvement: int = 0,
) -> None:
    """
    Save a training checkpoint containing model and training state.

    The checkpoint includes:
      - epoch
      - best_metric (best validation score so far, as tracked by the training loop)
      - model state_dict
      - optimizer state_dict
      - scheduler state_dict (if scheduler is not None)
      - scaler state_dict (if scaler is not None; used for AMP)
      - epochs_without_improvement (early-stopping counter, restored on resume)

    :param experiment_path: Root experiment directory.
    :param filename: Output checkpoint filename (e.g., "epoch_1.pt", "best.pt").
    :param epoch: Epoch number to store in the checkpoint.
    :param best_metric: Best validation metric value up to this checkpoint.
    :param model: Model to save.
    :param optimizer: Optimizer to save.
    :param scheduler: Scheduler to save (may be None).
    :param scaler: AMP GradScaler to save (may be None).
    :param epochs_without_improvement: Consecutive epochs without a new best score.
    :return: None
    """
    checkpoint: dict[str, object] = {
        "epoch": epoch,
        "best_metric": best_metric,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler else None,
        "scaler": scaler.state_dict() if scaler else None,
        "epochs_without_improvement": epochs_without_improvement,
    }

    path: Path = Path(experiment_path) / "checkpoints" / filename
    torch.save(checkpoint, path)


def save_metrics(experiment_path: str, filename: str, metrics: dict, epoch: int) -> None:
    """
    Save metrics payload to a JSON file in the experiment's metrics directory.

    The JSON structure is:
        {
          "epoch": <epoch>,
          "metrics": <metrics_payload>
        }

    :param experiment_path: Root experiment directory.
    :param filename: Output JSON filename (e.g., "epoch_1.json").
    :param metrics: Metrics payload to store (usually train/val loss + per-metric values).
    :param epoch: Epoch number to store in the JSON.
    :return: None
    """
    metrics_dict: dict[str, object] = {"epoch": epoch, "metrics": metrics}

    path: Path = Path(experiment_path) / "metrics" / filename
    with open(path, "w") as file:
        json.dump(metrics_dict, file, indent=4)


def load_latest_checkpoint(experiment_path: str) -> dict:
    """
    Load the checkpoint with the highest epoch number from experiment_path/checkpoints.

    Expected filename format:
        epoch_<N>.pt

    The function scans the "checkpoints" directory, extracts epoch numbers from filenames,
    selects the maximum epoch, and loads it to CPU.

    :param experiment_path: Root experiment directory.
    :return: Loaded checkpoint dictionary.
    :raises ValueError: If no matching checkpoint files are found.
    """
    checkpoints_dir: Path = Path(experiment_path) / "checkpoints"
    pattern: re.Pattern[str] = re.compile(r"epoch_(\d+)\.pt")

    checkpoints: list[tuple[int, Path]] = []

    for candidate in checkpoints_dir.iterdir():
        match: re.Match[str] | None = pattern.fullmatch(candidate.name)
        if match:
            epoch: int = int(match.group(1))
            checkpoints.append((epoch, candidate))

    if len(checkpoints) == 0:
        raise ValueError(f"[ERROR] No checkpoints found in: {checkpoints_dir}")

    latest_epoch: int
    latest_checkpoint: Path
    latest_epoch, latest_checkpoint = max(checkpoints, key=lambda epoch_and_path: epoch_and_path[0])

    checkpoint: dict[str, object] = torch.load(latest_checkpoint, map_location=torch.device("cpu"))
    print(f"[CHECKPOINT] Loaded checkpoint from {latest_checkpoint} (epoch {latest_epoch})")

    return checkpoint
