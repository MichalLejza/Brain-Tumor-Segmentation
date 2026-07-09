import json
import os
import re
from pathlib import Path
from typing import Callable, Any

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.core.processes.validate import validate_one_epoch
from src.core.prepare_dataset.utils import generate_unique_dir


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
    scheduler,
    scaler: torch.amp.GradScaler | None,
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

    :param experiment_path: Root experiment directory.
    :param filename: Output checkpoint filename (e.g., "epoch_1.pt", "best.pt").
    :param epoch: Epoch number to store in the checkpoint.
    :param best_metric: Best validation metric value up to this checkpoint.
    :param model: Model to save.
    :param optimizer: Optimizer to save.
    :param scheduler: Scheduler to save (may be None).
    :param scaler: AMP GradScaler to save (may be None).
    :return: None
    """
    checkpoint: dict[str, object] = {
        "epoch": epoch,
        "best_metric": best_metric,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler else None,
        "scaler": scaler.state_dict() if scaler else None,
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
    metrics_dict: dict = {"epoch": epoch, "metrics": metrics}

    path: Path = Path(experiment_path) / "metrics" / filename
    with open(path, "w") as f:
        json.dump(metrics_dict, f, indent=4)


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
    pattern = re.compile(r"epoch_(\d+)\.pt")

    checkpoints: list[tuple[int, Path]] = []

    for file in checkpoints_dir.iterdir():
        match = pattern.fullmatch(file.name)
        if match:
            epoch: int = int(match.group(1))
            checkpoints.append((epoch, file))

    # If there are no valid checkpoints, max() would raise; keep explicit error for clarity
    if len(checkpoints) == 0:
        raise ValueError(f"[ERROR] No checkpoints found in: {checkpoints_dir}")

    latest_epoch: int
    latest_checkpoint: Path
    latest_epoch, latest_checkpoint = max(checkpoints, key=lambda x: x[0])

    checkpoint: dict = torch.load(latest_checkpoint, map_location=torch.device("cpu"))
    print(f"[CHECKPOINT] Loaded checkpoint from {latest_checkpoint} (epoch {latest_epoch})")

    return checkpoint


def train_one_epoch(*,
                    model: nn.Module,
                    loader: DataLoader,
                    train_metrics: dict[str, Callable[..., dict[str, Any]]],
                    device: torch.device,
                    optimizer: torch.optim.Optimizer,
                    mixed_precision: bool,
                    loss_fn: nn.Module,
                    scaler: torch.amp.GradScaler | None,
                    num_classes: int
                    ) -> tuple[float, dict[str, dict[str, Any]]]:
    """
    Train the model for a single epoch and compute training metrics.

    The function:
      - sets model.train(),
      - iterates over the loader,
      - performs forward + loss computation under autocast (if enabled),
      - applies AMP-aware optimization when mixed_precision is enabled,
      - computes metrics using detached outputs to avoid autograd overhead.

    Metrics contract:
      - Each metric function is expected to return a dict with:
          - "mean": float-like scalar
          - "per_class": mapping {class_index: value}

    :param model: Model to train.
    :param loader: Training DataLoader yielding (images, labels).
    :param train_metrics: Mapping metric_name -> metric callable (built-in `callable` type hint).
    :param device: Target device (torch.device).
    :param optimizer: Optimizer used to update model parameters.
    :param mixed_precision: If True, use torch.amp.autocast and GradScaler.
    :param loss_fn: Loss function module.
    :param scaler: AMP GradScaler (required when mixed_precision=True).
    :param num_classes: Number of classes passed to metric functions.
    :return: (epoch_loss, epoch_metrics) where epoch_metrics has {"mean", "per_class"} per metric.
    :raises ValueError: If mixed_precision=True but scaler is None.
    """
    model.train()

    running_loss: float = 0.0
    total_batches: int = len(loader)

    # Sums and counts so per-class averages are not biased by absent classes
    metrics_sum: dict[str, dict[str, object]] = {
        name: {"mean": 0.0, "per_class": {}, "per_class_count": {}}
        for name in train_metrics
    }

    pbar = tqdm(loader, desc="Training", leave=False)

    for batch_idx, (images, labels) in enumerate(pbar, start=1):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        # Forward + loss under autocast
        with torch.amp.autocast(device_type=device.type, enabled=mixed_precision):
            outputs: torch.Tensor = model(images)
            loss: torch.Tensor = loss_fn(outputs, labels)

        # Backward + optimizer step (AMP-aware)
        if mixed_precision:
            if scaler is None:
                raise ValueError("mixed_precision=True requires a GradScaler instance.")
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        running_loss += float(loss.item())

        # Metrics (no grad)
        with torch.no_grad():
            out_detached: torch.Tensor = outputs.detach()

            for metric_name, metric_fn in train_metrics.items():
                metric_dict: dict = metric_fn(out_detached, labels, num_classes=num_classes)

                mean_value: float = float(metric_dict["mean"])
                metrics_sum[metric_name]["mean"] += mean_value

                for cls_idx, cls_value in metric_dict["per_class"].items():
                    cls_idx = int(cls_idx)
                    cls_value = float(cls_value)

                    if cls_idx not in metrics_sum[metric_name]["per_class"]:
                        metrics_sum[metric_name]["per_class"][cls_idx] = 0.0
                        metrics_sum[metric_name]["per_class_count"][cls_idx] = 0

                    metrics_sum[metric_name]["per_class"][cls_idx] += cls_value
                    metrics_sum[metric_name]["per_class_count"][cls_idx] += 1

        pbar.set_postfix({"loss": running_loss / batch_idx})

    # Avoid division by zero if loader is empty
    if total_batches == 0:
        return 0.0, {name: {"mean": 0.0, "per_class": {}} for name in train_metrics}

    epoch_loss: float = running_loss / total_batches

    # Convert sums to averages
    epoch_metrics: dict[str, dict[str, object]] = {}

    for name in train_metrics:
        mean_avg: float = float(metrics_sum[name]["mean"]) / total_batches

        per_class_avg: dict[int, float] = {}
        for cls, total in metrics_sum[name]["per_class"].items():
            count: int = int(metrics_sum[name]["per_class_count"][cls])
            per_class_avg[int(cls)] = float(total) / max(count, 1)

        epoch_metrics[name] = {"mean": mean_avg, "per_class": per_class_avg}

    return epoch_loss, epoch_metrics


def fit(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    loss_function: nn.Module,
    train_metrics: dict,
    val_metrics: dict,
    device: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 40,
    scheduler=None,
    mixed_precision: bool = True,
    start_epoch: int = 1,
    experiment_name: str = "U-Net",
    experiments_path: str = None,
) -> None:
    """
    Train a model for multiple epochs, validating each epoch and saving artifacts to disk.

    The function:
      - creates a new experiment directory (unique name),
      - trains and validates for `epochs`,
      - prints epoch summaries (loss + selected metrics),
      - steps a scheduler once per epoch (if provided),
      - saves per-epoch:
          - metrics JSON (metrics/epoch_<N>.json)
          - weights (weights/epoch_<N>.pt)
          - checkpoint (checkpoints/epoch_<N>.pt)
      - additionally saves "best.pt" when validation loss improves.

    Notes:
      - `num_classes` is currently passed as a constant 4 to train/validate calls,
        matching the existing code behavior.
      - AMP is enabled by default via mixed_precision=True.

    :param model: Model to train.
    :param optimizer: Optimizer instance.
    :param loss_function: Loss function module.
    :param train_metrics: Mapping of metric functions for training.
    :param val_metrics: Mapping of metric functions for validation.
    :param device: Device identifier string (e.g., "cpu", "cuda", "cuda:0").
    :param train_loader: DataLoader for training data.
    :param val_loader: DataLoader for validation data.
    :param epochs: Total number of epochs to run.
    :param scheduler: Optional LR scheduler with .step().
    :param mixed_precision: If True, use torch.amp.autocast and GradScaler.
    :param start_epoch: Starting epoch index (1-based).
    :param experiment_name: Name of the experiment directory.
    :param experiments_path: Base directory where experiments are stored.
    :return: None
    """
    train_metrics_names: list[str] = list(train_metrics.keys())
    val_metrics_names: list[str] = list(val_metrics.keys())

    best_val_score: float = float("inf")

    scaler: torch.amp.GradScaler = torch.amp.GradScaler(device=device, enabled=mixed_precision)
    device_obj: torch.device = torch.device(device)

    model.to(device_obj)

    experiment_path: str = create_experiment_dir(experiments_path, experiment_name)

    for epoch in range(start_epoch, epochs + 1):
        print(f"\n===== Epoch {epoch}/{epochs} =====")

        loss_train: float
        metrics_train: dict[str, dict[str, object]]
        loss_train, metrics_train = train_one_epoch(
            model=model,
            loader=train_loader,
            train_metrics=train_metrics,
            device=device_obj,
            optimizer=optimizer,
            loss_fn=loss_function,
            mixed_precision=mixed_precision,
            scaler=scaler,
            num_classes=4,
        )

        loss_val: float
        metrics_val: dict[str, dict[str, object]]
        loss_val, metrics_val = validate_one_epoch(
            model=model,
            loader=val_loader,
            val_metrics=val_metrics,
            device=device_obj,
            loss_fn=loss_function,
            num_classes=4,
        )

        train_metrics_str: str = " | ".join(
            f"{name}: {metrics_train[name]['mean']:.4f}" for name in train_metrics_names
        )
        val_metrics_str: str = " | ".join(
            f"{name}: {metrics_val[name]['mean']:.4f}" for name in val_metrics_names
        )

        print(f"[TRAIN] loss: {loss_train:.4f} | {train_metrics_str}")
        print(f"[VAL]   loss: {loss_val:.4f} | {val_metrics_str}")

        if scheduler is not None:
            scheduler.step()

        current_lr: float = float(optimizer.param_groups[0]["lr"])
        print(f"Current LR: {current_lr:.6e}")

        metrics_payload: dict = {
            "train": {"loss": loss_train, "metrics": metrics_train},
            "val": {"loss": loss_val, "metrics": metrics_val},
        }

        save_metrics(
            experiment_path=experiment_path,
            filename=f"epoch_{epoch}.json",
            metrics=metrics_payload,
            epoch=epoch,
        )
        save_weights(experiment_path=experiment_path, filename=f"epoch_{epoch}.pt", model=model)
        save_checkpoint(
            experiment_path=experiment_path,
            filename=f"epoch_{epoch}.pt",
            epoch=epoch,
            best_metric=loss_val,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
        )

        # Track best model by validation loss (lower is better)
        if loss_val < best_val_score:
            best_val_score = loss_val
            save_weights(experiment_path=experiment_path, filename="best.pt", model=model)
            save_checkpoint(
                experiment_path=experiment_path,
                filename="best.pt",
                epoch=epoch,
                best_metric=loss_val,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
            )


def resume_fit(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    loss_function: nn.Module,
    train_metrics: dict,
    val_metrics: dict,
    device: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 40,
    scheduler=None,
    mixed_precision: bool = True,
    experiment_name: str = "U-Net",
    experiments_path: str = None,
) -> None:
    """
    Resume training from the latest checkpoint in an existing experiment directory.

    The function:
      - loads the latest checkpoint from <experiments_path>/<experiment_name>/checkpoints,
      - restores model, optimizer, scheduler, and scaler states,
      - continues training from checkpoint["epoch"] + 1 up to `epochs`,
      - keeps saving per-epoch artifacts and updates best.pt when validation loss improves.

    Notes:
      - Assumes scheduler is not None and has state in the checkpoint (as in the original code).
      - Uses `num_classes=4` to match the existing training/validation calls.

    :param model: Model to train.
    :param optimizer: Optimizer instance.
    :param loss_function: Loss module.
    :param train_metrics: Mapping of metric functions for training.
    :param val_metrics: Mapping of metric functions for validation.
    :param device: Device identifier string.
    :param train_loader: DataLoader for training.
    :param val_loader: DataLoader for validation.
    :param epochs: Total number of epochs to run.
    :param scheduler: Optional LR scheduler used during training.
    :param mixed_precision: If True, use torch.amp.autocast and GradScaler.
    :param experiment_name: Name of the existing experiment directory.
    :param experiments_path: Base directory where experiments are stored.
    :return: None
    """
    experiment_path: str = os.path.join(experiments_path, experiment_name)
    checkpoint: dict = load_latest_checkpoint(experiment_path)

    scaler: torch.amp.GradScaler = torch.amp.GradScaler(device=device, enabled=mixed_precision)

    train_metrics_names: list[str] = list(train_metrics.keys())
    val_metrics_names: list[str] = list(val_metrics.keys())

    device_obj: torch.device = torch.device(device)
    model.to(device_obj)

    # Restore training state
    start_epoch = int(checkpoint["epoch"]) + 1
    best_val_score: float = float(checkpoint["best_metric"])

    model.load_state_dict(checkpoint["model"])
    scaler.load_state_dict(checkpoint["scaler"])
    optimizer.load_state_dict(checkpoint["optimizer"])

    # Keep original behavior: scheduler is assumed to exist
    scheduler.load_state_dict(checkpoint["scheduler"])

    for epoch in range(start_epoch, epochs + 1):
        print(f"\n===== Epoch {epoch}/{epochs} =====")

        loss_train, metrics_train = train_one_epoch(
            model=model,
            loader=train_loader,
            train_metrics=train_metrics,
            device=device_obj,
            optimizer=optimizer,
            loss_fn=loss_function,
            mixed_precision=mixed_precision,
            scaler=scaler,
            num_classes=4,
        )

        loss_val, metrics_val = validate_one_epoch(
            model=model,
            loader=val_loader,
            val_metrics=val_metrics,
            device=device_obj,
            loss_fn=loss_function,
            num_classes=4,
        )

        train_metrics_str = " | ".join(f"{name}: {metrics_train[name]['mean']:.4f}" for name in train_metrics_names)
        val_metrics_str = " | ".join(f"{name}: {metrics_val[name]['mean']:.4f}" for name in val_metrics_names)

        print(f"[TRAIN] loss: {loss_train:.4f} | {train_metrics_str}")
        print(f"[VAL]   loss: {loss_val:.4f} | {val_metrics_str}")

        if scheduler is not None:
            scheduler.step()

        current_lr = optimizer.param_groups[0]["lr"]
        print(f"Current LR: {float(current_lr):.6e}")

        metrics_payload = {
            "train": {"loss": loss_train, "metrics": metrics_train},
            "val": {"loss": loss_val, "metrics": metrics_val},
        }

        save_metrics(experiment_path=experiment_path, filename=f"epoch_{epoch}.json", metrics=metrics_payload, epoch=epoch)
        save_weights(experiment_path=experiment_path, filename=f"epoch_{epoch}.pt", model=model)
        save_checkpoint(
            experiment_path=experiment_path,
            filename=f"epoch_{epoch}.pt",
            epoch=epoch,
            best_metric=loss_val,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
        )

        if loss_val < best_val_score:
            best_val_score = loss_val
            save_weights(experiment_path=experiment_path, filename="best.pt", model=model)
            save_checkpoint(
                experiment_path=experiment_path,
                filename="best.pt",
                epoch=epoch,
                best_metric=loss_val,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
            )
