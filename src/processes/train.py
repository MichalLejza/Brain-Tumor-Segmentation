import json
import os
import re
from pathlib import Path
from typing import Any, Callable

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.processes.validate import validate_one_epoch
from src.prepare_dataset.utils import generate_unique_dir


def create_experiment_dir(dir_path: str, run_name: str) -> str:
    """

    :param dir_path:
    :param run_name:
    :return:
    """
    experiment_path: str = generate_unique_dir(base_path=dir_path, name=run_name)

    for folder in ["weights", "metrics", "checkpoints"]:
        Path(experiment_path, folder).mkdir(parents=True, exist_ok=True)

    print(f"[EXPERIMENT] Directory created at: {experiment_path}")
    return experiment_path


def save_weights(experiment_path: str, filename: str, model: nn.Module) -> None:
    """

    :param experiment_path:
    :param filename:
    :param model:
    :return:
    """
    weights_path: Path = Path(experiment_path) / "weights" / filename
    torch.save(model.state_dict(), weights_path)


def save_checkpoint(experiment_path: str, filename: str, epoch: int, best_metric: float, model: nn.Module,
                    optimizer: torch.optim.Optimizer, scheduler, scaler: torch.amp.GradScaler | None) -> None:
    """

    :param experiment_path:
    :param filename:
    :param epoch:
    :param best_metric:
    :param model:
    :param optimizer:
    :param scheduler:
    :param scaler:
    :return:
    """
    checkpoint = {
        "epoch": epoch,
        "best_metric": best_metric,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler else None,
        "scaler": scaler.state_dict() if scaler else None,
    }

    path = Path(experiment_path) / "checkpoints" / filename
    torch.save(checkpoint, path)


def save_metrics(experiment_path: str, filename: str, metrics: dict, epoch: int) -> None:
    """

    :param experiment_path:
    :param metrics:
    :param epoch:
    :param filename:
    :return: None
    """
    metrics_dict: dict = {"epoch": epoch, "metrics": metrics}

    path = Path(experiment_path) / "metrics" / filename
    with open(path, "w") as f:
        json.dump(metrics_dict, f, indent=4)


def load_latest_checkpoint(experiment_path: str) -> dict:
    """
    Loads the checkpoint with the highest epoch number from experiment_path/checkpoints.
    Expected filename format: epoch_X.pt
    """
    checkpoints_dir = Path(experiment_path) / "checkpoints"

    pattern = re.compile(r"epoch_(\d+)\.pt")

    checkpoints = []
    for file in checkpoints_dir.iterdir():
        match = pattern.fullmatch(file.name)
        if match:
            epoch = int(match.group(1))
            checkpoints.append((epoch, file))

    latest_epoch, latest_checkpoint = max(checkpoints, key=lambda x: x[0])
    checkpoint = torch.load(latest_checkpoint, map_location=torch.device("cpu"))
    print(f"[CHECKPOINT] Loaded checkpoint from {latest_checkpoint} (epoch {latest_epoch})")

    return checkpoint


def train_one_epoch(*, model: nn.Module, loader: DataLoader, train_metrics: dict[str, Callable[..., dict[str, Any]]],
                    device: torch.device, optimizer: torch.optim.Optimizer, mixed_precision: bool, loss_fn: nn.Module,
                    scaler: torch.amp.GradScaler | None, num_classes: int,) -> tuple[float, dict[str, dict[str, Any]]]:
    """
    Train the model for a single epoch and compute training metrics.
    """
    model.train()

    running_loss: float = 0.0
    total_batches: int = len(loader)

    # Sums and counts so per-class averages are not biased by absent classes
    metrics_sum: dict[str, dict[str, Any]] = {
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
            outputs = model(images)
            loss = loss_fn(outputs, labels)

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
            out_detached = outputs.detach()
            for metric_name, metric_fn in train_metrics.items():
                metric_dict = metric_fn(out_detached, labels, num_classes=num_classes)

                mean_value = float(metric_dict["mean"])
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

    epoch_metrics: dict[str, dict[str, Any]] = {}
    for name in train_metrics:
        mean_avg = metrics_sum[name]["mean"] / total_batches

        per_class_avg: dict[int, float] = {}
        for cls, total in metrics_sum[name]["per_class"].items():
            count = metrics_sum[name]["per_class_count"][cls]
            per_class_avg[cls] = total / max(count, 1)

        epoch_metrics[name] = {"mean": mean_avg, "per_class": per_class_avg}

    return epoch_loss, epoch_metrics


def fit(model: nn.Module, optimizer: torch.optim.Optimizer, loss_function: nn.Module, train_metrics: dict,
        val_metrics: dict, device: str, train_loader: DataLoader, val_loader: DataLoader, epochs: int = 40,
        scheduler = None, mixed_precision: bool = True, start_epoch: int = 1, experiment_name: str = "U-Net",
        experiments_path: str = None) -> None:
    """

    :param model:
    :param optimizer:
    :param loss_function:
    :param train_metrics:
    :param val_metrics:
    :param device:
    :param train_loader:
    :param val_loader:
    :param epochs:
    :param scheduler:
    :param mixed_precision:
    :param start_epoch:
    :param experiment_name:
    :param experiments_path:
    :return:
    """

    train_metrics_names = list(train_metrics.keys())
    val_metrics_names = list(val_metrics.keys())
    best_val_score = float("inf")
    scaler = torch.amp.GradScaler(device=device, enabled=mixed_precision)
    device = torch.device(device)

    model.to(device)
    experiment_path = create_experiment_dir(experiments_path, experiment_name)

    for epoch in range(start_epoch, epochs + 1):
        print(f"\n===== Epoch {epoch}/{epochs} =====")
        loss_train, metrics_train = train_one_epoch(model=model, loader=train_loader, train_metrics=train_metrics,
                                                    device=device, optimizer=optimizer, loss_fn=loss_function,
                                                    mixed_precision=mixed_precision, scaler=scaler, num_classes=4)
        loss_val, metrics_val = validate_one_epoch(model=model, loader=val_loader, val_metrics=val_metrics,
                                                   device=device, loss_fn=loss_function, num_classes=4)

        train_metrics_str = " | ".join(f"{name}: {metrics_train[name]['mean']:.4f}" for name in train_metrics_names)
        val_metrics_str = " | ".join(f"{name}: {metrics_val[name]['mean']:.4f}" for name in val_metrics_names)

        print(f"[TRAIN] loss: {loss_train:.4f} | {train_metrics_str}")
        print(f"[VAL]   loss: {loss_val:.4f} | {val_metrics_str}")

        if scheduler is not None:
            scheduler.step()

        current_lr = optimizer.param_groups[0]["lr"]
        print(f"Current LR: {current_lr:.6e}")

        metrics_payload = {
            "train": {"loss": loss_train, "metrics": metrics_train},
            "val": {"loss": loss_val, "metrics": metrics_val}
        }
        save_metrics(experiment_path=experiment_path, filename=f"epoch_{epoch}.json", metrics=metrics_payload, epoch=epoch)
        save_weights(experiment_path=experiment_path, filename=f"epoch_{epoch}.pt", model=model)
        save_checkpoint(experiment_path=experiment_path, filename=f"epoch_{epoch}.pt", epoch=epoch, best_metric=loss_val,
                        model=model, optimizer=optimizer, scheduler=scheduler, scaler=scaler)

        if loss_val < best_val_score:
            best_val_score = loss_val
            save_weights(experiment_path=experiment_path, filename=f"best.pt", model=model)
            save_checkpoint(experiment_path=experiment_path, filename=f"best.pt", epoch=epoch, best_metric=loss_val,
                            model=model, optimizer=optimizer, scheduler=scheduler, scaler=scaler)


def resume_fit(model: nn.Module, optimizer: torch.optim.Optimizer, loss_function: nn.Module, train_metrics: dict,
               val_metrics: dict, device: str, train_loader: DataLoader, val_loader: DataLoader, epochs: int = 40,
               scheduler = None, mixed_precision: bool = True, start_epoch: int = 1, experiment_name: str = "U-Net",
               experiments_path: str = None) -> None:

    experiment_path = os.path.join(experiments_path, experiment_name)
    checkpoint = load_latest_checkpoint(experiment_path)

    scaler = torch.amp.GradScaler(device=device, enabled=mixed_precision)
    train_metrics_names = list(train_metrics.keys())
    val_metrics_names = list(val_metrics.keys())
    device = torch.device(device)

    model.to(device)

    start_epoch = checkpoint["epoch"] + 1
    best_val_score = checkpoint["best_metric"]
    model.load_state_dict(checkpoint["model"])
    scaler.load_state_dict(checkpoint["scaler"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    scheduler.load_state_dict(checkpoint["scheduler"])

    for epoch in range(start_epoch, epochs + 1):
        print(f"\n===== Epoch {epoch}/{epochs} =====")
        loss_train, metrics_train = train_one_epoch(model=model, loader=train_loader, train_metrics=train_metrics,
                                                    device=device, optimizer=optimizer, loss_fn=loss_function,
                                                    mixed_precision=mixed_precision, scaler=scaler, num_classes=4)
        loss_val, metrics_val = validate_one_epoch(model=model, loader=val_loader, val_metrics=val_metrics,
                                                   device=device, loss_fn=loss_function, num_classes=4)

        train_metrics_str = " | ".join(f"{name}: {metrics_train[name]['mean']:.4f}" for name in train_metrics_names)
        val_metrics_str = " | ".join(f"{name}: {metrics_val[name]['mean']:.4f}" for name in val_metrics_names)

        print(f"[TRAIN] loss: {loss_train:.4f} | {train_metrics_str}")
        print(f"[VAL]   loss: {loss_val:.4f} | {val_metrics_str}")

        if scheduler is not None:
            scheduler.step()

        current_lr = optimizer.param_groups[0]["lr"]
        print(f"Current LR: {current_lr:.6e}")

        metrics_payload = {
            "train": {"loss": loss_train, "metrics": metrics_train},
            "val": {"loss": loss_val, "metrics": metrics_val}
        }
        save_metrics(experiment_path=experiment_path, filename=f"epoch_{epoch}.json", metrics=metrics_payload, epoch=epoch)
        save_weights(experiment_path=experiment_path, filename=f"epoch_{epoch}.pt", model=model)
        save_checkpoint(experiment_path=experiment_path, filename=f"epoch_{epoch}.pt", epoch=epoch, best_metric=loss_val,
                        model=model, optimizer=optimizer, scheduler=scheduler, scaler=scaler)

        if loss_val < best_val_score:
            best_val_score = loss_val
            save_weights(experiment_path=experiment_path, filename=f"best.pt", model=model)
            save_checkpoint(experiment_path=experiment_path, filename=f"best.pt", epoch=epoch, best_metric=loss_val,
                            model=model, optimizer=optimizer, scheduler=scheduler, scaler=scaler)