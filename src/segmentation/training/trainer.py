import os
from collections.abc import Callable
from typing import Any

import torch
from torch import nn
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import DataLoader
from tqdm import tqdm

from segmentation.training.experiment import (
    create_experiment_dir,
    load_latest_checkpoint,
    save_checkpoint,
    save_metrics,
    save_weights,
)
from segmentation.training.metric_totals import add_batch_metrics, average_metrics, create_metric_totals
from segmentation.training.validation import validate_one_epoch


def optimization_step(loss: torch.Tensor, optimizer: torch.optim.Optimizer,
                      scaler: torch.amp.GradScaler | None, mixed_precision: bool) -> None:
    """
    Backpropagate `loss` and update the weights, through the GradScaler under mixed precision.

    :raises ValueError: If mixed precision is on but no scaler is given.
    """
    if not mixed_precision:
        loss.backward()
        optimizer.step()
        return
    if scaler is None:
        raise ValueError("mixed_precision=True requires a GradScaler instance.")
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()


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
    Train the model for one pass over the loader.

    :param model: Model to train; switched to train mode.
    :param loader: Yields (images, masks) batches.
    :param train_metrics: Metric name -> function returning {"mean", "per_class"}.
    :param device: Device to run on.
    :param optimizer: Optimizer updating the model.
    :param mixed_precision: Run forward and loss under autocast and scale gradients.
    :param loss_fn: Loss module.
    :param scaler: GradScaler, required when `mixed_precision` is True.
    :param num_classes: Number of classes passed to the metrics.
    :return: (mean batch loss, metric name -> {"mean", "per_class"}); zeros for an empty loader.
    :raises ValueError: If mixed precision is on but no scaler is given.
    """
    model.train()
    running_loss: float = 0.0
    totals: dict[str, dict[str, Any]] = create_metric_totals(list(train_metrics))

    progress_bar: tqdm = tqdm(loader, desc="Training", leave=False)
    for batch_number, (loaded_images, loaded_masks) in enumerate(progress_bar, start=1):
        images: torch.Tensor = loaded_images.to(device, non_blocking=True)
        masks: torch.Tensor = loaded_masks.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=mixed_precision):
            outputs: torch.Tensor = model(images)
            loss: torch.Tensor = loss_fn(outputs, masks)
        optimization_step(loss, optimizer, scaler, mixed_precision)

        running_loss += float(loss.item())
        with torch.no_grad():
            add_batch_metrics(totals, train_metrics, outputs.detach(), masks, num_classes)
        progress_bar.set_postfix({"loss": running_loss / batch_number})

    batch_count: int = len(loader)
    return running_loss / max(batch_count, 1), average_metrics(totals, batch_count)


def is_lower_better(monitored_name: str) -> bool:
    """Loss and HD95 are minimised; every other metric is maximised."""
    return monitored_name in ("loss", "hd95")


def initial_best_score(monitored_name: str) -> float:
    """The worst possible score, so the first epoch always counts as an improvement."""
    return float("inf") if is_lower_better(monitored_name) else float("-inf")


def check_monitored_name(save_best_on: str, val_metrics: dict[str, Callable[..., dict[str, Any]]]) -> None:
    """
    :raises ValueError: If `save_best_on` is neither "loss" nor one of the validation metrics.
    """
    if save_best_on != "loss" and save_best_on not in val_metrics:
        raise ValueError(
            f"save_best_on='{save_best_on}' must be 'loss' or one of the validation metrics: "
            f"{sorted(val_metrics)}"
        )


def format_epoch_summary(split_name: str, loss: float, metrics: dict[str, dict[str, Any]]) -> str:
    """One log line such as ``[TRAIN] loss: 0.4000 | dice_score: 0.8000``."""
    metric_parts: list[str] = [f"{name}: {values['mean']:.4f}" for name, values in metrics.items()]
    return " | ".join([f"[{split_name}] loss: {loss:.4f}", *metric_parts])


def save_epoch_artifacts(*, experiment_path: str, epoch: int, epoch_results: dict[str, Any], improved: bool,
                         best_score: float, epochs_without_improvement: int, model: nn.Module,
                         optimizer: torch.optim.Optimizer, scheduler: LRScheduler | None,
                         scaler: torch.amp.GradScaler) -> None:
    """
    Save the epoch's metrics, weights and checkpoint, plus ``best.pt`` (weights and
    checkpoint) when the monitored value improved.

    :param epoch_results: {"train": {"loss", "metrics"}, "val": {"loss", "metrics"}}.
    """
    save_metrics(experiment_path=experiment_path, filename=f"epoch_{epoch}.json", metrics=epoch_results, epoch=epoch)
    save_weights(experiment_path=experiment_path, filename=f"epoch_{epoch}.pt", model=model)

    checkpoint_names: list[str] = [f"epoch_{epoch}.pt"]
    if improved:
        save_weights(experiment_path=experiment_path, filename="best.pt", model=model)
        checkpoint_names.append("best.pt")
    for filename in checkpoint_names:
        save_checkpoint(experiment_path=experiment_path, filename=filename, epoch=epoch, best_metric=best_score,
                        model=model, optimizer=optimizer, scheduler=scheduler, scaler=scaler,
                        epochs_without_improvement=epochs_without_improvement)


def run_epochs(
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    loss_function: nn.Module,
    train_metrics: dict[str, Callable[..., dict[str, Any]]],
    val_metrics: dict[str, Callable[..., dict[str, Any]]],
    device: torch.device,
    train_loader: DataLoader,
    val_loader: DataLoader,
    scheduler: LRScheduler | None,
    scaler: torch.amp.GradScaler,
    mixed_precision: bool,
    experiment_path: str,
    start_epoch: int,
    epochs: int,
    num_classes: int,
    save_best_on: str,
    best_score: float,
    early_stopping: bool,
    early_stopping_patience: int,
    epochs_without_improvement: int,
) -> None:
    """
    Epoch loop shared by :func:`fit` and :func:`resume_fit`: train, validate, step the
    scheduler, track the best score and save artifacts, stopping early if configured.
    `best_score` and `epochs_without_improvement` carry the state of a resumed run.
    """
    for epoch in range(start_epoch, epochs + 1):
        print(f"\n===== Epoch {epoch}/{epochs} =====")
        train_loss, train_results = train_one_epoch(
            model=model, loader=train_loader, train_metrics=train_metrics, device=device, optimizer=optimizer,
            loss_fn=loss_function, mixed_precision=mixed_precision, scaler=scaler, num_classes=num_classes,
        )
        val_loss, val_results = validate_one_epoch(
            model=model, loader=val_loader, val_metrics=val_metrics, device=device, loss_fn=loss_function,
            num_classes=num_classes,
        )
        print(format_epoch_summary("TRAIN", train_loss, train_results))
        print(format_epoch_summary("VAL  ", val_loss, val_results))

        if scheduler is not None:
            scheduler.step()
        print(f"Current LR: {float(optimizer.param_groups[0]['lr']):.6e}")

        monitored_value: float = val_loss if save_best_on == "loss" else float(val_results[save_best_on]["mean"])
        lower_is_better: bool = is_lower_better(save_best_on)
        improved: bool = monitored_value < best_score if lower_is_better else monitored_value > best_score
        if improved:
            best_score = monitored_value
            epochs_without_improvement = 0
            print(f"[BEST] {save_best_on} improved to {best_score:.4f}")
        else:
            epochs_without_improvement += 1

        save_epoch_artifacts(
            experiment_path=experiment_path, epoch=epoch, improved=improved, best_score=best_score,
            epoch_results={"train": {"loss": train_loss, "metrics": train_results},
                           "val": {"loss": val_loss, "metrics": val_results}},
            epochs_without_improvement=epochs_without_improvement, model=model, optimizer=optimizer,
            scheduler=scheduler, scaler=scaler,
        )
        if early_stopping and epochs_without_improvement >= max(early_stopping_patience, 1):
            print(f"[EARLY STOP] No improvement in {save_best_on} for {epochs_without_improvement} epochs.")
            break


def fit(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    loss_function: nn.Module,
    train_metrics: dict[str, Callable[..., dict[str, Any]]],
    val_metrics: dict[str, Callable[..., dict[str, Any]]],
    device: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 40,
    scheduler: LRScheduler | None = None,
    mixed_precision: bool = True,
    start_epoch: int = 1,
    experiment_name: str = "U-Net",
    experiments_path: str | None = None,
    num_classes: int = 4,
    save_best_on: str = "loss",
    early_stopping: bool = False,
    early_stopping_patience: int = 0,
) -> None:
    """
    Train a model for multiple epochs in a new experiment directory.

    Per epoch it saves ``metrics/epoch_<N>.json``, ``weights/epoch_<N>.pt`` and
    ``checkpoints/epoch_<N>.pt``, plus ``best.pt`` (weights and checkpoint) whenever the
    monitored validation value improves.

    :param model: Model to train.
    :param optimizer: Optimizer instance.
    :param loss_function: Loss function module.
    :param train_metrics: Metric functions computed during training.
    :param val_metrics: Metric functions computed during validation.
    :param device: Device string, e.g. "cpu" or "cuda:0".
    :param train_loader: DataLoader for training data.
    :param val_loader: DataLoader for validation data.
    :param epochs: Last epoch to run (inclusive).
    :param scheduler: Optional LR scheduler, stepped once per epoch.
    :param mixed_precision: Use autocast and a GradScaler.
    :param start_epoch: First epoch number (1-based).
    :param experiment_name: Experiment directory name (made unique if it exists).
    :param experiments_path: Base directory for experiments.
    :param num_classes: Number of segmentation classes, passed to the metrics.
    :param save_best_on: ``"loss"`` or a validation metric name; loss and ``hd95`` are
                         minimised, other metrics maximised.
    :param early_stopping: Stop once the monitored value has not improved for
                           ``early_stopping_patience`` consecutive epochs.
    :param early_stopping_patience: Non-improving epochs that trigger the stop (0 behaves like 1).
    """
    check_monitored_name(save_best_on, val_metrics)
    torch_device: torch.device = torch.device(device)
    model.to(torch_device)
    scaler: torch.amp.GradScaler = torch.amp.GradScaler(device=device, enabled=mixed_precision)
    experiment_path: str = create_experiment_dir(experiments_path, experiment_name)

    run_epochs(
        model=model, optimizer=optimizer, loss_function=loss_function,
        train_metrics=train_metrics, val_metrics=val_metrics, device=torch_device,
        train_loader=train_loader, val_loader=val_loader, scheduler=scheduler,
        scaler=scaler, mixed_precision=mixed_precision, experiment_path=experiment_path,
        start_epoch=start_epoch, epochs=epochs, num_classes=num_classes,
        save_best_on=save_best_on, best_score=initial_best_score(save_best_on),
        early_stopping=early_stopping, early_stopping_patience=early_stopping_patience,
        epochs_without_improvement=0,
    )


def resume_fit(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    loss_function: nn.Module,
    train_metrics: dict[str, Callable[..., dict[str, Any]]],
    val_metrics: dict[str, Callable[..., dict[str, Any]]],
    device: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 40,
    scheduler: LRScheduler | None = None,
    mixed_precision: bool = True,
    experiment_name: str = "U-Net",
    experiments_path: str | None = None,
    num_classes: int = 4,
    save_best_on: str = "loss",
    early_stopping: bool = False,
    early_stopping_patience: int = 0,
) -> None:
    """
    Resume training from the latest checkpoint of an existing experiment.

    Restores model, optimizer, scheduler (if given), AMP scaler, the best score so far and the
    early-stopping counter, then continues from ``checkpoint["epoch"] + 1`` up to ``epochs``
    in the same directory. Use the same ``save_best_on`` as the original run.
    Parameters are the same as for :func:`fit`.
    """
    check_monitored_name(save_best_on, val_metrics)
    experiment_path: str = os.path.join(experiments_path, experiment_name)
    checkpoint: dict[str, Any] = load_latest_checkpoint(experiment_path)

    torch_device: torch.device = torch.device(device)
    model.to(torch_device)
    scaler: torch.amp.GradScaler = torch.amp.GradScaler(device=device, enabled=mixed_precision)

    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    if checkpoint.get("scaler"):
        scaler.load_state_dict(checkpoint["scaler"])
    if scheduler is not None and checkpoint.get("scheduler") is not None:
        scheduler.load_state_dict(checkpoint["scheduler"])

    run_epochs(
        model=model, optimizer=optimizer, loss_function=loss_function,
        train_metrics=train_metrics, val_metrics=val_metrics, device=torch_device,
        train_loader=train_loader, val_loader=val_loader, scheduler=scheduler,
        scaler=scaler, mixed_precision=mixed_precision, experiment_path=experiment_path,
        start_epoch=int(checkpoint["epoch"]) + 1, epochs=epochs, num_classes=num_classes,
        save_best_on=save_best_on, best_score=float(checkpoint["best_metric"]),
        early_stopping=early_stopping, early_stopping_patience=early_stopping_patience,
        epochs_without_improvement=int(checkpoint.get("epochs_without_improvement", 0)),
    )
