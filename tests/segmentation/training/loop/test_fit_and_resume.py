import json
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from segmentation.metrics import dice_score, iou_score
from segmentation.models import UNet
from segmentation.training import CombinedLoss, fit, load_data, resume_fit
from segmentation.training.loop import fit_and_resume


def metric_functions() -> dict[str, Callable[..., dict[str, Any]]]:
    """The metrics computed in these tests."""
    return {"dice_score": dice_score, "iou_score": iou_score}


def fit_kwargs(model: UNet, loader: DataLoader, tmp_path: Path, epochs: int = 2) -> dict[str, Any]:
    """Arguments for fit/resume_fit: a run named "run" under tmp_path on CPU without AMP."""
    optimizer: torch.optim.Optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    return dict(
        model=model, optimizer=optimizer, loss_function=CombinedLoss(),
        train_metrics=metric_functions(), val_metrics=metric_functions(), device="cpu",
        train_loader=loader, val_loader=loader, epochs=epochs,
        scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs),
        mixed_precision=False, experiment_name="run", experiments_path=str(tmp_path),
    )


def test_fit_saves_artifacts_for_every_epoch(model: UNet, loader: DataLoader, tmp_path: Path) -> None:
    fit(**fit_kwargs(model, loader, tmp_path))
    run: Path = tmp_path / "run"

    assert sorted(path.name for path in (run / "weights").iterdir()) == ["best.pt", "epoch_1.pt", "epoch_2.pt"]
    assert sorted(path.name for path in (run / "checkpoints").iterdir()) == ["best.pt", "epoch_1.pt", "epoch_2.pt"]
    assert sorted(path.name for path in (run / "metrics").iterdir()) == ["epoch_1.json", "epoch_2.json"]

    record: dict[str, Any] = json.loads((run / "metrics" / "epoch_2.json").read_text())
    assert record["epoch"] == 2
    assert {"train", "val"} == set(record["metrics"])
    assert "dice_score" in record["metrics"]["val"]["metrics"]


def test_fit_steps_scheduler_once_per_epoch(model: UNet, loader: DataLoader, tmp_path: Path) -> None:
    kwargs: dict[str, Any] = fit_kwargs(model, loader, tmp_path, epochs=2)
    fit(**kwargs)
    assert kwargs["scheduler"].last_epoch == 2


def test_fit_never_overwrites_existing_experiment(model: UNet, loader: DataLoader, tmp_path: Path) -> None:
    (tmp_path / "run").mkdir()
    fit(**fit_kwargs(model, loader, tmp_path, epochs=1))
    assert (tmp_path / "run-1" / "weights" / "epoch_1.pt").exists()


def fake_validation(monkeypatch: pytest.MonkeyPatch, losses: list[float] | None = None,
                    dice: list[float] | None = None, hd: list[float] | None = None) -> None:
    """Replace validation with a scripted sequence of (loss, dice_score, hd95) values."""
    epoch_count: int = len(losses or dice or hd)
    loss_values: Iterator[float] = iter(losses or [1.0] * epoch_count)
    dice_values: Iterator[float] = iter(dice or [0.0] * epoch_count)
    hd95_values: Iterator[float] = iter(hd or [0.0] * epoch_count)

    def scripted_validation(**kwargs: Any) -> tuple[float, dict[str, dict[str, Any]]]:
        metrics: dict[str, dict[str, Any]] = {"dice_score": {"mean": next(dice_values), "per_class": {}},
                                              "iou_score": {"mean": 0.0, "per_class": {}},
                                              "hd95": {"mean": next(hd95_values), "per_class": {}}}
        return next(loss_values), {name: metrics[name] for name in kwargs["val_metrics"]}

    monkeypatch.setattr(fit_and_resume, "validate_one_epoch", scripted_validation)


def best_epoch(tmp_path: Path) -> int:
    return torch.load(tmp_path / "run" / "checkpoints" / "best.pt")["epoch"]


def epochs_run(tmp_path: Path) -> int:
    return len(list((tmp_path / "run" / "metrics").iterdir()))


def test_fit_keeps_best_weights_by_validation_loss(
    model: UNet,
    loader: DataLoader,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_validation(monkeypatch, losses=[0.5, 0.9, 0.3])
    fit(**fit_kwargs(model, loader, tmp_path, epochs=3))

    best: dict[str, Any] = torch.load(tmp_path / "run" / "checkpoints" / "best.pt")
    assert best["epoch"] == 3
    epoch_3: dict[str, torch.Tensor] = torch.load(tmp_path / "run" / "weights" / "epoch_3.pt")
    best_weights: dict[str, torch.Tensor] = torch.load(tmp_path / "run" / "weights" / "best.pt")
    assert all(torch.equal(epoch_3[key], best_weights[key]) for key in epoch_3)


def test_checkpoint_stores_best_score_so_far(
    model: UNet,
    loader: DataLoader,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_validation(monkeypatch, losses=[0.5, 0.9])
    fit(**fit_kwargs(model, loader, tmp_path, epochs=2))

    epoch_2: dict[str, Any] = torch.load(tmp_path / "run" / "checkpoints" / "epoch_2.pt")
    assert epoch_2["best_metric"] == 0.5
    assert epoch_2["epochs_without_improvement"] == 1


def test_save_best_on_metric_is_maximised(
    model: UNet,
    loader: DataLoader,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_validation(monkeypatch, losses=[0.1, 0.9, 0.5], dice=[0.2, 0.8, 0.5])
    fit(**fit_kwargs(model, loader, tmp_path, epochs=3), save_best_on="dice_score")
    assert best_epoch(tmp_path) == 2


def test_save_best_on_hd95_is_minimised(
    model: UNet,
    loader: DataLoader,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    metrics: dict[str, Any] = {**metric_functions(), "hd95": object()}
    fake_validation(monkeypatch, hd=[9.0, 4.0, 6.0])
    fit(**{**fit_kwargs(model, loader, tmp_path, epochs=3), "val_metrics": metrics}, save_best_on="hd95")
    assert best_epoch(tmp_path) == 2


def test_save_best_on_unknown_metric_raises(model: UNet, loader: DataLoader, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="save_best_on"):
        fit(**fit_kwargs(model, loader, tmp_path), save_best_on="accuracy")
    assert not (tmp_path / "run").exists()  # fails before creating the experiment


def test_early_stopping_after_patience_is_exhausted(
    model: UNet,
    loader: DataLoader,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_validation(monkeypatch, losses=[0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    fit(**fit_kwargs(model, loader, tmp_path, epochs=6), early_stopping=True, early_stopping_patience=2)
    assert epochs_run(tmp_path) == 3  # best at epoch 1, then 2 non-improving epochs


def test_early_stopping_counter_resets_on_improvement(
    model: UNet,
    loader: DataLoader,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_validation(monkeypatch, losses=[0.5, 0.6, 0.4, 0.6, 0.7])
    fit(**fit_kwargs(model, loader, tmp_path, epochs=5), early_stopping=True, early_stopping_patience=2)
    assert epochs_run(tmp_path) == 5  # without the reset it would stop at epoch 3


def test_early_stopping_disabled_by_default(
    model: UNet,
    loader: DataLoader,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_validation(monkeypatch, losses=[0.5, 0.6, 0.7, 0.8])
    fit(**fit_kwargs(model, loader, tmp_path, epochs=4))
    assert epochs_run(tmp_path) == 4


def test_num_classes_is_passed_to_metrics(tiny_unet_kwargs: dict[str, Any], loader: DataLoader, tmp_path: Path) -> None:
    model: UNet = UNet(**{**tiny_unet_kwargs, "output_channels": 2})
    binary_loader: DataLoader = DataLoader(
        TensorDataset(loader.dataset.tensors[0], loader.dataset.tensors[1].clamp(max=1)), batch_size=4
    )
    fit(**fit_kwargs(model, binary_loader, tmp_path, epochs=1), num_classes=2)

    record: dict[str, Any] = json.loads((tmp_path / "run" / "metrics" / "epoch_1.json").read_text())
    assert set(record["metrics"]["val"]["metrics"]["dice_score"]["per_class"]) == {"0", "1"}


def test_resume_keeps_comparing_against_true_best(
    model: UNet,
    loader: DataLoader,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tiny_unet_kwargs: dict[str, Any],
) -> None:
    """Regression: a resumed run must not overwrite best.pt with a worse model."""
    fake_validation(monkeypatch, losses=[0.3, 0.9])
    fit(**fit_kwargs(model, loader, tmp_path, epochs=2))

    fake_validation(monkeypatch, losses=[0.5])
    resume_fit(**fit_kwargs(UNet(**tiny_unet_kwargs), loader, tmp_path, epochs=3))
    assert best_epoch(tmp_path) == 1


def test_resume_restores_early_stopping_counter(
    model: UNet,
    loader: DataLoader,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tiny_unet_kwargs: dict[str, Any],
) -> None:
    fake_validation(monkeypatch, losses=[0.3, 0.9])
    fit(**fit_kwargs(model, loader, tmp_path, epochs=2), early_stopping=True, early_stopping_patience=2)

    fake_validation(monkeypatch, losses=[0.8, 0.7, 0.6])
    resume_fit(**fit_kwargs(UNet(**tiny_unet_kwargs), loader, tmp_path, epochs=5),
               early_stopping=True, early_stopping_patience=2)
    assert epochs_run(tmp_path) == 3  # counter was 1 after epoch 2, reaches 2 at epoch 3


def test_resume_without_scheduler(
    model: UNet,
    loader: DataLoader,
    tmp_path: Path,
    tiny_unet_kwargs: dict[str, Any],
) -> None:
    fit(**fit_kwargs(model, loader, tmp_path, epochs=1))
    resume_fit(**{**fit_kwargs(UNet(**tiny_unet_kwargs), loader, tmp_path, epochs=2), "scheduler": None})
    assert epochs_run(tmp_path) == 2


def test_resume_fit_continues_from_latest_checkpoint(
    model: UNet,
    loader: DataLoader,
    tmp_path: Path,
    tiny_unet_kwargs: dict[str, Any],
) -> None:
    fit(**fit_kwargs(model, loader, tmp_path, epochs=2))

    fresh: UNet = UNet(**tiny_unet_kwargs)
    resume_fit(**{k: v for k, v in fit_kwargs(fresh, loader, tmp_path, epochs=3).items()})

    run: Path = tmp_path / "run"
    assert (run / "metrics" / "epoch_3.json").exists()
    assert not (tmp_path / "run-1").exists()  # resumed in place, not a new experiment
    assert torch.load(run / "checkpoints" / "epoch_3.pt")["epoch"] == 3


def test_training_history_can_be_loaded_for_plots(model: UNet, loader: DataLoader, tmp_path: Path) -> None:
    fit(**fit_kwargs(model, loader, tmp_path, epochs=2))
    history: dict[str, Any] = load_data(str(tmp_path / "run"))
    assert history["epoch"] == [1, 2]
    assert len(history["val"]["mean"]["loss"]) == 2
    assert len(history["train"]["1"]["dice_score"]) == 2
    assert history["train"]["1"]["loss"] == [None, None]  # the loss has no per-class values


@pytest.mark.parametrize("name, lower", [("loss", True), ("hd95", True), ("dice_score", False)])
def test_is_lower_better(name: str, lower: bool) -> None:
    assert fit_and_resume.is_lower_better(name) is lower


def test_format_epoch_summary() -> None:
    summary: str = fit_and_resume.format_epoch_summary("TRAIN", 0.4, {"dice_score": {"mean": 0.8, "per_class": {}}})
    assert summary == "[TRAIN] loss: 0.4000 | dice_score: 0.8000"
