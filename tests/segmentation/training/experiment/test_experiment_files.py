import json
from pathlib import Path
from typing import Any

import pytest
import torch

from segmentation.training.experiment.experiment_files import (
    create_experiment_dir,
    generate_unique_dir,
    load_latest_checkpoint,
    save_checkpoint,
    save_metrics,
    save_weights,
)


@pytest.fixture
def experiment(tmp_path: Path) -> str:
    return create_experiment_dir(str(tmp_path), "U-Net")


def test_generate_unique_dir_appends_suffix(tmp_path: Path) -> None:
    first: str = generate_unique_dir(str(tmp_path), "run")
    second: str = generate_unique_dir(str(tmp_path), "run")
    third: str = generate_unique_dir(str(tmp_path), "run")

    assert [path.rsplit("/", 1)[1] for path in (first, second, third)] == ["run", "run-1", "run-2"]
    assert all((tmp_path / name).is_dir() for name in ("run", "run-1", "run-2"))


def test_create_experiment_dir_has_standard_layout(experiment: str, tmp_path: Path) -> None:
    assert experiment == str(tmp_path / "U-Net")
    assert sorted(path.name for path in (tmp_path / "U-Net").iterdir()) == ["checkpoints", "metrics", "weights"]


def test_save_weights_round_trip(experiment: str) -> None:
    model: torch.nn.Linear = torch.nn.Linear(3, 2)
    save_weights(experiment, "best.pt", model)

    restored: torch.nn.Linear = torch.nn.Linear(3, 2)
    restored.load_state_dict(torch.load(f"{experiment}/weights/best.pt"))
    assert torch.equal(restored.weight, model.weight)


def test_save_metrics_writes_epoch_and_payload(experiment: str) -> None:
    payload: dict[str, Any] = {"train": {"loss": 0.5}, "val": {"loss": 0.7}}
    save_metrics(experiment, "epoch_3.json", payload, epoch=3)

    saved: dict[str, Any] = json.loads(Path(f"{experiment}/metrics/epoch_3.json").read_text())
    assert saved == {"epoch": 3, "metrics": payload}


def test_checkpoint_contains_full_training_state(experiment: str) -> None:
    model: torch.nn.Linear = torch.nn.Linear(3, 2)
    optimizer: torch.optim.Optimizer = torch.optim.Adam(model.parameters())
    scheduler: torch.optim.lr_scheduler.StepLR = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)
    save_checkpoint(experiment, "epoch_1.pt", 1, 0.42, model, optimizer, scheduler, scaler=None)

    checkpoint: dict[str, Any] = torch.load(f"{experiment}/checkpoints/epoch_1.pt")
    assert checkpoint["epoch"] == 1 and checkpoint["best_metric"] == 0.42
    assert set(checkpoint) == {"epoch", "best_metric", "model", "optimizer", "scheduler", "scaler",
                         "epochs_without_improvement"}
    assert checkpoint["epochs_without_improvement"] == 0
    assert checkpoint["scheduler"] is not None and checkpoint["scaler"] is None


def test_load_latest_checkpoint_compares_epochs_numerically(experiment: str) -> None:
    model: torch.nn.Linear = torch.nn.Linear(3, 2)
    optimizer: torch.optim.Optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    for epoch in (2, 9, 10):
        save_checkpoint(experiment, f"epoch_{epoch}.pt", epoch, 0.0, model, optimizer, None, None)
    save_checkpoint(experiment, "best.pt", 99, 0.0, model, optimizer, None, None)  # not an epoch file

    assert load_latest_checkpoint(experiment)["epoch"] == 10


def test_load_latest_checkpoint_without_checkpoints_raises(experiment: str) -> None:
    with pytest.raises(ValueError, match="No checkpoints"):
        load_latest_checkpoint(experiment)
