import copy
import json
import random
from collections.abc import Callable
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pytest
import torch
import yaml

from segmentation.config import TransformsConfig
from segmentation.data import Transforms
from segmentation.inference import Predictor
from segmentation.models import UNet

matplotlib.use("Agg")


@pytest.fixture(autouse=True)
def seed_everything() -> None:
    """Make every test deterministic (augmentations, random tensors, sampling)."""
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)


@pytest.fixture
def relu_config() -> dict[str, Any]:
    return {"type": "relu", "types": {"relu": {"inplace": True}}}


@pytest.fixture
def batch_norm_config() -> dict[str, Any]:
    return {"type": "batch", "types": {"batch": {"eps": 1e-5, "momentum": 0.1}}}


@pytest.fixture
def no_dropout() -> dict[str, float]:
    return {"rate": 0.0}


@pytest.fixture
def tiny_unet_kwargs(relu_config: dict[str, Any], batch_norm_config: dict[str, Any],
                     no_dropout: dict[str, float]) -> dict[str, Any]:
    """A 2-level U-Net that is fast enough to train on CPU in tests."""
    return dict(
        input_channels=4,
        output_channels=4,
        encoder_channels=[8, 16],
        middle_channels=32,
        decoder_channels=[16, 8],
        activation_encoder=relu_config,
        activation_decoder=relu_config,
        normalization=batch_norm_config,
        dropout=no_dropout,
        initializer={"type": "he", "types": {}},
    )


@pytest.fixture
def config_path() -> Path:
    """Path to the repository's config.yaml."""
    return Path(__file__).resolve().parents[2] / "config.yaml"


@pytest.fixture
def raw_config(config_path: Path) -> dict[str, Any]:
    """The repository's config.yaml as a plain dict (deep copy, safe to mutate)."""
    return copy.deepcopy(yaml.safe_load(config_path.read_text(encoding="utf-8")))


@pytest.fixture
def write_config(tmp_path: Path) -> Callable[..., Path]:
    """Write a config dict to a temporary YAML file and return its path."""

    def write(config: dict[str, Any], name: str = "config.yaml") -> Path:
        path: Path = tmp_path / name
        path.write_text(yaml.safe_dump(config), encoding="utf-8")
        return path

    return write


def write_patient(
    patient_dir: Path,
    slice_count: int = 3,
    size: tuple[int, int] = (32, 32),
    with_masks: bool = True,
) -> Path:
    """Create a patient folder with random 4-channel slices and label masks."""
    patient_dir.mkdir(parents=True, exist_ok=True)
    height, width = size
    for slice_index in range(slice_count):
        image: np.ndarray = np.random.rand(4, height, width).astype(np.float32)
        np.save(patient_dir / f"slice_{slice_index:03d}.npy", image)
        if with_masks:
            mask: np.ndarray = np.random.randint(0, 4, size=(1, height, width)).astype(np.uint8)
            np.save(patient_dir / f"mask_{slice_index:03d}.npy", mask)
    return patient_dir


@pytest.fixture
def make_patient() -> Callable[..., Path]:
    """Factory fixture exposing `write_patient` to tests."""
    return write_patient


@pytest.fixture
def processed_split(tmp_path: Path) -> Path:
    """A split folder with two patients (3 + 2 slices)."""
    split: Path = tmp_path / "train"
    write_patient(split / "0", slice_count=3)
    write_patient(split / "1", slice_count=2)
    return split


def write_epoch_metrics(metrics_dir: Path, epoch: int, val_loss: float) -> None:
    """Write an epoch_N.json file as saved by the training loop."""
    metrics_dir.mkdir(parents=True, exist_ok=True)
    split_results: dict[str, Any] = {
        "loss": val_loss,
        "metrics": {"dice_score": {"mean": 0.5, "per_class": {"0": 0.9, "1": 0.1}}},
    }
    content: dict[str, Any] = {"epoch": epoch, "metrics": {"train": split_results, "val": split_results}}
    (metrics_dir / f"epoch_{epoch}.json").write_text(json.dumps(content))


@pytest.fixture
def write_epoch() -> Callable[..., None]:
    """Factory fixture exposing `write_epoch_metrics` to tests."""
    return write_epoch_metrics


@pytest.fixture
def predictor(tiny_unet_kwargs: dict[str, Any]) -> Predictor:
    """An untrained tiny U-Net on CPU, working on 32x32 slices."""
    transforms: Transforms = Transforms(TransformsConfig([
        {"name": "ToTensor"},
        {"name": "Resize", "height": 32, "width": 32},
    ]))
    return Predictor(model=UNet(**tiny_unet_kwargs), transforms=transforms, device="cpu")
