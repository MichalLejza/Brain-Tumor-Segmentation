from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch
from torch.utils.data import DataLoader

from segmentation.config import (
    DataLoaderConfig,
    DataPercentConfig,
    PathsConfig,
    TransformsConfig,
)
from segmentation.data import DataHandler


@pytest.fixture
def paths(tmp_path: Path, make_patient: Callable[..., Path]) -> PathsConfig:
    make_patient(tmp_path / "train" / "0", slice_count=4)
    make_patient(tmp_path / "train" / "1", slice_count=3)
    make_patient(tmp_path / "val" / "2", slice_count=2)
    make_patient(tmp_path / "test" / "3", slice_count=1)
    return PathsConfig(
        raw_dir=str(tmp_path),
        train_dir=str(tmp_path / "train"),
        val_dir=str(tmp_path / "val"),
        test_dir=str(tmp_path / "test"),
    )


@pytest.fixture
def transforms() -> TransformsConfig:
    return TransformsConfig([{"name": "ToTensor"}, {"name": "Resize", "height": 16, "width": 16}])


def loader_config(**overrides: Any) -> DataLoaderConfig:
    """A small single-process loader config; keyword arguments override single fields."""
    defaults: dict[str, Any] = dict(batch_size=2, shuffle=False, num_workers=0, pin_memory=False,
                    persistent_workers=False, prefetch_factor=2, drop_last=False)
    return DataLoaderConfig(**{**defaults, **overrides})


def build_handler(paths: PathsConfig, transforms: TransformsConfig, split: str = "train",
                  percent: DataPercentConfig | None = None, **loader_overrides: Any) -> DataHandler:
    return DataHandler(
        paths=paths,
        percent=percent or DataPercentConfig(train=1.0, val=1.0, test=1.0),
        loaders_config=loader_config(**loader_overrides),
        transform_config=transforms,
        split=split,
    )


@pytest.mark.parametrize("split, sample_count", [("train", 7), ("val", 2), ("test", 1)])
def test_selects_directory_for_split(
    paths: PathsConfig,
    transforms: TransformsConfig,
    split: str,
    sample_count: int,
) -> None:
    assert len(build_handler(paths, transforms, split).dataset) == sample_count


def test_unknown_split_raises(paths: PathsConfig, transforms: TransformsConfig) -> None:
    with pytest.raises(NotImplementedError):
        build_handler(paths, transforms, split="holdout")


def test_loader_yields_transformed_batches(paths: PathsConfig, transforms: TransformsConfig) -> None:
    images, masks = next(iter(build_handler(paths, transforms).get_loader()))
    assert images.shape == (2, 4, 16, 16) and images.dtype == torch.float32
    assert masks.shape == (2, 1, 16, 16) and masks.dtype == torch.int64


def test_loader_settings_come_from_config(paths: PathsConfig, transforms: TransformsConfig) -> None:
    loader: DataLoader = build_handler(paths, transforms, batch_size=3, drop_last=True).get_loader()
    assert loader.batch_size == 3
    assert len(loader) == 2  # 7 samples, batch 3, drop_last


def test_percent_is_applied_per_split(paths: PathsConfig, transforms: TransformsConfig) -> None:
    percent: DataPercentConfig = DataPercentConfig(train=0.5, val=1.0, test=1.0)
    assert len(build_handler(paths, transforms, percent=percent).dataset) == 3


def test_works_without_worker_processes(paths: PathsConfig, transforms: TransformsConfig) -> None:
    """CPU-only / CI runs use num_workers=0; worker-only options must then be dropped."""
    loader: DataLoader = build_handler(paths, transforms, num_workers=0, persistent_workers=True).get_loader()
    images, _ = next(iter(loader))
    assert images.shape == (2, 4, 16, 16)
    assert loader.prefetch_factor is None and loader.persistent_workers is False


def test_worker_options_are_kept_with_workers(paths: PathsConfig, transforms: TransformsConfig) -> None:
    loader: DataLoader = build_handler(paths, transforms, num_workers=1, prefetch_factor=3).get_loader()
    assert loader.prefetch_factor == 3
