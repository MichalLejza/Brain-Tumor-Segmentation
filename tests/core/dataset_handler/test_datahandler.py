import numpy as np
import pytest
from torch.utils.data import DataLoader

from src.core.config import (
    DataLoaderConfig,
    DataPercentConfig,
    PathsConfig,
    TransformsConfig,
)
from src.core.dataset_handler.datahandler import DataHandler


def _create_patient(root, patient_id: str, num_slices: int):
    patient_dir = root / patient_id
    patient_dir.mkdir(parents=True)
    for i in range(num_slices):
        arr = np.random.rand(4, 32, 32).astype(np.float32)
        np.save(patient_dir / f"slice_{i:03d}.npy", arr)
        mask = np.zeros((32, 32), dtype=np.int64)
        np.save(patient_dir / f"mask_{i:03d}.npy", mask)


@pytest.fixture
def dataset_root(tmp_path):
    train = tmp_path / "train"
    val = tmp_path / "val"
    test = tmp_path / "test"
    for split in [train, val, test]:
        split.mkdir()
        _create_patient(split, "001", 4)
    return tmp_path


@pytest.fixture
def paths_config(dataset_root):
    return PathsConfig(
        raw_dir=str(dataset_root),
        train_dir=str(dataset_root / "train"),
        val_dir=str(dataset_root / "val"),
        test_dir=str(dataset_root / "test"),
    )


@pytest.fixture
def percent_config():
    return DataPercentConfig(train=1.0, val=1.0, test=1.0)


@pytest.fixture
def loader_config():
    return DataLoaderConfig(
        batch_size=2,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
        persistent_workers=False,
        prefetch_factor=2,
        drop_last=False,
    )


@pytest.fixture
def transform_config():
    return TransformsConfig(transforms=[
        {"name": "ToTensor"},
    ])


def test_datahandler_train_split(paths_config, percent_config, loader_config, transform_config):
    handler = DataHandler(
        paths=paths_config,
        percent=percent_config,
        loaders_config=loader_config,
        transform_config=transform_config,
        split="train",
    )
    assert isinstance(handler.get_loader(), DataLoader)
    assert len(handler.dataset) == 4


def test_datahandler_val_split(paths_config, percent_config, loader_config, transform_config):
    handler = DataHandler(
        paths=paths_config,
        percent=percent_config,
        loaders_config=loader_config,
        transform_config=transform_config,
        split="val",
    )
    assert len(handler.dataset) == 4


def test_datahandler_test_split(paths_config, percent_config, loader_config, transform_config):
    handler = DataHandler(
        paths=paths_config,
        percent=percent_config,
        loaders_config=loader_config,
        transform_config=transform_config,
        split="test",
    )
    assert len(handler.dataset) == 4


def test_datahandler_unknown_split_raises(paths_config, percent_config, loader_config, transform_config):
    with pytest.raises(NotImplementedError):
        DataHandler(
            paths=paths_config,
            percent=percent_config,
            loaders_config=loader_config,
            transform_config=transform_config,
            split="unknown",
        )


def test_datahandler_loader_batch_size(paths_config, percent_config, loader_config, transform_config):
    handler = DataHandler(
        paths=paths_config,
        percent=percent_config,
        loaders_config=loader_config,
        transform_config=transform_config,
        split="train",
    )
    loader = handler.get_loader()
    assert loader.batch_size == 2


def test_datahandler_percent_subset(paths_config, loader_config, transform_config):
    percent = DataPercentConfig(train=0.5, val=1.0, test=1.0)
    handler = DataHandler(
        paths=paths_config,
        percent=percent,
        loaders_config=loader_config,
        transform_config=transform_config,
        split="train",
    )
    assert len(handler.dataset) == 2


def test_datahandler_repr_contains_split(paths_config, percent_config, loader_config, transform_config):
    handler = DataHandler(
        paths=paths_config,
        percent=percent_config,
        loaders_config=loader_config,
        transform_config=transform_config,
        split="train",
    )
    assert "train" in repr(handler)
