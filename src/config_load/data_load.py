import os
from pathlib import Path
from dataclasses import dataclass
import yaml

# Global variables, used for opening config files.
CONFIG_PATH = Path(__file__).resolve().parents[2] / 'config' / 'dataset_config.yaml'


@dataclass
class RawDirs:
    raw_dir: str
    train_dir: str
    test_dir: str
    val_dir: str

@dataclass
class ProcessedDirs:
    raw_dir: str
    train_dir: str
    test_dir: str
    val_dir: str

@dataclass
class SampleDirs:
    raw_dir: str
    processed_dir: str

@dataclass
class DatasetPercent:
    train_percent: float
    test_percent: float
    val_percent: float

@dataclass
class TrainTransforms:
    pass

@dataclass
class ValTransforms:
    pass

@dataclass
class TestTransforms:
    pass

@dataclass
class TrainDataLoader:
    batch_size: int
    shuffle: bool
    num_workers: int
    pin_memory: bool
    persistent_workers: bool
    prefetch_factor: int
    drop_last: bool

@dataclass
class ValDataLoader:
    batch_size: int
    shuffle: bool
    num_workers: int
    pin_memory: bool
    persistent_workers: bool
    prefetch_factor: int
    drop_last: bool

@dataclass
class TestDataLoader:
    batch_size: int
    shuffle: bool
    num_workers: int
    pin_memory: bool
    persistent_workers: bool
    prefetch_factor: int
    drop_last: bool

@dataclass
class DatasetConfig:
    raw_dirs: RawDirs
    processed_dirs: ProcessedDirs
    sample_dirs: SampleDirs
    dataset_percent: DatasetPercent
    train_transforms: TrainTransforms
    val_transforms: ValTransforms
    test_transforms: TestTransforms
    train_loader: TrainDataLoader
    val_loader: ValDataLoader
    test_loader: TestDataLoader


def load_dataset_config() -> 'DatasetConfig':
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        content = yaml.safe_load(f)

    config = DatasetConfig(
        raw_dirs=RawDirs(**content.get('raw_paths')),
        processed_dirs=ProcessedDirs(**content.get('processed_paths')),
        sample_dirs=SampleDirs(**content.get('sample_paths')),
        dataset_percent=DatasetPercent(**content.get('dataset_percent')),

    )

    return config