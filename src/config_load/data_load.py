from dataclasses import dataclass
from pathlib import Path

import yaml

# Global variables, used for opening config files.
CONFIG_PATH = Path(__file__).resolve().parents[2] / 'config' / 'dataset_config.yaml'


@dataclass
class DataPaths:
    raw_dir: str
    train_dir: str
    test_dir: str
    val_dir: str

@dataclass
class DatasetPercent:
    train: float
    test: float
    val: float

@dataclass
class TransformsList:
    transforms: list[dict]

@dataclass
class DataLoaderConfig:
    batch_size: int
    shuffle: bool
    num_workers: int
    pin_memory: bool
    persistent_workers: bool
    prefetch_factor: int
    drop_last: bool

@dataclass
class DatasetConfig:
    raw_dirs: DataPaths
    processed_dirs: DataPaths
    sample_dirs: DataPaths
    dataset_percent: DatasetPercent
    train_transforms: TransformsList
    val_transforms: TransformsList
    test_transforms: TransformsList
    train_loader: DataLoaderConfig
    val_loader: DataLoaderConfig
    test_loader: DataLoaderConfig


def load_dataset_config() -> 'DatasetConfig':
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        content = yaml.safe_load(f)

    data_config = DatasetConfig(
        raw_dirs=DataPaths(**content.get('raw_paths')),
        processed_dirs=DataPaths(**content.get('processed_paths')),
        sample_dirs=DataPaths(**content.get('sample_paths')),
        dataset_percent=DatasetPercent(**content.get('dataset_percent')),
        train_transforms=TransformsList(content.get('train_transform')),
        val_transforms=TransformsList(content.get('val_transform')),
        test_transforms=TransformsList(content.get('test_transform')),
        train_loader=DataLoaderConfig(**content.get('loader').get('train')),
        val_loader=DataLoaderConfig(**content.get('loader').get('val')),
        test_loader=DataLoaderConfig(**content.get('loader').get('test')),
    )
    return data_config
