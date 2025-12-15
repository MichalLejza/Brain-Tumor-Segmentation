from dataclasses import dataclass


@dataclass
class PathsConfig:
    raw_dir: str
    train_dir: str
    test_dir: str
    val_dir: str

@dataclass
class DataPercentConfig:
    train: float
    test: float
    val: float

@dataclass
class TransformsConfig:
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
    raw_dirs: PathsConfig
    processed_dirs: PathsConfig
    sample_dirs: PathsConfig
    dataset_percent: DataPercentConfig
    train_transforms: TransformsConfig
    val_transforms: TransformsConfig
    test_transforms: TransformsConfig
    train_loader: DataLoaderConfig
    val_loader: DataLoaderConfig
    test_loader: DataLoaderConfig
