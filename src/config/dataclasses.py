from dataclasses import dataclass


@dataclass
class ModelConfig:
    input_channels: int
    output_classes: int
    encoder_channels: list[int]
    middle_channels: int
    decoder_channels: list[int]
    initializer: dict
    normalization: dict
    dropout: dict

@dataclass
class ActivationConfig:
    encoder: dict
    decoder: dict

@dataclass
class LossConfig:
    type: str
    types: dict

@dataclass
class MetricConfig:
    metrics: list[str]

@dataclass
class OptimizerConfig:
    type: str
    optimizers: dict

@dataclass
class SchedulerConfig:
    type: str
    schedulers: dict[str, dict]

@dataclass
class TrainingConfig:
    epochs: int
    mixed_precision: bool
    save_best_on: str
    early_stopping: bool
    early_stopping_patience: int
    device: str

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
class ConfigContent:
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
    model: ModelConfig
    activations: ActivationConfig
    loss: LossConfig
    metrics: MetricConfig
    val_metrics: MetricConfig
    optimizer: OptimizerConfig
    scheduler: SchedulerConfig
    training: TrainingConfig
