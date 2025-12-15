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
class ProcessConfig:
    model: ModelConfig
    activations: ActivationConfig
    loss: LossConfig
    metrics: MetricConfig
    val_metrics: MetricConfig
    optimizer: OptimizerConfig
    scheduler: SchedulerConfig
    training: TrainingConfig
