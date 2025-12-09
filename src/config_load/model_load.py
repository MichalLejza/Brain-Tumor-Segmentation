from pathlib import Path
from dataclasses import dataclass
import yaml

# Global variables, used for opening config files.
CONFIG_PATH = Path(__file__).resolve().parents[2] / 'config' / 'model_config.yaml'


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


def load_model_config_file() -> 'ProcessConfig':
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        content = yaml.safe_load(f)

    config = ProcessConfig(
        model=ModelConfig(**content.get('model')),
        activations=ActivationConfig(**content.get('activation')),
        loss=LossConfig(**content.get('loss')),
        metrics=MetricConfig(content.get('train_metrics')),
        val_metrics=MetricConfig(content.get('val_metrics')),
        optimizer=OptimizerConfig(**content.get('optimizer')),
        scheduler=SchedulerConfig(**content.get('scheduler')),
        training=TrainingConfig(**content.get('training'))
    )

    return config

if __name__ == '__main__':
    config = load_model_config_file()
    for k, v in config.__dict__.items():
        print(k, v)