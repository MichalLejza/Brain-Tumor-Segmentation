from pathlib import Path
from dataclasses import dataclass
import yaml

# Global variables, used for opening config files.
CONFIG_PATH = Path(__file__).resolve().parents[2] / 'config' / 'model_config.yaml'


@dataclass
class Model:
    input_channels: int
    output_classes: int
    encoder_channels: list[int]
    middle_channels: int
    decoder_channels: list[int]
    initializer: str
    normalization: str
    dropout: float

@dataclass
class Activations:
    encoder: str
    decoder: str

@dataclass
class LossFunction:
    type: str
    gamma: float
    dice_weight: float
    focal_weight: float

@dataclass
class Metrics:
    metrics: list[str]

@dataclass
class Optimizer:
    type: str
    lr: float
    weight_decay: float
    betas: list[float]
    momentum: float

@dataclass
class Scheduler:
    type: str
    schedulers: dict[str, dict]

@dataclass
class Training:
    epochs: int
    mixed_precision: bool
    save_best_on: str
    early_stopping: bool
    early_stopping_patience: int
    device: str

@dataclass
class TrainingConfig:
    model: Model
    activations: Activations
    loss: LossFunction
    metrics: Metrics
    val_metrics: Metrics
    optimizer: Optimizer
    scheduler: Scheduler
    training: Training


def load_model_config() -> 'TrainingConfig':
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        content = yaml.safe_load(f)

    config = TrainingConfig(
        model=Model(**content.get('model')),
        activations=Activations(**content.get('activation')),
        loss=LossFunction(**content.get('loss')),
        metrics=Metrics(content.get('train_metrics')),
        val_metrics=Metrics(content.get('val_metrics')),
        optimizer=Optimizer(**content.get('optimizer')),
        scheduler=Scheduler(**content.get('scheduler')),
        training=Training(**content.get('training'))
    )

    return config

if __name__ == '__main__':
    config = load_model_config()
    print(config.scheduler)