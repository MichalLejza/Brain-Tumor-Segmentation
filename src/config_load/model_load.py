import os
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
    middle_channel: int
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
    pass

@dataclass
class Metrics:
    metrics: list[str]

@dataclass
class Optimizer:
    optimizer: str
    lr: float
    weight_decay: float
    betas: list[float]
    momentum: float

@dataclass
class Training:
    epochs: int
    mixed_precision: bool
    device: str

@dataclass
class TrainingConfig:
    model: Model
    activations: Activations
    loss: LossFunction
    metrics: Metrics
    optimizer: Optimizer
    training: Training


def load_model_config() -> 'TrainingConfig':
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        content = yaml.safe_load(f)

    config = TrainingConfig(

    )

    return config