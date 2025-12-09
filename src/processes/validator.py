import json
import os
from pathlib import Path

import torch
from torch import nn
from tqdm import tqdm

from src.config_load.model_load import TrainingConfig
from src.utils.image_utils import generate_unique_dir


class Validator:
    def __init__(self, model: nn.Module, experiment_path: str, experiment_name: str, device: str) -> None:
        self.device = torch.device(device)
        self.model = model.to(device)
        self.experiment_path = experiment_path
        self.experiment_name = experiment_name

