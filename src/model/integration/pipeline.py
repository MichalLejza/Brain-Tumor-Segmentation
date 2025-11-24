import torch
from torch import nn


def build_model(config: dict) -> nn.Module:
    pass

def build_loss(config: dict) -> nn.Module:
    pass

def build_optimizer(config: dict) -> torch.optim.Optimizer:
    pass

def build_metrics(config: dict) -> nn.Module:
    pass

def build_scheduler(config: dict):
    pass

def build_data_handler(config: dict) -> tuple:
    pass


class SegmentationPipeline:
    def __init__(self, config: dict) -> None:
        pass

    def train(self):
        pass

    def test(self):
        pass

    def validate(self):
        pass

    def run_inference(self, image_path: str):
        pass

    def save_outputs(self):
        pass
