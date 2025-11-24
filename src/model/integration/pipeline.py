import torch
from torch import nn
from src.model.core.model import UNet
from src.model.training.losses import DiceLoss, DiceBCELoss


def build_model(config: dict) -> nn.Module:
    return UNet(
        input_channels=config["model"]["input_channels"],
        output_channels=config["model"]["output_channels"],
        encoder_channels=config["model"]["encoder_channels"],
        middle_channels=config["model"]["middle_channels"],
        decoder_channels=config["model"]["decoder_channels"],
        activation_encoder=config["activation"]["encoder"],
        activation_decoder=config["activation"]["decoder"],
        output_activation=config["activation"]["output"],
        dropout_enabled=config["dropout"]["enabled"],
        dropout=config["dropout"]["rate"],
        initializer=config["model"]["initializer"],
    )

def build_loss(config: dict) -> nn.Module:
    loss_config: dict = config.get("loss", {})
    loss_type: str = loss_config.get("type", "dice").lower()

    if loss_type == "dice":
        return DiceLoss()
    elif loss_type == "dice_bce":
        dice_weight = loss_config.get("dice_weight", 0.7)
        bce_weight = loss_config.get("bce_weight", 0.3)
        return DiceBCELoss(
            alpha=dice_weight,
            beta=bce_weight,
        )
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")


def build_optimizer(model, config: dict) -> torch.optim.Optimizer:
    optimizer_config: dict = config.get("optimizer", {})
    optimizer_type: str = optimizer_config.get("type", "adam").lower()

    lr: float = optimizer_config.get("lr", 1e-3)
    weight_decay: float = optimizer_config.get("weight_decay", 0)

    if optimizer_type == "adam":
        betas= optimizer_config.get("betas")
        return torch.optim.Adam(
            params=model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
            betas=tuple(betas)
        )
    elif optimizer_type == "sgd":
        momentum: float = optimizer_config.get("momentum", 0.9)
        return torch.optim.SGD(
            params=model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
            momentum=momentum,
            nesterov=True
        )
    else:
        raise ValueError(f"Unknown optimizer type: {optimizer_type}")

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
