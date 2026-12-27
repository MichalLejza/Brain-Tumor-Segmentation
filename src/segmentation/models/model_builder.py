import torch
from torch import nn

from segmentation.config import ActivationConfig, ModelConfig
from segmentation.models.unet import UNet


def build_model(model_config: ModelConfig, activation_config: ActivationConfig) -> nn.Module:
    """
    Build a U-Net model instance from configuration objects.

    The function maps configuration fields onto the UNet constructor, including:
      - channel definitions (input/output/encoder/middle/decoder)
      - activation settings for encoder and decoder parts
      - normalization and dropout configuration
      - weight initialization strategy

    :param model_config: Model configuration object (channels, normalization, dropout, initializer, etc.).
    :param activation_config: Activation configuration object for encoder and decoder.
    :return: Initialized nn.Module (UNet).
    """
    return UNet(
        input_channels=model_config.input_channels,
        output_channels=model_config.output_classes,
        encoder_channels=model_config.encoder_channels,
        middle_channels=model_config.middle_channels,
        decoder_channels=model_config.decoder_channels,
        activation_encoder=activation_config.encoder,
        activation_decoder=activation_config.decoder,
        normalization=model_config.normalization,
        dropout=model_config.dropout,
        initializer=model_config.initializer,
    )


def load_model(model_config: ModelConfig, activation_config: ActivationConfig, weights_path: str) -> nn.Module:
    """
    Build a U-Net from config and load a saved state_dict (mapped to CPU).

    :param model_config: Model section of the config.
    :param activation_config: Activation section of the config.
    :param weights_path: Path to a saved state_dict.
    :return: Model with the weights loaded.
    :raises ValueError: If `weights_path` is empty or None.
    """
    if not weights_path:
        raise ValueError("weights_path must point to a saved state_dict, got None/empty.")

    model: nn.Module = build_model(model_config, activation_config)
    state_dict: dict[str, torch.Tensor] = torch.load(weights_path, map_location=torch.device("cpu"))
    model.load_state_dict(state_dict)
    print(f"[INFO]: Loaded weights from {weights_path}")
    return model
