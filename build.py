from src.model.core.model import UNet
from src.config_load.model_load import *
import torch.nn as nn


def build_model(model_config: ModelConfig, activation_config: ActivationConfig) -> nn.Module:
    """

    :param model_config:
    :param activation_config:
    :return:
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
        dropout=model_config.dropout["rate"],
        initializer=model_config.initializer
    )


if __name__ == '__main__':
    model_config = load_model_config_file()
    model = build_model(model_config.model, model_config.activations)
    print(model)