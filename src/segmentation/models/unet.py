from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import nn

from segmentation.models.blocks import MiddleBlock
from segmentation.models.decoder import Decoder
from segmentation.models.encoder import Encoder

if TYPE_CHECKING:
    from segmentation.config import ActivationConfig, ModelConfig


def initialize_layer(layer: nn.Module, init_type: str, params: dict) -> None:
    """
    Initialize one layer in place.

    Convolutions get the chosen scheme ("he"/"kaiming", "xavier", "orthogonal", "normal";
    unknown names fall back to He) and a zero bias. Normalization layers get weight 1, bias 0.

    :param layer: Any module; layers other than convolutions and norms are left untouched.
    :param init_type: Name of the convolution initialization scheme.
    :param params: Scheme parameters (``gain`` for xavier/orthogonal, ``mean``/``std`` for normal).
    """
    if isinstance(layer, (nn.Conv2d, nn.ConvTranspose2d)):
        if init_type == "xavier":
            nn.init.xavier_normal_(layer.weight, gain=float(params.get("gain", 1.0)))
        elif init_type == "orthogonal":
            nn.init.orthogonal_(layer.weight, gain=float(params.get("gain", 1.0)))
        elif init_type == "normal":
            nn.init.normal_(layer.weight, mean=float(params.get("mean", 0.0)), std=float(params.get("std", 0.02)))
        else:
            nn.init.kaiming_normal_(layer.weight, mode="fan_out", nonlinearity="relu")
        if layer.bias is not None:
            nn.init.zeros_(layer.bias)
    elif isinstance(layer, (nn.BatchNorm2d, nn.InstanceNorm2d)):
        if layer.weight is not None:
            nn.init.ones_(layer.weight)
        if layer.bias is not None:
            nn.init.zeros_(layer.bias)


def initialize_weights(model: nn.Module, initializer: dict | str | None) -> None:
    """
    Initialize all layers of a model from the ``model.initializer`` config section.

    :param model: Model to initialize in place.
    :param initializer: {"type": name, "types": {name: params}}, a bare scheme name, or None.
                        None, "none" and "no_init" keep PyTorch's default initialization.
    """
    if initializer is None:
        return
    if isinstance(initializer, str):
        initializer = {"type": initializer}
    init_type: str = str(initializer.get("type", "he")).lower()
    params: dict = (initializer.get("types") or {}).get(init_type) or {}
    if init_type in ("none", "no_init"):
        return
    model.apply(lambda layer: initialize_layer(layer, init_type, params))


class UNet(nn.Module):
    """
    U-Net for 2D semantic segmentation: encoder, bottleneck, decoder with skip connections,
    and a final 1x1 convolution. Outputs raw logits of shape (B, output_channels, H, W).
    """

    def __init__(
        self,
        *,
        input_channels: int,
        output_channels: int,
        encoder_channels: list[int],
        middle_channels: int,
        decoder_channels: list[int],
        activation_encoder: dict | None,
        activation_decoder: dict | None,
        normalization: dict | None,
        dropout: dict | None,
        use_skip_connections: bool = True,
        initializer: dict | str | None,
    ) -> None:
        """
        :param input_channels: Input channels (4 MRI modalities).
        :param output_channels: Number of classes.
        :param encoder_channels: Width of each encoder stage.
        :param middle_channels: Width of the bottleneck.
        :param decoder_channels: Width of each decoder stage (the bottleneck is prepended).
        :param activation_encoder: Activation config for the encoder.
        :param activation_decoder: Activation config for the bottleneck and decoder.
        :param normalization: Normalization config for all blocks.
        :param dropout: Dropout config for all blocks.
        :param use_skip_connections: Whether decoder stages receive encoder skips.
        :param initializer: Weight initialization config (see :func:`initialize_weights`).
        """
        super().__init__()
        self.encoder: Encoder = Encoder(input_channels, encoder_channels, activation_encoder, normalization, dropout)
        self.middle: MiddleBlock = MiddleBlock(encoder_channels[-1], middle_channels, activation_decoder,
                                               normalization, dropout)
        self.decoder: Decoder = Decoder([middle_channels, *decoder_channels], activation_decoder, normalization,
                                        dropout, use_skip_connections)
        self.final_conv: nn.Conv2d = nn.Conv2d(decoder_channels[-1], output_channels, kernel_size=1)
        initialize_weights(self, initializer)

    @classmethod
    def load_from_path(cls, model_config: ModelConfig, activation_config: ActivationConfig,
                       weights_path: str | None = None) -> UNet:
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

        model: UNet = cls(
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
        state_dict: dict[str, torch.Tensor] = torch.load(weights_path, map_location=torch.device("cpu"))
        model.load_state_dict(state_dict)
        print(f"[INFO]: Loaded weights from {weights_path}")
        return model

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """
        :param images: Input of shape (B, input_channels, H, W); any H and W work.
        :return: Logits of shape (B, output_channels, H, W).
        """
        skips, encoded = self.encoder(images)
        decoded: torch.Tensor = self.decoder(self.middle(encoded), skips)
        return self.final_conv(decoded)

    def __repr__(self) -> str:
        parameter_count: int = sum(parameter.numel() for parameter in self.parameters())
        trainable_count: int = sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)
        size_megabytes: float = parameter_count * 4 / 1024 ** 2  # float32 = 4 bytes per parameter
        return "\n".join([
            f"Model: {self.__class__.__name__}",
            f"Total parameters: {parameter_count:,}",
            f"Trainable parameters: {trainable_count:,}",
            f"Estimated model size: {size_megabytes:.2f} MB (float32)",
            "\nModel architecture:",
            f"{self.encoder}",
            f"{self.middle}",
            f"{self.decoder}",
        ])
