import torch
from torch import nn

from segmentation.models.unet.conv_blocks import MiddleBlock
from segmentation.models.unet.decoder import Decoder
from segmentation.models.unet.encoder import Encoder
from segmentation.models.unet.weight_init import initialize_weights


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
