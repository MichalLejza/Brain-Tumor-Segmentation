import torch
import torch.nn as nn
from .blocks import DownBlock


class Encoder(nn.Module):
    """
    U-Net encoder composed of several DownBlocks. Each block returns:
      - a skip tensor (to be used later in the decoder),
      - a downsampled/encoded tensor forwarded to the next stage.
    """
    def __init__(self, in_channels: int, out_channels: list[int], activation: dict, normalization: dict, dropout: float = 0.0) -> None:
        """
        Encoder constructor.

        :param in_channels: Number of input feature channels.
        :param out_channels: Output channel sizes for consecutive encoder stages.
        :param activation: Configuration dictionary specifying the activation function
        :param normalization: Configuration dictionary specifying the normalization layer
        :param dropout: Dropout probability.
        """

        super().__init__()
        layers: list[nn.Module] = []
        prev_channels: int = in_channels
        for out_channel in out_channels:
            layers.append(
                DownBlock(in_channels=prev_channels, out_channels=out_channel, activation=activation,
                          normalization=normalization,  dropout=dropout)
            )
            prev_channels = out_channel
        self.blocks: nn.ModuleList = nn.ModuleList(layers)

    def forward(self, x: torch.Tensor) -> tuple[list, torch.Tensor]:
        """
        Forward pass through the encoder.

        :param x: Input tensor.
        :return: List of skip tensors produced by each DownBlock and tensor output from the last DownBlock.
        """

        skips: list[torch.Tensor] = []
        for block in self.blocks:
            x_skip, x = block(x)
            skips.append(x_skip)
        return skips, x

    def __repr__(self) -> str:
        """
        String representation of the encoder.
        """

        info: list[str] = [f"{self.__class__.__name__}("]
        for i, block in enumerate(self.blocks):
            info.append(f"  [{i+1}] {block}")
        info.append(")")
        return "\n".join(info)
