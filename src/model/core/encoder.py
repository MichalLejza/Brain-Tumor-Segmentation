import torch
import torch.nn as nn

from .blocks import DownBlock


class Encoder(nn.Module):
    """
    Encoder module for U-Net.

    The encoder is a sequence of DownBlock modules. Each DownBlock is expected to return:
      - a skip tensor (feature map before downsampling) to be reused in the decoder,
      - a downsampled/encoded tensor forwarded to the next stage.

    The `out_channels` list defines the channel sizes for consecutive encoder stages.
    For example, in_channels=4 and out_channels=[64, 128, 256] creates 3 DownBlocks:
      4->64, 64->128, 128->256
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: list[int],
        activation: dict,
        normalization: dict,
        dropout: dict,
    ) -> None:
        """
        Initialize the encoder stack.

        :param in_channels: Number of input channels in the first feature map.
        :param out_channels: Output channel sizes for consecutive encoder stages.
        :param activation: Activation configuration forwarded to each DownBlock.
        :param normalization: Normalization configuration forwarded to each DownBlock.
        :param dropout: Dropout configuration forwarded to each DownBlock.
        """
        super().__init__()

        layers: list[nn.Module] = []
        prev_channels: int = in_channels

        # Build a chain of DownBlocks according to the channel plan
        for out_channel in out_channels:
            layers.append(
                DownBlock(
                    in_channels=prev_channels,
                    out_channels=out_channel,
                    activation=activation,
                    normalization=normalization,
                    dropout=dropout,
                )
            )
            prev_channels = out_channel

        # Keep blocks in a ModuleList so parameters are registered properly
        self.blocks: nn.ModuleList = nn.ModuleList(layers)

    def forward(self, x: torch.Tensor) -> tuple[list[torch.Tensor], torch.Tensor]:
        """
        Forward pass through the encoder.

        :param x: Input feature map tensor of shape (B, C, H, W).
        :return: (skips, x_out) where:
                 - skips is a list of skip tensors (one per block) in encoder order,
                 - x_out is the final encoded tensor after the last DownBlock.
        """
        skips: list[torch.Tensor] = []

        for block in self.blocks:
            # Each block provides a skip feature map and a downsampled output
            x_skip: torch.Tensor
            x: torch.Tensor
            x_skip, x = block(x)
            skips.append(x_skip)

        return skips, x

    def __repr__(self) -> str:
        """
        Return a readable summary of the encoder blocks.

        :return: String representation listing all DownBlocks.
        """
        info: list[str] = [f"{self.__class__.__name__}("]
        for i, block in enumerate(self.blocks):
            info.append(f"  [{i + 1}] {block}")
        info.append(")")
        return "\n".join(info)
