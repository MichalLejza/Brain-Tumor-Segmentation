import torch
from torch import nn

from segmentation.models.unet.conv_blocks import DownBlock


class Encoder(nn.Module):
    """
    U-Net encoder: a chain of :class:`DownBlock` stages.

    `out_channels` lists the width of each stage, e.g. in_channels=4 and
    out_channels=[64, 128, 256] builds 4->64, 64->128, 128->256.
    """

    def __init__(self, in_channels: int, out_channels: list[int], activation: dict | None,
                 normalization: dict | None, dropout: dict | None) -> None:
        super().__init__()
        input_widths: list[int] = [in_channels] + out_channels[:-1]
        self.blocks: nn.ModuleList = nn.ModuleList(
            DownBlock(input_width, output_width, activation, normalization, dropout)
            for input_width, output_width in zip(input_widths, out_channels)
        )

    def forward(self, features: torch.Tensor) -> tuple[list[torch.Tensor], torch.Tensor]:
        """
        :return: (skip features of every stage in encoder order, output of the last stage)
        """
        skips: list[torch.Tensor] = []
        for block in self.blocks:
            skip, features = block(features)
            skips.append(skip)
        return skips, features

    def __repr__(self) -> str:
        stage_lines: list[str] = [f"  [{index + 1}] {block}" for index, block in enumerate(self.blocks)]
        return "\n".join([f"{self.__class__.__name__}(", *stage_lines, ")"])
