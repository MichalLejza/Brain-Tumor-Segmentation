import torch
import torch.nn as nn
from .blocks import DownBlock


class Encoder(nn.Module):
    def __init__(self,
                 in_channels: int,
                 out_channels: list[int],
                 activation: str = 'relu',
                 normalization: str = 'batch',
                 dropout: float = 0.0,):
        """

        :param in_channels:
        :param out_channels:
        :param activation:
        :param normalization:
        :param dropout:
        """

        super().__init__()

        layers = []
        prev_channels = in_channels
        for out_channel in out_channels:
            layers.append(
                DownBlock(
                    in_channels=prev_channels,
                    out_channels=out_channel,
                    activation=activation,
                    normalization=normalization,
                    dropout=dropout
                )
            )
            prev_channels = out_channel
        self.blocks = nn.ModuleList(layers)

    def forward(self, x: torch.Tensor) -> tuple[list, torch.Tensor]:
        skips = []
        for block in self.blocks:
            x_skip, x = block(x)
            skips.append(x_skip)
        return skips, x

    def __repr__(self):
        info = f'{self.__class__.__name__}(\n'
        for i, block in enumerate(self.blocks):
            info += f'{i + 1}: '
            info += f'{block}\n'
        return info
