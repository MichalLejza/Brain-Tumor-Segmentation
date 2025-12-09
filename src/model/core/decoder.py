import torch
import torch.nn as nn
from .blocks import UpBlock


class Decoder(nn.Module):
    def __init__(self,
                 channels: list[int],
                 activation: dict,
                 normalization: dict,
                 dropout: float = 0.0,
                 use_skip_connections: bool = True):
        """

        :param channels:
        :param activation:
        :param normalization:
        :param dropout:
        :param use_skip_connections:
        """
        super().__init__()
        self.use_skip_connections = use_skip_connections

        layers: list[nn.Module] = []
        print()
        for i in range(len(channels) - 1):
            layers.append(
                UpBlock(
                    in_channels=channels[i],
                    out_channels=channels[i + 1],
                    activation=activation,
                    normalization=normalization,
                    dropout=dropout)
            )
        self.blocks = nn.ModuleList(layers)

    def forward(self, x: torch.Tensor, skips: list[torch.Tensor]) -> torch.Tensor:
        skips = skips[::-1]
        for i, block in enumerate(self.blocks):
            skip = skips[i] if (self.use_skip_connections and i < len(skips)) else None
            x = block(x, skip)
        return x

    def __repr__(self):
        info = [f"\n{self.__class__.__name__}("]
        for i, block in enumerate(self.blocks):
            info.append(f"  [{i}] {block}")
        info.append(")")
        return "\n".join(info)