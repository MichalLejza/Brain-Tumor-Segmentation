import torch
from torch import nn

from segmentation.models.unet.conv_blocks import UpBlock


class Decoder(nn.Module):
    """
    U-Net decoder: a chain of :class:`UpBlock` stages.

    `channels` is the full width plan starting at the bottleneck, e.g. [512, 256, 128, 64]
    builds 512->256, 256->128, 128->64.
    """

    def __init__(self, channels: list[int], activation: dict | None, normalization: dict | None,
                 dropout: dict | None, use_skip_connections: bool = True) -> None:
        """
        :param channels: Widths from the bottleneck output down to the last decoder stage.
        :param activation: Activation config section forwarded to every stage.
        :param normalization: Normalization config section forwarded to every stage.
        :param dropout: Dropout config section forwarded to every stage.
        :param use_skip_connections: If False, every stage receives skip=None.
        """
        super().__init__()
        self.use_skip_connections: bool = use_skip_connections
        self.blocks: nn.ModuleList = nn.ModuleList(
            UpBlock(input_width, output_width, activation, normalization, dropout)
            for input_width, output_width in zip(channels[:-1], channels[1:])
        )

    def forward(self, features: torch.Tensor, skips: list[torch.Tensor]) -> torch.Tensor:
        """
        :param features: Bottleneck output.
        :param skips: Encoder skip features in encoder order (shallowest first).
        :return: Output of the last decoder stage.
        """
        deepest_first: list[torch.Tensor] = skips[::-1]
        for stage_index, block in enumerate(self.blocks):
            use_skip: bool = self.use_skip_connections and stage_index < len(deepest_first)
            features = block(features, deepest_first[stage_index] if use_skip else None)
        return features

    def __repr__(self) -> str:
        stage_lines: list[str] = [f"  [{index}] {block}" for index, block in enumerate(self.blocks)]
        return "\n".join([f"\n{self.__class__.__name__}(", *stage_lines, ")"])
