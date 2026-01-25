import torch
import torch.nn as nn

from .blocks import UpBlock


class Decoder(nn.Module):
    """
    Decoder module for U-Net.

    The decoder consists of a sequence of UpBlock modules that progressively:
      - upsample the feature maps,
      - reduce the number of channels according to the provided `channels` list,
      - optionally fuse encoder features via skip connections.

    The `channels` list defines the in/out channels for consecutive decoder stages.
    For example, channels=[512, 256, 128, 64] creates 3 UpBlocks:
      512->256, 256->128, 128->64

    Skip connections are expected as a list of tensors produced by the encoder.
    They are reversed internally to align the deepest encoder features with the
    first decoder block.
    """

    def __init__(
        self,
        channels: list[int],
        activation: dict,
        normalization: dict,
        dropout: dict,
        use_skip_connections: bool = True,
    ) -> None:
        """
        Initialize the decoder stack.

        :param channels: Channel sizes for consecutive decoder stages. Each UpBlock maps
                         channels[i] -> channels[i + 1].
        :param activation: Activation configuration forwarded to each UpBlock.
        :param normalization: Normalization configuration forwarded to each UpBlock.
        :param dropout: Dropout configuration forwarded to each UpBlock.
        :param use_skip_connections: If True, pass corresponding encoder features to UpBlocks.
                                     If False, all blocks receive skip=None.
        """
        super().__init__()
        self.use_skip_connections: bool = use_skip_connections

        layers: list[nn.Module] = []

        # Build a chain of UpBlocks according to the channel plan
        for i in range(len(channels) - 1):
            layers.append(
                UpBlock(
                    in_channels=channels[i],
                    out_channels=channels[i + 1],
                    activation=activation,
                    normalization=normalization,
                    dropout=dropout,
                )
            )

        # Keep blocks in a ModuleList so parameters are registered properly
        self.blocks: nn.ModuleList = nn.ModuleList(layers)

    def forward(self, x: torch.Tensor, skips: list[torch.Tensor]) -> torch.Tensor:
        """
        Forward pass through the decoder.

        :param x: Input feature map tensor from the bottleneck (deepest encoder output).
        :param skips: List of encoder feature maps used as skip connections. The list is
                      reversed internally, so it may be provided in encoder order.
        :return: Decoded feature map after all UpBlocks.
        """
        # Reverse to match the deepest skip with the first decoder block
        skips = skips[::-1]

        for i, block in enumerate(self.blocks):
            # Use a skip connection only if enabled and available
            skip: torch.Tensor | None = skips[i] if (self.use_skip_connections and i < len(skips)) else None
            x = block(x, skip)

        return x

    def __repr__(self) -> str:
        """
        Return a readable summary of the decoder blocks.

        :return: String representation listing all UpBlocks.
        """
        info: list[str] = [f"\n{self.__class__.__name__}("]
        for i, block in enumerate(self.blocks):
            info.append(f"  [{i}] {block}")
        info.append(")")
        return "\n".join(info)
