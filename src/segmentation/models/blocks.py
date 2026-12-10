import torch
from torch import nn


def build_normalization(normalization: dict | None, feature_count: int) -> nn.Module:
    """
    Create the normalization layer described by a config section.

    :param normalization: {"type": "batch" | "instance", "types": {type: params}}; None means no normalization.
    :param feature_count: Number of channels to normalize.
    :return: BatchNorm2d, InstanceNorm2d or Identity.
    :raises ValueError: If the type is unknown.
    """
    if normalization is None:
        return nn.Identity()
    normalization_type: str = normalization.get("type", "batch").lower()
    params: dict = normalization.get("types", {}).get(normalization_type, {})
    if normalization_type == "batch":
        return nn.BatchNorm2d(feature_count, eps=float(params.get("eps", 1e-5)),
                              momentum=float(params.get("momentum", 0.1)))
    if normalization_type == "instance":
        return nn.InstanceNorm2d(feature_count, eps=float(params.get("eps", 1e-5)))
    raise ValueError(f"Unknown normalization type: {normalization_type}")


def build_activation(activation: dict | None) -> nn.Module:
    """
    Create the activation layer described by a config section.

    :param activation: {"type": "relu" | "silu" | "elu", "types": {type: params}}; None means ReLU.
    :return: The activation module.
    :raises ValueError: If the type is unknown.
    """
    if activation is None:
        return nn.ReLU(inplace=True)
    activation_type: str = activation.get("type", "relu").lower()
    params: dict = activation.get("types", {}).get(activation_type, {})
    inplace: bool = params.get("inplace", True)
    if activation_type == "relu":
        return nn.ReLU(inplace=inplace)
    if activation_type == "silu":
        return nn.SiLU(inplace=inplace)
    if activation_type == "elu":
        return nn.ELU(alpha=float(params.get("alpha", 0.01)), inplace=inplace)
    raise ValueError(f"Unknown activation type: {activation_type}")


class ConvBlock(nn.Module):
    """
    Basic U-Net block: (Conv3x3 -> Norm -> Act) x 2 -> optional Dropout2d.

    Convolutions have no bias because normalization follows them.
    """

    def __init__(self, in_channels: int, out_channels: int, activation: dict | None,
                 normalization: dict | None, dropout: dict | None) -> None:
        """
        :param in_channels: Number of input channels.
        :param out_channels: Number of output channels.
        :param activation: Activation config section (see :func:`build_activation`).
        :param normalization: Normalization config section (see :func:`build_normalization`).
        :param dropout: {"rate": float}; None or rate 0 adds no dropout layer.
        """
        super().__init__()
        self.in_channels: int = in_channels
        self.out_channels: int = out_channels
        dropout_rate: float = float((dropout or {}).get("rate", 0.0))

        layers: list[nn.Module] = [
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            build_normalization(normalization, out_channels),
            build_activation(activation),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            build_normalization(normalization, out_channels),
            build_activation(activation),
        ]
        if dropout_rate > 0:
            layers.append(nn.Dropout2d(p=dropout_rate))
        self.block: nn.Sequential = nn.Sequential(*layers)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.block(features)

    def __repr__(self) -> str:
        layer_lines: str = "".join(" " * 8 + repr(layer) + "\n" for layer in self.block)
        return f"{self.__class__.__name__}(\n{layer_lines}      )"


class DownBlock(nn.Module):
    """
    Encoder stage: a :class:`ConvBlock` followed by 2x2 max pooling. The feature map before
    pooling is returned as the skip connection for the matching decoder stage.
    """

    def __init__(self, in_channels: int, out_channels: int, activation: dict | None,
                 normalization: dict | None, dropout: dict | None) -> None:
        super().__init__()
        self.in_channels: int = in_channels
        self.out_channels: int = out_channels
        self.conv_block: ConvBlock = ConvBlock(in_channels, out_channels, activation, normalization, dropout)
        self.pool: nn.MaxPool2d = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        :return: (skip features before pooling, pooled features at half resolution)
        """
        skip: torch.Tensor = self.conv_block(features)
        return skip, self.pool(skip)

    def __repr__(self) -> str:
        return f"{self.conv_block}\n\t  MaxPool2d(\n\t\t  kernel_size: 2, stride: 2\n\t  )"


class UpBlock(nn.Module):
    """
    Decoder stage: 2x transposed-convolution upsampling, optional concatenation with the
    encoder skip connection, then a :class:`ConvBlock`.
    """

    def __init__(self, in_channels: int, out_channels: int, activation: dict | None,
                 normalization: dict | None, dropout: dict | None) -> None:
        super().__init__()
        self.in_channels: int = in_channels
        self.out_channels: int = out_channels
        self.upconv: nn.ConvTranspose2d = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.conv_block_with_skip: ConvBlock = ConvBlock(out_channels * 2, out_channels, activation,
                                                         normalization, dropout)
        # Unused when skips are on, but kept: its weights are part of the saved checkpoints.
        self.conv_block_without_skip: ConvBlock = ConvBlock(out_channels, out_channels, activation,
                                                            normalization, dropout)

    def forward(self, features: torch.Tensor, skip: torch.Tensor | None = None) -> torch.Tensor:
        """
        :param features: Decoder features of shape (B, C_in, H, W).
        :param skip: Encoder features of shape (B, C_out, H_skip, W_skip), or None.
        :return: Features of shape (B, C_out, H_skip, W_skip), or (B, C_out, 2H, 2W) without skip.
        """
        upsampled: torch.Tensor = self.upconv(features)
        if skip is None:
            return self.conv_block_without_skip(upsampled)

        # Odd encoder sizes lose a pixel when pooled; pad the upsampled map back to the skip size.
        height_difference: int = skip.shape[2] - upsampled.shape[2]
        width_difference: int = skip.shape[3] - upsampled.shape[3]
        upsampled = nn.functional.pad(upsampled, [
            width_difference // 2, width_difference - width_difference // 2,
            height_difference // 2, height_difference - height_difference // 2,
        ])
        return self.conv_block_with_skip(torch.cat([skip, upsampled], dim=1))

    def __repr__(self) -> str:
        return (f"ConvTranspose2d(\n\t\tin_channels:{self.in_channels}, "
                f"out_channels: {self.out_channels}, kernel_size: 2, stride: 2\n\t  )"
                f"\n\t  {self.conv_block_with_skip}")


class MiddleBlock(nn.Module):
    """
    Bottleneck between encoder and decoder: a :class:`ConvBlock` at the lowest resolution.
    """

    def __init__(self, in_channels: int, out_channels: int, activation: dict | None,
                 normalization: dict | None, dropout: dict | None) -> None:
        super().__init__()
        self.in_channels: int = in_channels
        self.out_channels: int = out_channels
        self.conv_block: ConvBlock = ConvBlock(in_channels, out_channels, activation, normalization, dropout)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.conv_block(features)

    def __repr__(self) -> str:
        return f"\nMiddleBlock(\n  [1] {self.conv_block}\n)"
