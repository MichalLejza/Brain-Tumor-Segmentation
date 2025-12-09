import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 activation: dict,
                 normalization: dict,
                 dropout: float = 0.0
                 ) -> None:
        """

        :param in_channels:
        :param out_channels:
        :param activation:
        :param normalization:
        :param dropout:
        """
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.activation = activation["type"]
        self.normalization = normalization["type"]
        self.dropout = dropout

        layers: list[nn.Module] = []
        layers.append(nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=3, padding=1, bias=False))
        layers.append(self._get_normalization(normalization, out_channels))
        layers.append(self._get_activation(activation))
        layers.append(nn.Conv2d(in_channels=out_channels, out_channels=out_channels, kernel_size=3, padding=1, bias=False))
        layers.append(self._get_normalization(normalization, out_channels))
        layers.append(self._get_activation(activation))

        if dropout > 0:
            layers.append(nn.Dropout2d(p=dropout))

        self.block = nn.Sequential(*layers)

    @staticmethod
    def _get_normalization(normalization: dict, num_features: int) -> nn.Module:
        if normalization is None:
            return nn.Identity()

        normalization_type = normalization.get("type", "batch").lower()
        normalization_config = normalization.get("types", {}).get(normalization_type, {})

        if normalization_type == "batch":
            return nn.BatchNorm2d(
                num_features=num_features,
                eps=float(normalization_config.get("eps", 1e-5)),
                momentum=float(normalization_config.get("momentum", 0.1))
            )
        elif normalization_type == "instance":
            return nn.InstanceNorm2d(
                num_features=num_features,
                eps=float(normalization_config.get("eps", 1e-5)),
            )
        else:
            raise ValueError(f"Unknown normalization type: {normalization_type}")

    @staticmethod
    def _get_activation(activation: dict) -> nn.Module:
        if activation is None:
            return nn.ReLU(inplace=True)

        activation_type = activation.get("type", "relu").lower()
        activation_config = activation.get("types", {}).get(activation_type, {})

        if activation_type == "relu":
            return nn.ReLU(
                inplace=activation_config.get("inplace", True)
            )
        elif activation_type == "leaky_relu":
            return nn.LeakyReLU(
                negative_slope=float(activation_config.get("negative_slope", 0.01)),
                inplace=activation_config.get("inplace", True)
            )
        elif activation_type == "elu":
            return nn.ELU(
                alpha=float(activation_config.get("alpha", 0.01)),
                inplace=activation_config.get("inplace", True)
            )
        else:
            raise ValueError(f"Unknown activation type: {activation_type}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)

    def __repr__(self) -> str:
        indent = "  "
        main_info = f"{self.__class__.__name__}(\n"
        layers_repr = ""
        for layer in self.block:
            layers_repr += indent * 4 + repr(layer) + "\n"

        closing = "      )"

        return main_info + layers_repr + closing


class DownBlock(nn.Module):
    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 activation: dict,
                 normalization: dict,
                 dropout: float = 0.0):
        """

        :param in_channels:
        :param out_channels:
        :param activation:
        :param normalization:
        :param dropout:
        """

        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.activation = activation
        self.normalization = normalization
        self.dropout = dropout
        self.conv_block = ConvBlock(in_channels, out_channels, activation, normalization,dropout)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        skip = self.conv_block(x)
        down = self.pool(skip)
        return skip, down

    def __repr__(self) -> str:
        return (f"{self.conv_block}\n\t  MaxPool2d(\n"
                f"\t\t  kernel_size: 2, stride: 2\n\t  )")


class UpBlock(nn.Module):
    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 activation: dict,
                 normalization: dict,
                 dropout: float = 0.0):
        """

        :param in_channels:
        :param out_channels:
        :param activation:
        :param normalization:
        :param dropout:
        """

        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.activation = activation
        self.normalization = normalization
        self.dropout = dropout
        self.upconv = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.conv_block_with_skip = ConvBlock(out_channels * 2, out_channels, activation, normalization, dropout)
        self.conv_block_without_skip = ConvBlock(out_channels, out_channels, activation, normalization, dropout)

    def forward(self, x: torch.Tensor, skip: torch.Tensor=None) -> torch.Tensor:
        x = self.upconv(x)
        if skip is not None:
            diff_y = skip.size()[2] - x.size()[2]
            diff_x = skip.size()[3] - x.size()[3]
            x = nn.functional.pad(x, [diff_x // 2, diff_x - diff_x // 2,
                                      diff_y // 2, diff_y - diff_y // 2])
            x = torch.cat([skip, x], dim=1)
            return self.conv_block_with_skip(x)
        return self.conv_block_without_skip(x)

    def __repr__(self) -> str:
        return (f"ConvTranspose2d(\n"
                f"\t\tin_channels:{self.in_channels}, "
                f"out_channels: {self.out_channels}, kernel_size: 2, stride: 2\n\t  )"
                f"\n\t  {self.conv_block_with_skip}")


class MiddleBlock(nn.Module):

    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 activation: dict,
                 normalization: dict,
                 dropout: float = 0.0
                 ):
        """

        :param in_channels:
        :param out_channels:
        :param activation:
        :param normalization:
        :param dropout:
        """

        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.activation = activation
        self.normalization = normalization
        self.dropout = dropout
        self.conv_block = ConvBlock(in_channels, out_channels, activation, normalization, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv_block(x)

    def __repr__(self) -> str:
        return (f"\nMiddleBlock(\n"
                f"  [1] {self.conv_block}"
                f"\n)")
