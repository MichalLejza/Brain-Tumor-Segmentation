import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, activation: str = 'relu', normalization: str = 'batch',
                 dropout: float = 0.0) -> None:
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

        layers: list[nn.Module] = []
        layers.append(nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=3, padding=1, bias=False))

        if normalization == 'batch':
            layers.append(nn.BatchNorm2d(out_channels))
        elif normalization == 'instance':
            layers.append(nn.InstanceNorm2d(out_channels))

        layers.append(self._get_activation(activation))
        layers.append(nn.Conv2d(in_channels=out_channels, out_channels=out_channels, kernel_size=3, padding=1, bias=False))

        if normalization == 'batch':
            layers.append(nn.BatchNorm2d(out_channels))
        elif normalization == 'instance':
            layers.append(nn.InstanceNorm2d(out_channels))
        layers.append(self._get_activation(activation))

        if dropout > 0:
            layers.append(nn.Dropout2d(p=dropout))

        self.block = nn.Sequential(*layers)

    @staticmethod
    def _get_activation(activation: str):
        if activation == 'relu':
            return nn.ReLU(inplace=True)
        elif activation == 'leaky_relu':
            return nn.LeakyReLU(negative_slope=0.1,
                                inplace=True)
        elif activation == 'elu':
            return nn.ELU(inplace=True)
        else:
            raise ValueError(f'Unknown activation {activation}')

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)

    def __repr__(self) -> str:
        return (f"ConvBlock(in_channels: {self.in_channels}, out_channels: {self.out_channels}, kernel_size: 3, "
                f"activation: {self.activation}, normalization: {self.normalization}, dropout: {self.dropout})"
                f"\n\t  ConvBlock(in_channels: {self.out_channels}, out_channels: {self.out_channels}, kernel_size: 3, "
                f"activation: {self.activation}, normalization: {self.normalization}, dropout: {self.dropout})")


class DownBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, activation: str = 'relu', normalization: str = 'batch',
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
        return f"{self.conv_block}\n\t  MaxPool2d(kernel_size: 2, stride: 2)"


class UpBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, activation: str = 'relu', normalization: str = 'batch',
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
        return (f"ConvTranspose2d(in_channels:{self.in_channels}, "
                f"out_channels: {self.out_channels}, kernel_size: 2, stride: 2)"
                f"\n\t  {self.conv_block_with_skip}")


class MiddleBlock(nn.Module):

    def __init__(self, in_channels: int, out_channels: int, activation: str = 'relu', normalization: str = 'batch',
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
        self.conv_block = ConvBlock(in_channels, out_channels, activation, normalization, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv_block(x)

    def __repr__(self) -> str:
        return (f"\nMiddleBlock(\n"
                f"  [1] {self.conv_block}"
                f"\n)")
