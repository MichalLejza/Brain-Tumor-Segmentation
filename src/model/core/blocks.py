import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 activation: str = 'relu',
                 normalization: str = 'batch',
                 dropout: float = 0.0,):
        super().__init__()

        layers: list[nn.Module] = []

        layers.append(nn.Conv2d(in_channels=in_channels,
                                out_channels=out_channels,
                                kernel_size=3,
                                padding=1,
                                bias=False))
        if normalization == 'batch':
            layers.append(nn.BatchNorm2d(out_channels))
        elif normalization == 'instance':
            layers.append(nn.InstanceNorm2d(out_channels))

        layers.append(self._get_activation(activation))

        layers.append(nn.Conv2d(in_channels=out_channels,
                                out_channels=out_channels,
                                kernel_size=3,
                                padding=1,
                                bias=False))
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
            return nn.LeakyReLU(negative_slope=0.1, inplace=True)
        elif activation == 'elu':
            return nn.ELU(inplace=True)
        else:
            raise ValueError(f'Unknown activation {activation}')

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)

    def __repr__(self):
        info = f"{self.__class__.__name__}("
        i: int = 1
        for layer in self.block:
            if isinstance(layer, nn.Conv2d):
                info += f"\n\t{i}: Conv2d({layer.in_channels} -> {layer.out_channels}, k={layer.kernel_size}, s={layer.stride}, p={layer.padding}) -> "
                i += 1
            if isinstance(layer, (nn.ReLU, nn.LeakyReLU, nn.ELU)):
                info += f"Activation({layer.__class__.__name__})"
            if isinstance(layer, (nn.BatchNorm2d, nn.InstanceNorm2d)):
                info += f"Norm({layer.__class__.__name__}) -> "
            if isinstance(layer, nn.Dropout2d):
                info += f' -> Dropout(p={layer.p})'
        info += "\n\t)"
        return info


class DownBlock(nn.Module):
    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 activation: str = 'relu',
                 normalization: str = 'batch',
                 dropout: float = 0.0):
        super().__init__()
        self.conv_block = ConvBlock(in_channels, out_channels, activation, normalization, dropout)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        skip = self.conv_block(x)
        down = self.pool(skip)
        return skip, down

    def __repr__(self):
        return f"{self.__class__.__name__}(\nconv={self.conv_block}\npool=MaxPool2d(2,2)\n)"


class UpBlock(nn.Module):
    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 activation: str = 'relu',
                 normalization: str = 'batch',
                 dropout: float = 0.0):
        super().__init__()
        self.upconv = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.conv_block_with_skip = ConvBlock(out_channels * 2, out_channels, activation, normalization, dropout)
        self.conv_block_without_skip = ConvBlock(out_channels, out_channels, activation, normalization, dropout)

    def forward(self, x: torch.Tensor, skip: torch.Tensor=None) -> torch.Tensor:
        x = self.upconv(x)
        if skip is not None:
            diff_y = skip.size()[2] - x.size()[2]
            diff_x = skip.size()[3] - x.size()[3]
            x = nn.functional.pad(x, [diff_x // 2, diff_x - diff_x // 2, diff_y // 2, diff_y - diff_y // 2])
            x = torch.cat([skip, x], dim=1)
            return self.conv_block_with_skip(x)
        return self.conv_block_without_skip(x)

    def __repr__(self):
        info = f"{self.__class__.__name__}(\n"
        info += f'upconv=ConvTranspose2d({self.upconv.in_channels} -> {self.upconv.out_channels}, k={self.upconv.kernel_size}, s={self.upconv.stride}, p={self.upconv.padding})\n'
        info += f'conv={self.conv_block_with_skip}\n'
        info += ')'
        return info


class MiddleBlock(nn.Module):
    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 activation: str = 'relu',
                 normalization: str = 'batch',
                 dropout: float = 0.0):
        super().__init__()
        self.conv_block = ConvBlock(in_channels,
                                    out_channels,
                                    activation,
                                    normalization,
                                    dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv_block(x)

    def __repr__(self):
        info = f"{self.__class__.__name__}(\n"
        info += f'conv={self.conv_block}\n'
        info += ')'
        return info
