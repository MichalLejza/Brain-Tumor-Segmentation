import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """
    Basic Convolutional Block in U-Net. One block consists of:

    - Two consecutive 3x3 convolution layers,
    - Optional normalization after each convolution,
    - Non-linear activation after each normalization,
    - Optional spatial dropout at the end of the block.

    (Conv -> Norm -> Act) -> (Conv -> Norm -> Act) -> [Dropout]
    """
    def __init__(self, in_channels: int, out_channels: int, activation: dict, normalization: dict, dropout: float = 0.0) -> None:
        """
        Conv block constructor.

        :param in_channels: Number of input feature channels.
        :param out_channels: Number of output feature channels produced by the block.
        :param activation: Configuration dictionary specifying the activation function.
        :param normalization: Configuration dictionary specifying the normalization layer.
        :param dropout: Dropout probability
        """

        super().__init__()
        self.in_channels: int = in_channels
        self.out_channels: int = out_channels
        self.activation: str = activation["type"]
        self.normalization: str = normalization["type"]
        self.dropout: float = dropout

        layers: list[nn.Module] = []

        # First convolutional layer
        layers.append(nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=3, padding=1, bias=False))
        layers.append(self._get_normalization(normalization, out_channels))
        layers.append(self._get_activation(activation))

        # Second convolutional layer
        layers.append(nn.Conv2d(in_channels=out_channels, out_channels=out_channels, kernel_size=3, padding=1, bias=False))
        layers.append(self._get_normalization(normalization, out_channels))
        layers.append(self._get_activation(activation))

        if dropout > 0:
            layers.append(nn.Dropout2d(p=dropout))

        self.block = nn.Sequential(*layers)

    @staticmethod
    def _get_normalization(normalization: dict, num_features: int) -> nn.Module:
        """
        Create a normalization layer based on configuration.

        :param normalization: Normalization configuration dictionary.
        :param num_features: Number of feature channels to normalize.
        :return: Normalization layer
        """

        if normalization is None:
            return nn.Identity()

        normalization_type: str = normalization.get("type", "batch").lower()
        normalization_config: dict = normalization.get("types", {}).get(normalization_type, {})

        if normalization_type == "batch":
            return nn.BatchNorm2d(num_features=num_features, eps=float(normalization_config.get("eps", 1e-5)),
                                  momentum=float(normalization_config.get("momentum", 0.1)))
        elif normalization_type == "instance":
            return nn.InstanceNorm2d(num_features=num_features, eps=float(normalization_config.get("eps", 1e-5)))
        else:
            raise ValueError(f"[ERROR] - Unknown normalization type: {normalization_type}")

    @staticmethod
    def _get_activation(activation: dict) -> nn.Module:
        """
        Create an activation function based on configuration.

        :param activation: Activation configuration dictionary.
        :return: Activation Layer
        """

        if activation is None:
            return nn.ReLU(inplace=True)

        activation_type: str = activation.get("type", "relu").lower()
        activation_config: dict = activation.get("types", {}).get(activation_type, {})

        if activation_type == "relu":
            return nn.ReLU(inplace=activation_config.get("inplace", True))
        elif activation_type == "selu":
            return nn.SELU(inplace=activation_config.get("inplace", True))
        elif activation_type == "elu":
            return nn.ELU(alpha=float(activation_config.get("alpha", 0.01)), inplace=activation_config.get("inplace", True))
        else:
            raise ValueError(f"[ERROR] - Unknown activation type: {activation_type}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the convolutional block.

        :param x: Input tensor of shape (B, C_in, H, W).
        :return: Output tensor of shape (B, C_out, H, W).
        """

        return self.block(x)

    def __repr__(self) -> str:
        """
        String representation of ConvBlock Class
        """

        indent = "  "
        main_info = f"{self.__class__.__name__}(\n"
        layers_repr = ""
        for layer in self.block:
            layers_repr += indent * 4 + repr(layer) + "\n"
        closing = "      )"
        return main_info + layers_repr + closing



class DownBlock(nn.Module):
    """
    Downsampling block used in encoder. This block performs two main operations:
        1. Feature extraction using a convolutional block.
        2. Spatial downsampling using max pooling.

    The output before pooling is returned as a skip connection, which is later
    concatenated with the corresponding upsampling block in the decoder.
    """
    def __init__(self,in_channels: int, out_channels: int, activation: dict, normalization: dict, dropout: float = 0.0) -> None:
        """
        DownBlock constructor

        :param in_channels: Number of input feature channels.
        :param out_channels: Number of output feature channels.
        :param activation: Configuration dictionary specifying the activation function.
        :param normalization: Configuration dictionary specifying the normalization layer.
        :param dropout: Dropout probability.
        """

        super().__init__()
        self.in_channels: int = in_channels
        self.out_channels: int = out_channels
        self.activation: dict = activation
        self.normalization: dict = normalization
        self.dropout: float = dropout
        self.conv_block: ConvBlock = ConvBlock(in_channels, out_channels, activation, normalization,dropout)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass of the downsampling block.

        :param x: Input tensor of shape (B, C_in, H, W)
        :return: tuple(Feature map after ConvBlock, Downsampled feature map after max pooling)
        """
        skip: torch.Tensor = self.conv_block(x)
        down: torch.Tensor = self.pool(skip)
        return skip, down

    def __repr__(self) -> str:
        """
        String representation of DownBlock Class
        """
        return (f"{self.conv_block}\n\t  MaxPool2d(\n"
                f"\t\t  kernel_size: 2, stride: 2\n\t  )")



class UpBlock(nn.Module):
    """
    Upsampling block used in decoder. This block performs:
        1. Upsampling via transposed convolution (ConvTranspose2d).
        2. Optional fusion with a skip connection from the encoder (concatenation).
        3. Feature refinement via a convolutional block (ConvBlock).
    """
    def __init__(self, in_channels: int, out_channels: int, activation: dict, normalization: dict, dropout: float = 0.0) -> None:
        """
        UpBlock constructor

        :param in_channels: Number of input feature channels coming from the previous decoder level.
        :param out_channels: Number of output feature channels after upsampling and refinement.
        :param activation: Configuration dictionary specifying the activation function
        :param normalization: Configuration dictionary specifying the normalization layer
        :param dropout: Dropout probability.
        """

        super().__init__()
        self.in_channels: int = in_channels
        self.out_channels: int = out_channels
        self.activation: dict = activation
        self.normalization: dict = normalization
        self.dropout: float = dropout
        self.upconv = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.conv_block_with_skip: ConvBlock = ConvBlock(out_channels * 2, out_channels, activation, normalization, dropout)
        self.conv_block_without_skip: ConvBlock = ConvBlock(out_channels, out_channels, activation, normalization, dropout)

    def forward(self, x: torch.Tensor, skip: torch.Tensor=None) -> torch.Tensor:
        """
        Forward pass of the upsampling block.

        :param x: Input decoder tensor of shape (B, C_in, H, W)
        :param skip: Skip connection tensor from the encoder of shape (B, C_out, H_skip, W_skip)
        :return: Output tensor of shape (B, C_out, H_out, W_out)
        """

        x: torch.Tensor = self.upconv(x)
        if skip is not None:
            diff_y: int = skip.size()[2] - x.size()[2]
            diff_x: int = skip.size()[3] - x.size()[3]
            x: torch.Tensor = nn.functional.pad(x, [diff_x // 2, diff_x - diff_x // 2, diff_y // 2, diff_y - diff_y // 2])
            x: torch.Tensor = torch.cat([skip, x], dim=1)
            return self.conv_block_with_skip(x)
        return self.conv_block_without_skip(x)

    def __repr__(self) -> str:
        """
        String representation of UpBlock Class
        """
        return (f"ConvTranspose2d(\n"
                f"\t\tin_channels:{self.in_channels}, "
                f"out_channels: {self.out_channels}, kernel_size: 2, stride: 2\n\t  )"
                f"\n\t  {self.conv_block_with_skip}")



class MiddleBlock(nn.Module):
    """
    Bottleneck block sits between the encoder and the decoder. It typically
    operates at the lowest spatial resolution and highest semantic level,
    refining features before upsampling begins.

    In this implementation, the block is a wrapper around `ConvBlock`,
    allowing consistent module organization and readable model summaries.
    """
    def __init__(self, in_channels: int, out_channels: int, activation: dict, normalization: dict, dropout: float = 0.0) -> None:
        """
        MiddleBlock constructor

        :param in_channels: Number of input feature channels.
        :param out_channels: Number of output feature channels
        :param activation: Configuration dictionary specifying the activation function
        :param normalization: Configuration dictionary specifying the normalization layer
        :param dropout: Dropout probability.
        """

        super().__init__()
        self.in_channels: int = in_channels
        self.out_channels: int = out_channels
        self.activation: dict = activation
        self.normalization: dict = normalization
        self.dropout: float = dropout
        self.conv_block: ConvBlock = ConvBlock(in_channels, out_channels, activation, normalization, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the middle block.

        :param x: Input tensor of shape (B, C_in, H, W).
        :return: Output tensor of shape (B, C_out, H, W).
        """
        return self.conv_block(x)

    def __repr__(self) -> str:
        """
        String representation of MiddleBlock Class
        """
        return f"\nMiddleBlock(\n  [1] {self.conv_block}\n)"
