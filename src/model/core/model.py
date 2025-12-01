import torch
import torch.nn as nn

from .blocks import MiddleBlock
from .encoder import Encoder
from .decoder import Decoder


class UNet(nn.Module):
    def __init__(self, *,
                 input_channels: int,
                 output_channels: int,
                 encoder_channels: list[int],
                 middle_channels: int,
                 decoder_channels: list[int],
                 activation_encoder: str = 'relu',
                 activation_decoder: str = 'relu',
                 normalization: str = 'batch',
                 dropout_enabled: bool = False,
                 dropout: float = 0.0,
                 use_skip_connections: bool = True,
                 initializer: str = 'he',
                 ) -> None:
        """
        Initializes the U-Net architecture.
        The constructor builds three main parts:

        - Encoder: progressively downsamples the input while extracting feature hierarchies.

        - Middle block: bottleneck responsible for capturing global context.

        - Decoder: progressively upsamples features and reconstructs the segmentation map.

        After constructing the architecture, the method initializes weights and defines the final
        1×1 convolution responsible for producing the model's output.

        :param input_channels: Number of channels in the input image - 4 for 4 modalities
        :param output_channels: Number of output channels (5 for multiclass, 2 for binary)
        :param encoder_channels: Channel sizes for each encoder stage
        :param middle_channels: Number of channels in the bottleneck (middle) block
        :param decoder_channels: Channel sizes for each decoder stage
        :param activation_encoder: Activation function used in encoder blocks (relu, elu etc.)
        :param activation_decoder: Activation function used in decoder blocks (relu, elu etc.)
        :param normalization: Type of normalization applied in convolutional layers
        :param dropout_enabled: Whether dropout should be enabled in decoder and encoder
        :param dropout: Dropout rate, applied only if dropout_enabled is true
        :param use_skip_connections: Whether to use skip connections between encoder and decoder
        :param initializer: Weight initialization strategy for convolutional layers
        """

        super().__init__()
        self.encoder = Encoder(
            in_channels=input_channels,
            out_channels=encoder_channels,
            activation=activation_encoder,
            normalization=normalization,
            dropout=(dropout if dropout_enabled else 0.0),
        )

        self.middle = MiddleBlock(
            in_channels=encoder_channels[-1],
            out_channels=middle_channels,
            activation=activation_decoder,
            normalization=normalization,
            dropout=(dropout if dropout_enabled else 0.0),
        )

        decoder_channels_full: list[int] = [middle_channels] + list(decoder_channels)
        self.decoder = Decoder(
            channels=decoder_channels_full,
            activation=activation_decoder,
            normalization=normalization,
            dropout=(dropout if dropout_enabled else 0.0),
            use_skip_connections=use_skip_connections,
        )

        self.final_conv = nn.Conv2d(decoder_channels[-1], output_channels, kernel_size=1)
        self._init_weights(initializer)


    @classmethod
    def load_from_path(cls, config: dict, weights_path: str = None) -> 'UNet':
        """
        Creates a U-Net instance from a config file and loads weights
        from the specified file path. Raises ValueError if weights_path is not provided

        :param config: content of 'model' section of model_config.yaml file
        :param weights_path: Path to a file containing the serialized model weights.
        :return: U-Net model with pretrained weights
        """
        model = cls(
            input_channels=config.get('input_channels', 4),
            output_channels=config.get('output_channels', 5),
            encoder_channels=config.get('encoder_channels', [64, 128, 256, 512]),
            middle_channels=config.get('middle_channels', 1024),
            decoder_channels=config.get('decoder_channels', [512, 256, 128, 64]),
            activation_encoder=config.get('activation').get('encoder', 'relu'),
            activation_decoder=config.get('activation').get('decoder', 'relu'),
            normalization=config.get('normalization', 'batch'),
            dropout_enabled=config.get('dropout').get('enabled', False),
            dropout=config.get('dropout').get('rate', 0.0),
            use_skip_connections=bool(config.get('use_skip_connections', True)),
            initializer=config.get('initializer', 'he'),
        )

        if weights_path:
            state_dict = torch.load(weights_path, map_location=torch.device('cpu'))
            model.load_state_dict(state_dict)
            print(f"[INFO]: Loaded weights from {weights_path}")
        else:
            raise ValueError(f"[WARNING]: No weights found in {weights_path}")
        return model


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Performs a forward pass through the U-Net model.

        - The encoder returns the encoded tensor and a list of feature maps used for skip connections.

        - The middle block transforms the deepest features.

        - The decoder upsamples the features and merges them with encoder skip maps.

        - The final 1×1 convolution produces class logits for each spatial location.

        :param x: PyTorch tensor of dimensions size = 4 and shape (B, C, H, W)
        :return: Output Pytorch tensor of dimensions size = 4 and shape (B, output_channels, H, W)
        """
        skips, x = self.encoder(x)
        x = self.middle(x)
        x = self.decoder(x, skips)
        x = self.final_conv(x)
        return x


    def _init_weights(self, initializer: str) -> None:
        """
        Initializes the weights of convolutional layers and normalization layers according to
        the selected strategy.

        :param initializer: Name of the initialization method
        :return: None
        """
        def _init(m: nn.Module):
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                if initializer in ('he', 'kaiming'):
                    nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                elif initializer == 'xavier':
                    nn.init.xavier_normal_(m.weight)
                elif initializer == 'normal':
                    nn.init.normal_(m.weight, mean=0, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

            elif isinstance(m, (nn.BatchNorm2d, nn.InstanceNorm2d)):
                if hasattr(m, 'weight') and m.weight is not None:
                    nn.init.ones_(m.weight)
                if hasattr(m, 'bias') and m.bias is not None:
                    nn.init.zeros_(m.bias)

        if initializer is None or initializer == 'none':
            return
        self.apply(_init)


    def __repr__(self) -> str:
        """

        :return:
        """
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)

        total_memory_mb = (total_params * 4) / 1024**2
        info = [
            f"Model: {self.__class__.__name__}",
            f"Total parameters: {total_params:,}",
            f"Trainable parameters: {trainable_params:,}",
            f"Estimated model size: {total_memory_mb:.2f} MB (float32)",
            f"\nModel architecture:",
            f"{self.encoder}",
            f"{self.middle}",
            f"{self.decoder}",
        ]
        return "\n".join(info)
