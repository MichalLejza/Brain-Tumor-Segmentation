import torch
import torch.nn as nn

from .blocks import MiddleBlock
from .encoder import Encoder
from .decoder import Decoder
from ...config_load.model_load import ModelConfig, ActivationConfig


class UNet(nn.Module):
    def __init__(self, *,
                 input_channels: int,
                 output_channels: int,
                 encoder_channels: list[int],
                 middle_channels: int,
                 decoder_channels: list[int],
                 activation_encoder: dict,
                 activation_decoder: dict,
                 normalization: dict,
                 dropout: float = 0.0,
                 use_skip_connections: bool = True,
                 initializer: dict,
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
            dropout=dropout,
        )

        self.middle = MiddleBlock(
            in_channels=encoder_channels[-1],
            out_channels=middle_channels,
            activation=activation_decoder,
            normalization=normalization,
            dropout=dropout,
        )

        decoder_channels_full: list[int] = [middle_channels] + list(decoder_channels)
        self.decoder = Decoder(
            channels=decoder_channels_full,
            activation=activation_decoder,
            normalization=normalization,
            dropout=dropout,
            use_skip_connections=use_skip_connections,
        )

        self.final_conv = nn.Conv2d(decoder_channels[-1], output_channels, kernel_size=1)
        self._init_weights(initializer)


    @classmethod
    def load_from_path(cls, model_config: ModelConfig, activation_config: ActivationConfig, weights_path: str = None) -> 'UNet':
        """
        Creates a U-Net instance from a config file and loads weights
        from the specified file path. Raises ValueError if weights_path is not provided

        :param activation_config:
        :param model_config:
        :param weights_path: Path to a file containing the serialized model weights.
        :return: U-Net model with pretrained weights
        """
        model = cls(
            input_channels=model_config.input_channels,
            output_channels=model_config.output_classes,
            encoder_channels=model_config.encoder_channels,
            middle_channels=model_config.middle_channels,
            decoder_channels=model_config.decoder_channels,
            activation_encoder=activation_config.encoder,
            activation_decoder=activation_config.decoder,
            normalization=model_config.normalization,
            dropout=model_config.dropout["rate"],
            initializer=model_config.initializer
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


    def _init_weights(self, initializer: dict) -> None:
        """
        Initializes the weights of convolutional layers and normalization layers according to
        the selected strategy.

        :param initializer: Name of the initialization method
        :return: None
        """
        # Handle empty / disabled initializer
        if initializer is None:
            return

        # Backwards compatibility: if someone passed a string instead of a dict
        if isinstance(initializer, str):
            init_type = initializer.lower()
            init_cfg = {}
        else:
            init_type = str(initializer.get("type", "he")).lower()
            all_types = initializer.get("types", {}) or {}
            init_cfg = all_types.get(init_type, {}) or {}

        if init_type in ("none", "no_init"):
            return

        def _init(m: nn.Module) -> None:
            # ---- Convolutional layers -------------------------------------------------
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                if init_type in ("he", "kaiming"):
                    # He/Kaiming initialization for ReLU-based networks
                    nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

                elif init_type == "xavier":
                    gain = float(init_cfg.get("gain", 1.0))
                    nn.init.xavier_normal_(m.weight, gain=gain)

                elif init_type == "orthogonal":
                    gain = float(init_cfg.get("gain", 1.0))
                    nn.init.orthogonal_(m.weight, gain=gain)

                elif init_type == "normal":
                    mean = float(init_cfg.get("mean", 0.0))
                    std = float(init_cfg.get("std", 0.02))
                    nn.init.normal_(m.weight, mean=mean, std=std)

                else:
                    # Fallback: He init as a reasonable default
                    nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

                if m.bias is not None:
                    nn.init.zeros_(m.bias)

            # ---- Normalization layers ------------------------------------------------
            elif isinstance(m, (nn.BatchNorm2d, nn.InstanceNorm2d)):
                # Set gamma (weight) to 1 and beta (bias) to 0
                if hasattr(m, "weight") and m.weight is not None:
                    nn.init.ones_(m.weight)
                if hasattr(m, "bias") and m.bias is not None:
                    nn.init.zeros_(m.bias)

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
