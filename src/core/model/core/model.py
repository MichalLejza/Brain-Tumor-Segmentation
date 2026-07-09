import torch
import torch.nn as nn

from .blocks import MiddleBlock
from .encoder import Encoder
from .decoder import Decoder
from src.core.config import ModelConfig, ActivationConfig


class UNet(nn.Module):
    """
    U-Net model for semantic segmentation of 2D medical images.

    The architecture is composed of three main parts:
      - Encoder: extracts hierarchical features while reducing spatial resolution.
      - Middle block (bottleneck): processes the deepest features to capture broader context.
      - Decoder: reconstructs high-resolution features, optionally using skip connections.

    The model outputs raw logits (no softmax/sigmoid applied) with shape: (B, output_channels, H, W)
    """

    def __init__(
        self,
        *,
        input_channels: int,
        output_channels: int,
        encoder_channels: list[int],
        middle_channels: int,
        decoder_channels: list[int],
        activation_encoder: dict,
        activation_decoder: dict,
        normalization: dict,
        dropout: dict,
        use_skip_connections: bool = True,
        initializer: dict,
    ) -> None:
        """
        Initialize the U-Net architecture and optionally apply weight initialization.

        The constructor builds:
          1) Encoder that produces skip feature maps and a deep encoded tensor.
          2) Middle (bottleneck) block that transforms the deepest features.
          3) Decoder that upsamples and optionally merges with skip feature maps.
          4) Final 1x1 convolution that maps features to output logits.

        :param input_channels: Number of channels in the input image (e.g., 4 for MRI modalities).
        :param output_channels: Number of output channels (e.g., number of classes).
        :param encoder_channels: Channel sizes for consecutive encoder stages.
        :param middle_channels: Number of channels in the bottleneck (middle) block.
        :param decoder_channels: Channel sizes for consecutive decoder stages (excluding middle).
        :param activation_encoder: Activation configuration used in encoder blocks.
        :param activation_decoder: Activation configuration used in decoder/middle blocks.
        :param normalization: Normalization configuration used in convolutional blocks.
        :param dropout: Dropout configuration used in convolutional blocks.
        :param use_skip_connections: If True, decoder blocks receive encoder skip feature maps.
        :param initializer: Weight initialization strategy/config for convolutional layers.
        """
        super().__init__()

        self.encoder: Encoder = Encoder(
            in_channels=input_channels,
            out_channels=encoder_channels,
            activation=activation_encoder,
            normalization=normalization,
            dropout=dropout,
        )

        self.middle: MiddleBlock = MiddleBlock(
            in_channels=encoder_channels[-1],
            out_channels=middle_channels,
            activation=activation_decoder,
            normalization=normalization,
            dropout=dropout,
        )

        # Decoder expects a full channel plan starting from the bottleneck output
        decoder_channels_full: list[int] = [middle_channels] + list(decoder_channels)
        self.decoder: Decoder = Decoder(
            channels=decoder_channels_full,
            activation=activation_decoder,
            normalization=normalization,
            dropout=dropout,
            use_skip_connections=use_skip_connections,
        )

        # Final 1x1 convolution to produce per-class logits
        self.final_conv: nn.Conv2d = nn.Conv2d(decoder_channels[-1], output_channels, kernel_size=1)

        # Initialize weights according to config (if enabled)
        self._init_weights(initializer)

    @classmethod
    def load_from_path(
        cls,
        model_config: ModelConfig,
        activation_config: ActivationConfig,
        weights_path: str = None,
    ) -> "UNet":
        """
        Build a U-Net instance from config objects and load weights from disk.

        Notes:
          - If weights_path is provided, weights are loaded to CPU by default.
          - If weights_path is missing/None, a ValueError is raised.

        :param model_config: Model hyperparameter/config object (channels, normalization, etc.).
        :param activation_config: Activation config object for encoder/decoder.
        :param weights_path: Path to a serialized state_dict file.
        :return: U-Net model instance with loaded weights.
        :raises ValueError: If weights_path is not provided.
        """
        model: UNet = cls(
            input_channels=model_config.input_channels,
            output_channels=model_config.output_classes,
            encoder_channels=model_config.encoder_channels,
            middle_channels=model_config.middle_channels,
            decoder_channels=model_config.decoder_channels,
            activation_encoder=activation_config.encoder,
            activation_decoder=activation_config.decoder,
            normalization=model_config.normalization,
            dropout=model_config.dropout["rate"],
            initializer=model_config.initializer,
        )

        if weights_path:
            state_dict: dict = torch.load(weights_path, map_location=torch.device("cpu"))
            model.load_state_dict(state_dict)
            print(f"[INFO]: Loaded weights from {weights_path}")
        else:
            raise ValueError(f"[WARNING]: No weights found in {weights_path}")

        return model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the U-Net model.

        Flow:
          1) Encoder returns (skips, encoded_tensor).
          2) Middle block transforms encoded_tensor.
          3) Decoder upsamples and optionally merges with skip tensors.
          4) Final 1x1 convolution outputs logits.

        :param x: Input tensor of shape (B, C, H, W).
        :return: Logits tensor of shape (B, output_channels, H, W).
        """
        skips: list[torch.Tensor]
        x: torch.Tensor

        skips, x = self.encoder(x)
        x = self.middle(x)
        x = self.decoder(x, skips)
        x = self.final_conv(x)
        return x

    def _init_weights(self, initializer: dict) -> None:
        """
        Initialize weights of convolutional and normalization layers.

        Supported conv initializers (based on initializer["type"]):
          - "he" / "kaiming" (default)
          - "xavier"
          - "orthogonal"
          - "normal"
          - "none" / "no_init"

        Normalization layers (BatchNorm2d/InstanceNorm2d) are initialized with:
          - weight (gamma) = 1
          - bias (beta) = 0

        :param initializer: Initialization configuration dictionary. If None, initialization is skipped.
        :return: None
        """
        # Handle empty / disabled initializer
        if initializer is None:
            return

        # Backwards compatibility: if someone passed a string instead of a dict
        if isinstance(initializer, str):
            init_type: str = initializer.lower()
            init_cfg: dict = {}
        else:
            init_type = str(initializer.get("type", "he")).lower()
            all_types: dict = initializer.get("types", {}) or {}
            init_cfg = all_types.get(init_type, {}) or {}

        # Explicit opt-out
        if init_type in ("none", "no_init"):
            return

        def _init(m: nn.Module) -> None:
            # Initialize convolutional layers
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                if init_type in ("he", "kaiming"):
                    nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                elif init_type == "xavier":
                    gain: float = float(init_cfg.get("gain", 1.0))
                    nn.init.xavier_normal_(m.weight, gain=gain)
                elif init_type == "orthogonal":
                    gain = float(init_cfg.get("gain", 1.0))
                    nn.init.orthogonal_(m.weight, gain=gain)
                elif init_type == "normal":
                    mean: float = float(init_cfg.get("mean", 0.0))
                    std: float = float(init_cfg.get("std", 0.02))
                    nn.init.normal_(m.weight, mean=mean, std=std)
                else:
                    # Fallback to a sensible default
                    nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

                if m.bias is not None:
                    nn.init.zeros_(m.bias)

            # Initialize normalization layers
            elif isinstance(m, (nn.BatchNorm2d, nn.InstanceNorm2d)):
                if hasattr(m, "weight") and m.weight is not None:
                    nn.init.ones_(m.weight)
                if hasattr(m, "bias") and m.bias is not None:
                    nn.init.zeros_(m.bias)

        self.apply(_init)

    def __repr__(self) -> str:
        """
        Return a readable summary of the model, including parameter counts and submodules.

        :return: String representation of the U-Net architecture.
        """
        total_params: int = sum(p.numel() for p in self.parameters())
        trainable_params: int = sum(p.numel() for p in self.parameters() if p.requires_grad)

        # float32 => 4 bytes per parameter
        total_memory_mb: float = (total_params * 4) / 1024**2

        info: list[str] = [
            f"Model: {self.__class__.__name__}",
            f"Total parameters: {total_params:,}",
            f"Trainable parameters: {trainable_params:,}",
            f"Estimated model size: {total_memory_mb:.2f} MB (float32)",
            "\nModel architecture:",
            f"{self.encoder}",
            f"{self.middle}",
            f"{self.decoder}",
        ]
        return "\n".join(info)
