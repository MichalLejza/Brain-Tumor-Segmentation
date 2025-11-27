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
                 output_activation: str | None= 'sigmoid',
                 normalization: str = 'batch',
                 dropout_enabled: bool = False,
                 dropout: float = 0.0,
                 use_skip_connections: bool = True,
                 initializer: str = 'he',
                 apply_output_activation: bool = True
                 ) -> None:
        """

        :param input_channels:
        :param output_channels:
        :param encoder_channels:
        :param middle_channels:
        :param decoder_channels:
        :param activation_encoder:
        :param activation_decoder:
        :param output_activation:
        :param normalization:
        :param dropout_enabled:
        :param dropout:
        :param use_skip_connections:
        :param initializer:
        :param apply_output_activation:
        """
        super().__init__()

        self.num_classes = output_channels
        self.apply_output_activation = apply_output_activation and (output_activation is not None)
        self.output_activation_name = output_activation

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
        self.output_activation = self._get_output_activation(self.output_activation_name)


    @classmethod
    def from_config(cls, cfg: dict) -> 'UNet':
        model_config = cfg.get('model_config', {})
        activation_config = cfg.get('activation', {})
        dropout_config = cfg.get('dropout', {})

        return cls(
            input_channels=model_config.get('input_channels', 1),
            output_channels=model_config.get('output_channels', 2),
            encoder_channels=model_config.get('encoder_channels', [64, 128, 256, 512]),
            middle_channels=model_config.get('middle_channels', 1024),
            decoder_channels=model_config.get('decoder_channels', [512, 256, 128, 64]),
            activation_encoder=activation_config.get('activation_encoder', 'relu'),
            activation_decoder=activation_config.get('activation_decoder', 'relu'),
            output_activation=activation_config.get('output_activation', 'sigmoid'),
            normalization=model_config.get('normalization', 'batch'),
            dropout_enabled=dropout_config.get('dropout_enabled', False),
            dropout=dropout_config.get('dropout', 0.0),
            use_skip_connections=bool(model_config.get('use_skip_connections', True)),
            initializer=model_config.get('initializer', 'he'),
            apply_output_activation=True
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips, x = self.encoder(x)
        x = self.middle(x)
        x = self.decoder(x, skips)
        x = self.final_conv(x)

        if self.apply_output_activation and self.output_activation_name is not None:
            x = self.output_activation(x)
        return x

    def _init_weights(self, initializer: str) -> None:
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

    @staticmethod
    def _get_output_activation(name: str | None):
        if name is None:
            return None
        name = name.lower()
        if name == 'sigmoid':
            return nn.Sigmoid()
        if name == 'softmax':
            return nn.Softmax(dim=1)
        if name == 'identity':
            return nn.Identity()
        raise ValueError(f'Unknown activation {name}')

    def model_info(self, detailed: bool = False) -> str:
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)

        total_memory_mb = (total_params * 4) / 1024**2
        info = [
            f"Model: {self.__class__.__name__}",
            f"Total parameters: {total_params:,}",
            f"Trainable parameters: {trainable_params:,}",
            f"Estimated model size: {total_memory_mb:.2f} MB (float32)"
        ]
        # Opcjonalnie: szczegóły dla każdej warstwy
        if detailed:
            info.append("\nLayer details:")
            for name, param in self.named_parameters():
                info.append(
                    f"  {name:40s} {param.numel():12,} params  ({'trainable' if param.requires_grad else 'frozen'})")

        return "\n".join(info)