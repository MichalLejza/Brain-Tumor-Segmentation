from typing import Any

import torch

from segmentation.models.unet.decoder import Decoder
from segmentation.models.unet.encoder import Encoder


def test_encoder_builds_one_block_per_stage(
    relu_config: dict[str, Any],
    batch_norm_config: dict[str, Any],
    no_dropout: dict[str, float],
) -> None:
    encoder: Encoder = Encoder(4, [8, 16, 32], relu_config, batch_norm_config, no_dropout)
    assert len(encoder.blocks) == 3
    assert [b.conv_block.in_channels for b in encoder.blocks] == [4, 8, 16]
    assert [b.conv_block.out_channels for b in encoder.blocks] == [8, 16, 32]


def test_encoder_forward_shapes(
    relu_config: dict[str, Any],
    batch_norm_config: dict[str, Any],
    no_dropout: dict[str, float],
) -> None:
    encoder: Encoder = Encoder(4, [8, 16, 32], relu_config, batch_norm_config, no_dropout)
    skips, features = encoder(torch.randn(2, 4, 64, 64))

    assert [tuple(s.shape) for s in skips] == [(2, 8, 64, 64), (2, 16, 32, 32), (2, 32, 16, 16)]
    assert features.shape == (2, 32, 8, 8)


def test_decoder_forward_with_skips(
    relu_config: dict[str, Any],
    batch_norm_config: dict[str, Any],
    no_dropout: dict[str, float],
) -> None:
    decoder: Decoder = Decoder([64, 32, 16, 8], relu_config, batch_norm_config, no_dropout)
    skips: list[torch.Tensor] = [torch.randn(2, 8, 64, 64), torch.randn(2, 16, 32, 32), torch.randn(2, 32, 16, 16)]

    output: torch.Tensor = decoder(torch.randn(2, 64, 8, 8), skips)
    assert output.shape == (2, 8, 64, 64)


def test_decoder_consumes_skips_deepest_first(
    relu_config: dict[str, Any],
    batch_norm_config: dict[str, Any],
    no_dropout: dict[str, float],
) -> None:
    """Skips arrive in encoder order; the first decoder block must get the deepest one."""
    decoder: Decoder = Decoder([64, 32, 16], relu_config, batch_norm_config, no_dropout)
    received: list[torch.Size] = []
    for block in decoder.blocks:
        block.register_forward_hook(lambda module, inputs, output: received.append(inputs[1].shape))

    skips: list[torch.Tensor] = [torch.randn(1, 16, 32, 32), torch.randn(1, 32, 16, 16)]
    decoder(torch.randn(1, 64, 8, 8), skips)

    assert received == [torch.Size([1, 32, 16, 16]), torch.Size([1, 16, 32, 32])]


def test_decoder_ignores_skips_when_disabled(
    relu_config: dict[str, Any],
    batch_norm_config: dict[str, Any],
    no_dropout: dict[str, float],
) -> None:
    decoder: Decoder = Decoder([64, 32, 16], relu_config, batch_norm_config, no_dropout,
                               use_skip_connections=False).eval()
    features: torch.Tensor = torch.randn(1, 64, 8, 8)

    first_output: torch.Tensor = decoder(features, [torch.randn(1, 16, 32, 32), torch.randn(1, 32, 16, 16)])
    second_output: torch.Tensor = decoder(features, [torch.randn(1, 16, 32, 32), torch.randn(1, 32, 16, 16)])

    assert first_output.shape == (1, 16, 32, 32)
    assert torch.equal(first_output, second_output)


def test_encoder_decoder_round_trip(
    relu_config: dict[str, Any],
    batch_norm_config: dict[str, Any],
    no_dropout: dict[str, float],
) -> None:
    encoder: Encoder = Encoder(4, [8, 16], relu_config, batch_norm_config, no_dropout)
    decoder: Decoder = Decoder([16, 16, 8], relu_config, batch_norm_config, no_dropout)

    skips, features = encoder(torch.randn(1, 4, 40, 40))
    assert decoder(features, skips).shape == (1, 8, 40, 40)
