from typing import Any

import pytest
import torch
from torch import nn

from segmentation.models.unet.conv_blocks import ConvBlock, DownBlock, MiddleBlock, UpBlock


def layer_types(block: ConvBlock) -> list[type]:
    """Types of the layers inside a ConvBlock, in order."""
    return [type(layer) for layer in block.block]


def test_conv_block_preserves_spatial_size(
    relu_config: dict[str, Any],
    batch_norm_config: dict[str, Any],
    no_dropout: dict[str, float],
) -> None:
    block: nn.Module = ConvBlock(4, 16, relu_config, batch_norm_config, no_dropout)
    output: torch.Tensor = block(torch.randn(2, 4, 33, 47))
    assert output.shape == (2, 16, 33, 47)


def test_conv_block_layer_order(relu_config: dict[str, Any], batch_norm_config: dict[str, Any]) -> None:
    """(Conv -> Norm -> Act) x2 -> Dropout, as documented."""
    block: nn.Module = ConvBlock(4, 8, relu_config, batch_norm_config, {"rate": 0.2})
    assert layer_types(block) == [
        nn.Conv2d, nn.BatchNorm2d, nn.ReLU,
        nn.Conv2d, nn.BatchNorm2d, nn.ReLU,
        nn.Dropout2d,
    ]
    assert block.block[-1].p == pytest.approx(0.2)


def test_conv_block_without_dropout_has_no_dropout_layer(
    relu_config: dict[str, Any],
    batch_norm_config: dict[str, Any],
    no_dropout: dict[str, float],
) -> None:
    block: nn.Module = ConvBlock(4, 8, relu_config, batch_norm_config, no_dropout)
    assert nn.Dropout2d not in layer_types(block)


def test_convolutions_have_no_bias_because_norm_follows(
    relu_config: dict[str, Any],
    batch_norm_config: dict[str, Any],
    no_dropout: dict[str, float],
) -> None:
    block: nn.Module = ConvBlock(4, 8, relu_config, batch_norm_config, no_dropout)
    convolutions: list[nn.Conv2d] = [layer for layer in block.block if isinstance(layer, nn.Conv2d)]
    assert all(conv.bias is None for conv in convolutions)
    assert all(conv.kernel_size == (3, 3) and conv.padding == (1, 1) for conv in convolutions)


@pytest.mark.parametrize(
    "activation, expected",
    [
        ({"type": "relu", "types": {}}, nn.ReLU),
        ({"type": "silu", "types": {}}, nn.SiLU),
        ({"type": "elu", "types": {"elu": {"alpha": 1.0}}}, nn.ELU),
        ({"type": "SiLU", "types": {}}, nn.SiLU),  # case-insensitive
    ],
)
def test_activation_is_selected_from_config(
    activation: dict[str, Any],
    expected: type[nn.Module],
    batch_norm_config: dict[str, Any],
    no_dropout: dict[str, float],
) -> None:
    block: nn.Module = ConvBlock(4, 8, activation, batch_norm_config, no_dropout)
    activations: list[nn.Module] = [layer for layer in block.block if isinstance(layer, (nn.ReLU, nn.SiLU, nn.ELU))]
    assert len(activations) == 2
    assert all(type(layer) is expected for layer in activations)


def test_elu_alpha_is_read_from_config(batch_norm_config: dict[str, Any], no_dropout: dict[str, float]) -> None:
    activation: dict[str, Any] = {"type": "elu", "types": {"elu": {"alpha": 0.7}}}
    block: nn.Module = ConvBlock(4, 8, activation, batch_norm_config, no_dropout)
    elu: nn.ELU = next(layer for layer in block.block if isinstance(layer, nn.ELU))
    assert elu.alpha == pytest.approx(0.7)


@pytest.mark.parametrize(
    "normalization, expected",
    [
        ({"type": "batch", "types": {}}, nn.BatchNorm2d),
        ({"type": "instance", "types": {}}, nn.InstanceNorm2d),
    ],
)
def test_normalization_is_selected_from_config(
    normalization: dict[str, Any],
    expected: type[nn.Module],
    relu_config: dict[str, Any],
    no_dropout: dict[str, float],
) -> None:
    block: nn.Module = ConvBlock(4, 8, relu_config, normalization, no_dropout)
    assert layer_types(block)[1] is expected
    assert layer_types(block)[4] is expected


def test_missing_config_sections_use_defaults() -> None:
    """No activation -> ReLU, no normalization -> Identity, no dropout -> no Dropout2d."""
    block: nn.Module = ConvBlock(4, 8, activation=None, normalization=None, dropout=None)
    assert layer_types(block) == [nn.Conv2d, nn.Identity, nn.ReLU, nn.Conv2d, nn.Identity, nn.ReLU]
    assert block(torch.randn(1, 4, 8, 8)).shape == (1, 8, 8, 8)


def test_unknown_activation_raises(batch_norm_config: dict[str, Any], no_dropout: dict[str, float]) -> None:
    with pytest.raises(ValueError, match="activation"):
        ConvBlock(4, 8, {"type": "gelu", "types": {}}, batch_norm_config, no_dropout)


def test_unknown_normalization_raises(relu_config: dict[str, Any], no_dropout: dict[str, float]) -> None:
    with pytest.raises(ValueError, match="normalization"):
        ConvBlock(4, 8, relu_config, {"type": "layer", "types": {}}, no_dropout)


def test_down_block_returns_skip_and_pooled(
    relu_config: dict[str, Any],
    batch_norm_config: dict[str, Any],
    no_dropout: dict[str, float],
) -> None:
    block: nn.Module = DownBlock(4, 16, relu_config, batch_norm_config, no_dropout).eval()
    features: torch.Tensor = torch.randn(1, 4, 64, 64)
    skip, down = block(features)

    assert skip.shape == (1, 16, 64, 64)
    assert down.shape == (1, 16, 32, 32)
    # The skip connection is the feature map *before* pooling.
    assert torch.equal(skip, block.conv_block(features))
    assert torch.equal(down, nn.functional.max_pool2d(skip, 2))


def test_middle_block_changes_channels_only(
    relu_config: dict[str, Any],
    batch_norm_config: dict[str, Any],
    no_dropout: dict[str, float],
) -> None:
    block: nn.Module = MiddleBlock(32, 64, relu_config, batch_norm_config, no_dropout)
    assert block(torch.randn(1, 32, 8, 8)).shape == (1, 64, 8, 8)


def test_up_block_with_skip_doubles_resolution(
    relu_config: dict[str, Any],
    batch_norm_config: dict[str, Any],
    no_dropout: dict[str, float],
) -> None:
    block: nn.Module = UpBlock(32, 16, relu_config, batch_norm_config, no_dropout)
    output: torch.Tensor = block(torch.randn(1, 32, 8, 8), torch.randn(1, 16, 16, 16))
    assert output.shape == (1, 16, 16, 16)


def test_up_block_without_skip(
    relu_config: dict[str, Any],
    batch_norm_config: dict[str, Any],
    no_dropout: dict[str, float],
) -> None:
    block: nn.Module = UpBlock(32, 16, relu_config, batch_norm_config, no_dropout)
    assert block(torch.randn(1, 32, 8, 8)).shape == (1, 16, 16, 16)


def test_up_block_pads_to_match_odd_skip_size(
    relu_config: dict[str, Any],
    batch_norm_config: dict[str, Any],
    no_dropout: dict[str, float],
) -> None:
    """Odd encoder sizes (e.g. 25 -> pooled 12 -> upsampled 24) must be padded back to 25."""
    block: nn.Module = UpBlock(32, 16, relu_config, batch_norm_config, no_dropout)
    output: torch.Tensor = block(torch.randn(1, 32, 12, 11), torch.randn(1, 16, 25, 23))
    assert output.shape == (1, 16, 25, 23)


def test_up_block_uses_skip_features(
    relu_config: dict[str, Any],
    batch_norm_config: dict[str, Any],
    no_dropout: dict[str, float],
) -> None:
    block: nn.Module = UpBlock(32, 16, relu_config, batch_norm_config, no_dropout).eval()
    features: torch.Tensor = torch.randn(1, 32, 8, 8)
    output_with_zero_skip: torch.Tensor = block(features, torch.zeros(1, 16, 16, 16))
    output_with_random_skip: torch.Tensor = block(features, torch.randn(1, 16, 16, 16))
    assert not torch.allclose(output_with_zero_skip, output_with_random_skip)
