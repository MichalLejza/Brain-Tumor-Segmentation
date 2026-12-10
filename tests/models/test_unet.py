from pathlib import Path
from typing import Any

import pytest
import torch
from torch import nn

from segmentation.config import ConfigContent, load_config
from segmentation.models import UNet
from segmentation.training.factory import build_model


@pytest.fixture
def unet(tiny_unet_kwargs: dict[str, Any]) -> UNet:
    return UNet(**tiny_unet_kwargs)


def test_model_has_expected_components(unet: UNet) -> None:
    assert len(unet.encoder.blocks) == 2
    assert unet.middle.conv_block.out_channels == 32
    assert len(unet.decoder.blocks) == 2
    assert unet.final_conv.kernel_size == (1, 1)
    assert unet.final_conv.out_channels == 4


@pytest.mark.parametrize("size", [(32, 32), (64, 48), (37, 51)])
def test_output_matches_input_resolution(unet: UNet, size: tuple[int, int]) -> None:
    """Any input size works, including sizes not divisible by 2**depth."""
    output: torch.Tensor = unet(torch.randn(2, 4, *size))
    assert output.shape == (2, 4, *size)


def test_output_is_raw_logits(unet: UNet) -> None:
    """No softmax inside the model: per-pixel outputs must not sum to 1."""
    output: torch.Tensor = unet.eval()(torch.randn(1, 4, 32, 32))
    assert not torch.allclose(output.sum(dim=1), torch.ones(1, 32, 32))


def test_gradients_reach_the_first_layer(unet: UNet) -> None:
    output: torch.Tensor = unet(torch.randn(2, 4, 32, 32))
    output.mean().backward()

    first_conv: nn.Conv2d = unet.encoder.blocks[0].conv_block.block[0]
    assert first_conv.weight.grad is not None
    assert first_conv.weight.grad.abs().sum() > 0


def test_eval_mode_is_deterministic(
    relu_config: dict[str, Any],
    batch_norm_config: dict[str, Any],
    tiny_unet_kwargs: dict[str, Any],
) -> None:
    model: UNet = UNet(**{**tiny_unet_kwargs, "dropout": {"rate": 0.5}}).eval()
    images: torch.Tensor = torch.randn(1, 4, 32, 32)
    assert torch.equal(model(images), model(images))


def test_he_initialization(unet: UNet) -> None:
    for module in unet.modules():
        if isinstance(module, nn.BatchNorm2d):
            assert torch.all(module.weight == 1)
            assert torch.all(module.bias == 0)
    assert torch.all(unet.final_conv.bias == 0)


@pytest.mark.parametrize("init_type", ["xavier", "orthogonal", "normal", "kaiming"])
def test_other_initializers_build_a_working_model(tiny_unet_kwargs: dict[str, Any], init_type: str) -> None:
    model: UNet = UNet(**{**tiny_unet_kwargs, "initializer": {"type": init_type, "types": {}}})
    assert torch.isfinite(model(torch.randn(1, 4, 32, 32))).all()


def test_initializer_can_be_disabled(tiny_unet_kwargs: dict[str, Any]) -> None:
    """With init disabled, PyTorch's default conv init leaves a non-zero bias."""
    model: UNet = UNet(**{**tiny_unet_kwargs, "initializer": {"type": "none", "types": {}}})
    assert model.final_conv.bias.abs().sum() > 0


def test_state_dict_round_trip(tiny_unet_kwargs: dict[str, Any], tmp_path: Path) -> None:
    source: UNet = UNet(**tiny_unet_kwargs).eval()
    torch.save(source.state_dict(), tmp_path / "weights.pt")

    target: UNet = UNet(**tiny_unet_kwargs).eval()
    target.load_state_dict(torch.load(tmp_path / "weights.pt"))

    images: torch.Tensor = torch.randn(1, 4, 32, 32)
    assert torch.equal(source(images), target(images))


def test_repr_reports_parameter_count(unet: UNet) -> None:
    parameter_count: int = sum(parameter.numel() for parameter in unet.parameters())
    assert f"Total parameters: {parameter_count:,}" in repr(unet)


@pytest.fixture
def small_config(config_path: Path) -> ConfigContent:
    """The repository config with the model shrunk to the tiny test size."""
    config: ConfigContent = load_config(config_path)
    config.model.encoder_channels, config.model.middle_channels = [8, 16], 32
    config.model.decoder_channels = [16, 8]
    return config


def test_load_from_path_restores_weights(small_config: ConfigContent, tmp_path: Path) -> None:
    source: UNet = build_model(small_config.model, small_config.activations).eval()
    torch.save(source.state_dict(), tmp_path / "best.pt")

    loaded: UNet = UNet.load_from_path(small_config.model, small_config.activations, str(tmp_path / "best.pt")).eval()
    images: torch.Tensor = torch.randn(1, 4, 32, 32)
    assert torch.equal(loaded(images), source(images))


def test_load_from_path_requires_weights(small_config: ConfigContent) -> None:
    with pytest.raises(ValueError, match="weights_path"):
        UNet.load_from_path(small_config.model, small_config.activations, weights_path=None)
