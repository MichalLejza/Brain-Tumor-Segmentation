from pathlib import Path

import pytest
import torch

from segmentation.config import ConfigContent, load_config
from segmentation.models import UNet, build_model, load_model


@pytest.fixture
def config(config_path: Path) -> ConfigContent:
    return load_config(config_path)


@pytest.fixture
def small_config(config_path: Path) -> ConfigContent:
    """The repository config with the model shrunk to the tiny test size."""
    config: ConfigContent = load_config(config_path)
    config.model.encoder_channels, config.model.middle_channels = [8, 16], 32
    config.model.decoder_channels = [16, 8]
    return config


def test_build_model_from_repository_config(config: ConfigContent) -> None:
    model: torch.nn.Module = build_model(config.model, config.activations)

    assert isinstance(model, UNet)
    assert len(model.encoder.blocks) == len(config.model.encoder_channels)
    assert model.final_conv.out_channels == config.model.output_classes
    assert isinstance(model.encoder.blocks[0].conv_block.block[2], torch.nn.SiLU)


def test_built_model_runs_forward(config: ConfigContent) -> None:
    config.model.encoder_channels, config.model.middle_channels = [8, 16], 32
    config.model.decoder_channels = [16, 8]
    model: torch.nn.Module = build_model(config.model, config.activations)
    assert model(torch.randn(1, 4, 32, 32)).shape == (1, 4, 32, 32)


def test_load_model_restores_weights(small_config: ConfigContent, tmp_path: Path) -> None:
    source: torch.nn.Module = build_model(small_config.model, small_config.activations).eval()
    torch.save(source.state_dict(), tmp_path / "best.pt")

    loaded: torch.nn.Module = load_model(small_config.model, small_config.activations, str(tmp_path / "best.pt")).eval()
    images: torch.Tensor = torch.randn(1, 4, 32, 32)
    assert torch.equal(loaded(images), source(images))


def test_load_model_requires_weights(small_config: ConfigContent) -> None:
    with pytest.raises(ValueError, match="weights_path"):
        load_model(small_config.model, small_config.activations, weights_path=None)
