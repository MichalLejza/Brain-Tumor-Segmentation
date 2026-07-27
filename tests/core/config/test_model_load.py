import pytest
import torch

from src.core.config import ModelConfig, ActivationConfig
from src.core.model.core.model import UNet
from src.core.processes.builders import build_model


@pytest.fixture
def model_config():
    return ModelConfig(
        input_channels=4,
        output_classes=4,
        encoder_channels=[32, 64],
        middle_channels=128,
        decoder_channels=[64, 32],
        initializer={"type": "he", "types": {"he": {}}},
        normalization={
            "type": "batch",
            "types": {"batch": {"eps": 1e-5, "momentum": 0.1}},
        },
        dropout={"rate": 0.0},
    )


@pytest.fixture
def activation_config():
    return ActivationConfig(
        encoder={"type": "relu", "types": {"relu": {"inplace": True}}},
        decoder={"type": "relu", "types": {"relu": {"inplace": True}}},
    )


def test_load_from_path_raises_when_no_weights(model_config, activation_config):
    with pytest.raises(ValueError):
        UNet.load_from_path(model_config, activation_config, weights_path=None)


def test_load_from_path_raises_when_file_missing(tmp_path, model_config, activation_config):
    missing = str(tmp_path / "nonexistent.pth")
    with pytest.raises(Exception):
        UNet.load_from_path(model_config, activation_config, weights_path=missing)


def test_load_from_path_roundtrip(tmp_path, model_config, activation_config):
    model = build_model(model_config, activation_config)
    weights_path = str(tmp_path / "model.pth")
    torch.save(model.state_dict(), weights_path)

    loaded = UNet.load_from_path(model_config, activation_config, weights_path=weights_path)

    for (n1, p1), (n2, p2) in zip(model.state_dict().items(), loaded.state_dict().items()):
        assert torch.equal(p1, p2), f"Parameter mismatch at: {n1}"


def test_load_from_path_returns_unet(tmp_path, model_config, activation_config):
    model = build_model(model_config, activation_config)
    weights_path = str(tmp_path / "model.pth")
    torch.save(model.state_dict(), weights_path)

    loaded = UNet.load_from_path(model_config, activation_config, weights_path=weights_path)

    assert isinstance(loaded, UNet)


def test_load_from_path_forward_pass(tmp_path, model_config, activation_config):
    model = build_model(model_config, activation_config)
    weights_path = str(tmp_path / "model.pth")
    torch.save(model.state_dict(), weights_path)

    loaded = UNet.load_from_path(model_config, activation_config, weights_path=weights_path)
    loaded.eval()

    x = torch.randn(1, 4, 64, 64)
    with torch.no_grad():
        y = loaded(x)

    assert y.shape == (1, 4, 64, 64)
    assert not torch.isnan(y).any()
