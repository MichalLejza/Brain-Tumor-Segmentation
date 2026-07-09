import torch
import pytest
from src.core.model.core.model import UNet


@pytest.fixture
def model_config():
    return dict(
        input_channels=1,
        output_channels=2,
        encoder_channels=[64, 128, 256, 512],
        middle_channels=1024,
        decoder_channels=[512, 256, 128, 64],
        dropout=0.1,
        use_skip_connections=True,
    )

@pytest.fixture
def unet(model_config):
    return UNet(**model_config)

@pytest.fixture
def dummy_input(model_config):
    return torch.randn(1, 1, 256, 256)


def test_model_layers_exist(unet):
    """Sprawdza, czy główne komponenty modelu istnieją."""
    assert hasattr(unet, "encoder"), "Brak warstwy encoder"
    assert hasattr(unet, "middle"), "Brak warstwy bottleneck"
    assert hasattr(unet, "decoder"), "Brak warstwy decoder"
    assert hasattr(unet, "final_conv"), "Brak końcowej warstwy konwolucyjnej"


def test_forward_pass_shapes(unet, dummy_input):
    """Sprawdza, czy model zwraca poprawny tensor wyjściowy."""
    y = unet(dummy_input)
    assert y.shape == (1, 2, 256, 256), f"Niepoprawny shape wyjścia: {y.shape}"


