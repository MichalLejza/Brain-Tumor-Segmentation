import torch
import pytest
from src.model.core.encoder import Encoder
from src.model.core.decoder import Decoder


@pytest.fixture
def dummy_input():
    return torch.randn(1, 1, 256, 256)


@pytest.fixture
def encoder_config():
    return dict(
        in_channels=1,
        out_channels=[64, 128, 256, 512],
        activation='relu',
        normalization='batch',
        dropout=0.0,
    )


def test_encoder_forward(dummy_input, encoder_config):
    encoder = Encoder(**encoder_config)
    skips, x = encoder(dummy_input)

    assert len(skips) == len(encoder_config['out_channels']), 'Number of skips is not equal to number of blocks'
    expected_shapes = [(1, 64, 256, 256), (1, 128, 128, 128), (1, 256, 64, 64), (1, 512, 32, 32)]
    for i, s in enumerate(skips):
        assert s.shape == expected_shapes[i], 'Skip shape is not equal to expected shape'

    assert  x.shape == (1, 512, 16, 16)


def test_decoder_forward():
    decoder = Decoder(
        channels=[1024, 512, 256, 128, 64],
        activation='relu',
        normalization='batch',
        dropout=0.0,
        use_skip_connections=True,
    )

    x = torch.randn(1, 1024, 16, 16)
    skips = [
        torch.randn(1, 64, 256, 256),
        torch.randn(1, 128, 128, 128),
        torch.randn(1, 256, 64, 64),
        torch.randn(1, 512, 32, 32)
    ]

    y = decoder(x, skips)
    assert y.shape == (1, 64, 256, 256)


def test_decoder_without_skip():
    decoder = Decoder(
        channels=[1024, 512, 256, 128, 64],
        activation="relu",
        normalization="batch",
        dropout=0.0,
        use_skip_connections=False
    )

    x = torch.randn(1, 1024, 16, 16)
    skips = [
        torch.randn(1, 64, 256, 256),
        torch.randn(1, 128, 128, 128),
        torch.randn(1, 256, 64, 64),
        torch.randn(1, 512, 32, 32)
    ]

    y = decoder(x, skips)
    assert y.shape == (1, 64, 256, 256)