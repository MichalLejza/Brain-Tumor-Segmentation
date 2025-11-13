import pytest
import torch
from src.model.core.blocks import ConvBlock, DownBlock, UpBlock, MiddleBlock


@pytest.fixture
def dummy_input():
    return torch.randn(1, 1, 128, 128)


def test_conv_block_forward_shape(dummy_input):
    block = ConvBlock(in_channels=1, out_channels=64)
    y = block(dummy_input)
    assert y.shape == (1, 64, 128, 128)


def test_conv_block_activation_and_dropout():
    x = torch.randn(1, 3, 64, 64)
    block = ConvBlock(in_channels=3, out_channels=16, activation='leaky_relu', dropout=0.2)
    y = block(x)
    assert y.shape == (1, 16, 64, 64)
    assert not torch.isnan(y).any()


def test_down_block_forward(dummy_input):
    block = DownBlock(in_channels=1, out_channels=32)
    skip, down = block(dummy_input)
    assert skip.shape == (1, 32, 128, 128)
    assert down.shape == (1, 32, 64, 64)


def test_middle_block_forward():
    x = torch.randn(1, 256, 16, 16)
    block = MiddleBlock(in_channels=256, out_channels=512)
    y = block(x)
    assert y.shape == (1, 512, 16, 16)


def test_up_block_forward_with_skip():
    x = torch.randn(1, 128, 32, 32)
    skip = torch.randn(1, 64, 64, 64)
    block = UpBlock(in_channels=128, out_channels=64)
    y = block(x, skip)
    assert y.shape == (1, 64, 64, 64)


def test_up_block_forward_without_skip():
    x = torch.randn(1, 128, 32, 32)
    block = UpBlock(in_channels=128, out_channels=64)
    y = block(x)
    assert y.shape == (1, 64, 64, 64)