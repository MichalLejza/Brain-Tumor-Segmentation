from typing import Any

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from segmentation.models import UNet


@pytest.fixture
def model(tiny_unet_kwargs: dict[str, Any]) -> UNet:
    return UNet(**tiny_unet_kwargs)


@pytest.fixture
def loader() -> DataLoader:
    """8 samples of 4x32x32 with a learnable target: a bright square is class 1."""
    images: torch.Tensor = torch.randn(8, 4, 32, 32) * 0.1
    masks: torch.Tensor = torch.zeros(8, 1, 32, 32, dtype=torch.long)
    for sample_index in range(8):
        top, left = 4 + sample_index, 6 + sample_index
        images[sample_index, :, top:top + 10, left:left + 10] += 2.0
        masks[sample_index, :, top:top + 10, left:left + 10] = 1
    return DataLoader(TensorDataset(images, masks), batch_size=4)
