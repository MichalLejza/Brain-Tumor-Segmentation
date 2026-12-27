import pytest
import torch


@pytest.fixture
def model() -> torch.nn.Module:
    return torch.nn.Linear(4, 2)
