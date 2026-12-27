from collections.abc import Callable

import pytest
import torch
import torch.nn.functional as F


def one_hot_logits(labels: torch.Tensor, num_classes: int = 4) -> torch.Tensor:
    """(B, H, W) labels -> (B, C, H, W) logits whose argmax equals labels."""
    return F.one_hot(labels, num_classes).permute(0, 3, 1, 2).float() * 10.0


@pytest.fixture
def logits_from_labels() -> Callable[..., torch.Tensor]:
    """Factory fixture exposing `one_hot_logits` to tests."""
    return one_hot_logits
