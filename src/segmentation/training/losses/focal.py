import torch
import torch.nn.functional as F
from torch import nn


class FocalLoss(nn.Module):
    """
    Focal loss for multi-class segmentation: cross-entropy that down-weights well-classified
    pixels so training focuses on hard ones. Useful for class-imbalanced segmentation.
    """

    def __init__(self, gamma: float = 2.0) -> None:
        """
        :param gamma: Focusing parameter; higher values put more emphasis on hard pixels.
        """
        super().__init__()
        self.gamma: float = gamma

    def forward(self, predictions: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        :param predictions: Logits of shape (B, C, H, W).
        :param mask: Integer labels of shape (B, H, W).
        :return: Scalar loss.
        """
        cross_entropy: torch.Tensor = F.cross_entropy(predictions, mask, reduction="none")
        # exp(-CE) is the probability the model assigns to the true class.
        true_class_probability: torch.Tensor = torch.exp(-cross_entropy)
        focal_loss: torch.Tensor = (1 - true_class_probability) ** self.gamma * cross_entropy
        return focal_loss.mean()
