import torch
import torch.nn.functional as F
from torch import nn


class DiceLoss(nn.Module):
    """
    Soft Dice loss for multi-class segmentation.

    Computed on softmax probabilities over the whole batch, per foreground class; the
    background (class 0) is ignored. The result is the mean of (1 - Dice) over those classes.
    """

    def __init__(self, eps: float = 1e-6) -> None:
        """
        :param eps: Small constant for numerical stability.
        """
        super().__init__()
        self.eps: float = eps

    def forward(self, predictions: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        :param predictions: Logits of shape (B, C, H, W).
        :param mask: Integer labels of shape (B, H, W) with values in [0, C-1].
        :return: Scalar loss.
        """
        num_classes: int = predictions.shape[1]
        probabilities: torch.Tensor = F.softmax(predictions, dim=1)
        target_one_hot: torch.Tensor = F.one_hot(mask, num_classes=num_classes).permute(0, 3, 1, 2).float()

        losses_per_class: list[torch.Tensor] = []
        for class_index in range(1, num_classes):
            class_probabilities: torch.Tensor = probabilities[:, class_index]
            class_target: torch.Tensor = target_one_hot[:, class_index]
            intersection: torch.Tensor = (class_probabilities * class_target).sum()
            union: torch.Tensor = class_probabilities.sum() + class_target.sum()
            dice: torch.Tensor = (2.0 * intersection + self.eps) / (union + self.eps)
            losses_per_class.append(1 - dice)

        return torch.mean(torch.stack(losses_per_class))
