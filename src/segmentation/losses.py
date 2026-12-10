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


class CombinedLoss(nn.Module):
    """
    Weighted sum of :class:`DiceLoss` (region overlap, robust to class imbalance) and
    :class:`FocalLoss` (pixel level, emphasises hard pixels).
    """

    def __init__(self, eps: float = 1e-6, gamma: float = 2.0, dice_weight: float = 0.5,
                 focal_weight: float = 0.5) -> None:
        """
        :param eps: Numerical-stability constant for the Dice part.
        :param gamma: Focusing parameter for the focal part.
        :param dice_weight: Weight of the Dice loss in the sum.
        :param focal_weight: Weight of the focal loss in the sum.
        """
        super().__init__()
        self.dice_loss: DiceLoss = DiceLoss(eps=eps)
        self.focal_loss: FocalLoss = FocalLoss(gamma=gamma)
        self.dice_weight: float = dice_weight
        self.focal_weight: float = focal_weight

    def forward(self, predictions: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        :param predictions: Logits of shape (B, C, H, W).
        :param mask: Integer labels of shape (B, 1, H, W) or (B, H, W).
        :return: Scalar loss.
        """
        if mask.ndim == 4 and mask.shape[1] == 1:
            mask = mask.squeeze(1)
        dice: torch.Tensor = self.dice_loss(predictions, mask)
        focal: torch.Tensor = self.focal_loss(predictions, mask)
        return self.dice_weight * dice + self.focal_weight * focal
