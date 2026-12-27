import torch
from torch import nn

from segmentation.training.losses.dice import DiceLoss
from segmentation.training.losses.focal import FocalLoss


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
