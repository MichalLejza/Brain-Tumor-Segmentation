import torch
import torch.nn as nn
import torch.nn.functional as F


class GeneralizedDiceLoss(nn.Module):
    def __init__(self, eps: float = 1e-6):
        """
        Generalized Dice Loss.

        - Ignores background class (class index 0).
        - Applies inverse class-volume weighting to compensate for class imbalance.
        - Operates on softmax probabilities and one-hot encoded ground truth.

        :param eps: Small constant for numerical stability.
        """
        super().__init__()
        self.eps: float = eps

    def forward(self, predictions: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        Compute Generalized Dice Loss.

        :param predictions: Raw logits of shape (B, C, H, W).
        :param mask: Integer labels of shape (B, 1, H, W), with values in [0, C-1].

        :return: Scalar loss value (torch.Tensor).
        """
        batch_size, num_classes, height, width = predictions.shape

        # Convert logits to probabilities
        pred_probs: torch.Tensor = F.softmax(predictions, dim=1)

        # One-hot encoding of ground truth: (B, C, H, W)
        target_one_hot: torch.Tensor = F.one_hot(mask, num_classes=num_classes).permute(0, 3, 1, 2).float()

        # Ignore background (class 0)
        pred_foreground: torch.Tensor = pred_probs[:, 1:, ...]
        target_foreground: torch.Tensor = target_one_hot[:, 1:, ...]

        # Class weights = inverse class volumes
        class_weights: torch.Tensor = 1.0 / (target_foreground.sum(dim=(0, 2, 3)) + self.eps)

        # Dice numerator and denominator per class
        intersection: torch.Tensor = (pred_foreground * target_foreground).sum(dim=(0, 2, 3))
        union: torch.Tensor = pred_foreground.sum(dim=(0, 2, 3)) + target_foreground.sum(dim=(0, 2, 3))

        dice_score_per_class: torch.Tensor = (2.0 * intersection + self.eps) / (union + self.eps)

        # Weighted generalized dice
        generalized_dice_loss: torch.Tensor = 1.0 - ((class_weights * dice_score_per_class).sum() / (class_weights.sum() + self.eps))

        return generalized_dice_loss


class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0):
        """
        Focal Loss for multiclass segmentation.

        Reduces the relative loss for well-classified pixels and focuses training
        on hard examples.

        :param gamma: Focusing parameter. Higher gamma increases emphasis on hard pixels.
        """
        super().__init__()
        self.gamma: float = gamma

    def forward(self, predictions: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        :param predictions: (B, C, H, W) raw logits.
        :param mask: (B, H, W) integer labels.

        :return: Scalar focal loss.
        """
        # Standard cross-entropy per pixel
        ce_loss: torch.Tensor = F.cross_entropy(predictions, mask, reduction="none")

        # Convert cross-entropy to probability term
        pt: torch.Tensor = torch.exp(-ce_loss)

        focal_loss: torch.Tensor = (1 - pt) ** self.gamma * ce_loss

        return focal_loss.mean()



class CombinedLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, dice_weight: float = 0.5, focal_weight: float = 0.5):
        """
        Weighted combination of Generalized Dice Loss and Focal Loss.

        :param gamma: Gamma parameter for FocalLoss.
        :param dice_weight: Weight of GeneralizedDiceLoss in the final sum.
        :param focal_weight: Weight of FocalLoss in the final sum.
        """
        super().__init__()
        self.dice_loss = GeneralizedDiceLoss()
        self.focal_loss = FocalLoss(gamma=gamma)
        self.dice_weight: float = dice_weight
        self.focal_weight: float = focal_weight

    def forward(self, predictions: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        :param predictions: (B, C, H, W) logits.
        :param mask: (B, 1, H, W) or (B, H, W) integer labels.

        :return: Weighted combined loss.
        """

        if mask.ndim == 4 and mask.shape[1] == 1:
            mask = mask.squeeze(1)

        loss_dice: torch.Tensor = self.dice_loss(predictions, mask)
        loss_focal: torch.Tensor = self.focal_loss(predictions, mask)

        return self.dice_weight * loss_dice + self.focal_weight * loss_focal
