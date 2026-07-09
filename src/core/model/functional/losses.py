import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """
    Dice loss for multi-class semantic segmentation.
    Computes Dice loss on softmax probabilities, Ignores the background class (assumed to be class index 0),
    Computes a single value by averaging per-class losses over foreground classes.
    """

    def __init__(self, eps: float = 1e-6):
        """
        Initialize DiceLoss.

        :param eps: Small constant for numerical stability.
        """

        super().__init__()
        self.eps: float = eps

    def forward(self, predictions: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        Compute Dice Loss.

        :param predictions: Model predictions, tensor of shape (B, C, H, W).
        :param mask: Integer labels of shape (B, 1, H, W), with values in [0, C-1].
        :return: Scalar loss value (torch.Tensor).
        """

        batch_size, num_classes, height, width = predictions.shape

        # Convert logits to probabilities
        pred_probs: torch.Tensor = F.softmax(predictions, dim=1)

        # One-hot encoding of ground truth: (B, C, H, W)
        target_one_hot: torch.Tensor = F.one_hot(mask, num_classes=num_classes).permute(0, 3, 1, 2).float()

        dice_per_class: list[torch.Tensor] = []

        # Ignore background class (index 0) and compute Dice for other classes
        for class_idx in range(1, num_classes):
            # Select probability map and one-hot mask for the given class: (B, H, W)
            prediction_class = pred_probs[:, class_idx]
            mask_class = target_one_hot[:, class_idx]

            intersection: torch.Tensor = (prediction_class * mask_class).sum()
            union: torch.Tensor = prediction_class.sum() + mask_class.sum()

            # Dice coefficient for the class, then convert to loss (1 - Dice)
            dice = (2.0 * intersection + self.eps) / (union + self.eps)
            dice_per_class.append(1 - dice)

        return torch.mean(torch.stack(dice_per_class))


class FocalLoss(nn.Module):
    """
    Focal loss for multi-class semantic segmentation. It is a modification of
    cross-entropy loss that down-weights well-classified pixels and focuses on
    hard examples. It is especially useful for class-imbalanced segmentation tasks.
    """

    def __init__(self, gamma: float = 2.0):
        """
        Focal Loss constructor.

        :param gamma: Focusing parameter. Higher gamma increases emphasis on hard pixels.
        """

        super().__init__()
        self.gamma: float = gamma

    def forward(self, predictions: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        Compute the focal loss.

        :param predictions: (B, C, H, W) raw logits.
        :param mask: (B, H, W) integer labels.
        :return: Scalar focal loss.
        """

        # Standard cross-entropy per pixel
        cross_entropy: torch.Tensor = F.cross_entropy(predictions, mask, reduction="none")

        # Convert cross-entropy to probability term
        probability_term: torch.Tensor = torch.exp(-cross_entropy)
        focal_loss: torch.Tensor = (1 - probability_term) ** self.gamma * cross_entropy

        return focal_loss.mean()


class CombinedLoss(nn.Module):
    """
    This loss function linearly combines two different loss functions:

    - Dice loss, which focuses on overlap between prediction and ground truth
      and is robust to class imbalance at the region level.

    - Focal loss, which emphasizes hard-to-classify pixels and down-weights
      easy examples at the pixel level.
    """

    def __init__(self, eps: float = 1e-6, gamma: float = 2.0, dice_weight: float = 0.5, focal_weight: float = 0.5):
        """
        CombinedLoss constructor.

        :param eps: Small constant for numerical stability.
        :param gamma: Gamma parameter for FocalLoss.
        :param dice_weight: Weight of GeneralizedDiceLoss in the final sum.
        :param focal_weight: Weight of FocalLoss in the final sum.
        """

        super().__init__()
        self.dice_loss = DiceLoss(eps=eps)
        self.focal_loss = FocalLoss(gamma=gamma)
        self.dice_weight: float = dice_weight
        self.focal_weight: float = focal_weight

    def forward(self, predictions: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        Compute the weighted combined loss.

        :param predictions: Tensor of shape (B, C, H, W), model predictions.
        :param mask: (B, 1, H, W) or (B, H, W) integer labels.
        :return: Weighted combined loss.
        """

        if mask.ndim == 4 and mask.shape[1] == 1:
            mask = mask.squeeze(1)

        loss_dice: torch.Tensor = self.dice_loss(predictions, mask)
        loss_focal: torch.Tensor = self.focal_loss(predictions, mask)

        return self.dice_weight * loss_dice + self.focal_weight * loss_focal
