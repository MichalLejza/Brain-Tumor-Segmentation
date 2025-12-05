import torch
import torch.nn as nn
import torch.nn.functional as F


class GeneralizedDiceLoss(nn.Module):
    def __init__(self, eps=1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, pred, target):
        """
        pred: (B, C, H, W) logits
        target: (B, H, W) int labels
        """
        num_classes = pred.shape[1]
        pred_soft = F.softmax(pred, dim=1)

        # one-hot: (B, C, H, W)
        target_one_hot = F.one_hot(target, num_classes).permute(0, 3, 1, 2).float()

        dice_per_class = []

        for c in range(1, num_classes):  # <-- ignore background class 0
            pred_c = pred_soft[:, c]
            target_c = target_one_hot[:, c]

            intersection = (pred_c * target_c).sum()
            union = pred_c.sum() + target_c.sum()

            dice = (2 * intersection + self.eps) / (union + self.eps)
            dice_per_class.append(1 - dice)

        return torch.mean(torch.stack(dice_per_class))


class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0):
        super().__init__()
        self.gamma = gamma

    def forward(self, pred, target):
        logpt = F.cross_entropy(pred, target, reduction='none')
        pt = torch.exp(-logpt)
        focal = (1 - pt) ** self.gamma * logpt
        return focal.mean()


class CombinedLoss(nn.Module):
    def __init__(self, gamma=2.0, dice_weight=0.5, focal_weight=0.5):
        super().__init__()
        self.dice = GeneralizedDiceLoss()
        self.focal = FocalLoss(gamma=gamma)
        self.dice_weight = dice_weight
        self.focal_weight = focal_weight

    def forward(self, pred, target):
        target = target.squeeze(1)
        loss_dice = self.dice(pred, target)
        loss_focal = self.focal(pred, target)
        return self.dice_weight * loss_dice + self.focal_weight * loss_focal
