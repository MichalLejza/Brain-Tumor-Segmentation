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
        target: (B, H, W) integer labels
        """
        num_classes = pred.shape[1]

        pred_soft = F.softmax(pred, dim=1)

        target_one_hot = F.one_hot(target, num_classes=num_classes)
        target_one_hot = target_one_hot.permute(0, 3, 1, 2).float()

        w = 1.0 / (target_one_hot.sum(dim=(0, 2, 3)) + self.eps)  # (C,)

        intersection = (pred_soft * target_one_hot).sum(dim=(0, 2, 3))
        union = pred_soft.sum(dim=(0, 2, 3)) + target_one_hot.sum(dim=(0, 2, 3))

        dice = (2.0 * intersection + self.eps) / (union + self.eps)
        gdice = 1.0 - torch.sum(w * dice) / torch.sum(w)

        return gdice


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
