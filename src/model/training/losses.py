import torch
import torch.nn.functional as F
import torch.nn as nn


class DiceLoss(nn.Module):
    def __init__(self, smooth: float = 1e-6):
        """

        :param smooth:
        """
        super().__init__()
        self.smooth = smooth

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        """

        :param y_pred: Torch tensor that represents output of model
        :param y_true: Segmentation mask as torch tensor
        :return: Value of loss
        """
        if y_true.ndim == 4 and y_true.size(1) == 1:
            y_true = y_true.squeeze(1)

        num_classes = y_pred.size(1)
        y_pred = torch.softmax(y_pred, dim=1)

        dice_sum = torch.tensor(0.0, device=y_pred.device)

        for c in range(num_classes):
            pred_c = y_pred[:, c]        # (B,H,W)
            true_c = (y_true == c).float()  # (B,H,W)

            intersection = (pred_c * true_c).sum()
            union = pred_c.sum() + true_c.sum()

            dice_c = (2 * intersection + self.smooth) / (union + self.smooth)
            dice_sum += dice_c

        dice_mean = dice_sum / num_classes
        return 1 - dice_mean


class DiceBCELoss(nn.Module):
    def __init__(self, alpha: float = 0.7, beta: float = 0.3, smooth: float = 1e-6):
        """

        :param alpha:
        :param beta:
        :param smooth:
        """
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.smooth = smooth
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        """

        :param y_pred:
        :param y_true:
        :return:
        """

        print(y_pred.size())
        print(y_true.size())
        if y_true.ndim == 3:
            y_true = y_true.unsqueeze(1)

        bce_loss = self.bce(y_pred, y_true)

        y_pred = torch.sigmoid(y_pred)
        y_pred_ = y_pred.view(y_pred.size(0), -1)
        y_true = y_true.view( y_true.size(0), -1)

        intersection = (y_pred * y_true).sum(1)
        union = y_pred.sum(1)+y_true.sum(1)

        dice = (2. * intersection + self.smooth) / (union + self.smooth)
        dice_loss = 1 - dice.mean()

        total_loss = self.alpha * bce_loss + self.beta * dice_loss
        return total_loss
