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

        if y_pred.shape[1] > 1:                                                 # True if number of classes is greater than 1
            y_pred = F.softmax(y_pred, dim=1)                                   # Apply softmax for classes layer
            y_true = F.one_hot(y_true.long(), num_classes=y_pred.shape[1])      # Transform y_pred to one hot encoding
            y_true = y_true.permute(0, 3, 1, 2).float()                         # Change order of layers, put number of classes in second place
        else:                                                                   # True if there are only 2 classes
            y_pred = torch.sigmoid(y_pred)                                      # Apply sigmoid to predictions
            if y_true.ndim == 3:                                                # True if y_true tensor is three-dimensional
                y_true = y_true.unsqueeze(1)                                    # Change it into four-dimensional tensor - squeeze dimension at index 1

        y_pred = y_pred.contiguous().view(y_pred.size(0), y_pred.size(1), -1)   # Flattening y_pred tensor from (B, C, H, W) to (B, C, H*W)
        y_true = y_true.contiguous().view(y_true.size(0), y_true.size(1), -1)   # Flattening y_true tensor from (B, C, H, W) to (B, C, H*W)

        intersection = (y_pred * y_true).sum(dim=-1)
        union = y_pred.sum(dim=-1) + y_true.sum(dim=-1)

        dice = (2. * intersection + self.smooth) / (union + self.smooth)
        dice_loss = 1 - dice.mean()
        return dice_loss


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
