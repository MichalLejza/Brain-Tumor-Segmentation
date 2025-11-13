import torch
import torch.nn.functional as F
import torch.nn as nn


class DiceLoss(nn.Module):
    def __init__(self, smooth: float = 1e-6):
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
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.smooth = smooth
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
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


if __name__ == '__main__':
    loss_fn = DiceLoss()

    print("===== TEST BINARY =====")
    true = torch.randint(0, 2, (1, 4, 4)).float()
    pred = torch.randn(1, 1, 4, 4)
    print("Binary loss:", loss_fn(pred, true).item())

    print("\n===== TEST MULTICLASS =====")
    true = torch.randint(0, 3, (1, 4, 4))       # labels (B,H,W)
    pred = torch.randn(1, 3, 4, 4)              # logits (B,C,H,W)
    print("Multiclass loss:", loss_fn(pred, true).item())
    # Przykład 1: idealne dopasowanie (loss powinien być ≈ 0)

    y_true = torch.randint(0, 2, (1, 1, 4, 4)).float()
    y_pred = y_true.clone()  # idealna predykcja
    loss_fn = DiceLoss()
    loss = loss_fn(y_pred, y_true)
    print("Przykład 1 — idealne dopasowanie:")
    print("y_true =\n", y_true)
    print("loss =", loss.item())
    print()

    # Przykład 2: całkowicie losowa predykcja
    y_pred = torch.randn(1, 1, 4, 4)  # surowe logity
    loss = loss_fn(y_pred, y_true)
    print("Przykład 2 — losowe predykcje:")
    print("loss =", loss.item())
    print()

    # Przykład 3: multiclass segmentation (np. 3 klasy)
    y_true = torch.randint(0, 3, (1, 4, 4))  # B,H,W
    y_pred = torch.randn(1, 3, 4, 4)         # B,C,H,W
    loss = loss_fn(y_pred, y_true)
    print("Przykład 3 — multiclass:")
    print("loss =", loss.item())