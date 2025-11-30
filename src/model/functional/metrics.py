import numpy as np
import torch
from scipy.spatial.distance import directed_hausdorff


def dice_score(y_pred: torch.Tensor,
               y_true: torch.Tensor,
               num_classes: int,
               eps: float = 1e-6) -> torch.Tensor:

    y_pred_labels = torch.argmax(y_pred, dim=1)

    dice_per_class = []
    for c in range(num_classes):
        pred_c = (y_pred_labels == c).float()
        true_c = (y_true == c).float()

        pred_flat = pred_c.view(pred_c.size(0), -1)
        true_flat = true_c.view(true_c.size(0), -1)

        intersection = (pred_flat * true_flat).sum(dim=1)
        union = pred_flat.sum(dim=1) + true_flat.sum(dim=1)

        dice = (2. * intersection + eps) / (union + eps)
        dice_per_class.append(dice.mean())

    return torch.stack(dice_per_class).mean()



def iou_score(y_pred: torch.Tensor,
              y_true: torch.Tensor,
              num_classes: int,
              eps: float = 1e-6) -> torch.Tensor:

    y_pred_labels = torch.argmax(y_pred, dim=1)

    iou_per_class = []
    for c in range(num_classes):
        pred_c = (y_pred_labels == c).float()
        true_c = (y_true == c).float()

        pred_flat = pred_c.view(pred_c.size(0), -1)
        true_flat = true_c.view(true_c.size(0), -1)

        intersection = (pred_flat * true_flat).sum(dim=1)
        union = pred_flat.sum(dim=1) + true_flat.sum(dim=1) - intersection
        iou = (intersection + eps) / (union + eps)
        iou_per_class.append(iou.mean())

    return torch.stack(iou_per_class).mean()


def recall(y_pred: torch.Tensor,
           y_true: torch.Tensor,
           num_classes: int,
           eps: float = 1e-6) -> torch.Tensor:

    y_pred_labels = torch.argmax(y_pred, dim=1)
    recall_per_class = []
    for c in range(num_classes):
        pred_c = (y_pred_labels == c).float()
        true_c = (y_true == c).float()

        pred_flat = pred_c.view(pred_c.size(0), -1)
        true_flat = true_c.view(true_c.size(0), -1)

        tp = (pred_flat * true_flat).sum(dim=1)
        fn = ((1 - pred_flat) * true_flat).sum(dim=1)

        recall_value = (tp + eps) / (tp + fn + eps)
        recall_per_class.append(recall_value.mean())

    return torch.stack(recall_per_class).mean()


def specificity(y_pred: torch.Tensor,
               y_true: torch.Tensor,
               num_classes: int,
              eps: float = 1e-6) -> torch.Tensor:

    y_pred_labels = torch.argmax(y_pred, dim=1)

    specificity_per_class = []
    for c in range(num_classes):
        pred_c = (y_pred_labels == c).float()
        true_c = (y_true == c).float()

        pred_flat = pred_c.view(pred_c.size(0), -1)
        true_flat = true_c.view(true_c.size(0), -1)

        fp = (pred_flat * (1 - true_flat)).sum(dim=1)
        tn = ((1 - pred_flat) * (1 - true_flat)).sum(dim=1)

        specificity_value = (tn +  eps) / (tn + fp + eps)
        specificity_per_class.append(specificity_value.mean())

    return torch.stack(specificity_per_class).mean()

def hd95(y_pred: torch.Tensor,
         y_true: torch.Tensor,
         num_classes: int) -> torch.Tensor:

    y_pred_labels = torch.argmax(y_pred, dim=1)

    hd95_per_class = []
    for c in range(num_classes):
        pred_c = (y_pred_labels == c).cpu().numpy()
        true_c = (y_true == c).cpu().numpy()

        distances = []

        for i in range(pred_c.shape[0]):
            pred_points = np.argwhere(pred_c[i] > 0)
            true_points = np.argwhere(true_c[i] > 0)

            if len(pred_points) == 0 or len(true_points) == 0:
                continue

            d1 = directed_hausdorff(pred_points, true_points)[0]
            d2 = directed_hausdorff(true_points, pred_points)[0]

            hd = max(d1, d2)
            distances.append(hd)

        if len(distances) == 0:
            hd95_per_class.append(torch.tensor(0.0))
        else:
            hd95_value = np.percentile(distances, 95)
            hd95_per_class.append(torch.tensor(hd95_value))

    return torch.stack(hd95_per_class).mean().float()


def get_metric(name: str):
    """

    :param name:
    :return:
    """
    name = name.lower()
    if name == "dice_score":
        return dice_score
    elif name == "iou_score":
        return iou_score
    elif name == "specificity":
        return specificity
    elif name == "hd95":
        return hd95
    elif name == "recall":
        return recall
    else:
        raise ValueError(f"Unknown metric: {name}")


def get_perfect_tensors():
    num_classes = 5
    height, width = 218, 182

    y_true = torch.randint(low=0, high=num_classes, size=(1, height, width))
    y_pred_labels = torch.nn.functional.one_hot(y_true, num_classes=num_classes).permute(0, 3, 1, 2)

    return y_true, y_pred_labels, num_classes


def get_random_tensors(noise_value: int):
    num_classes = 5
    height, width = 218, 182

    y_true = torch.randint(low=0, high=num_classes, size=(1, height, width))
    y_pred_labels = torch.nn.functional.one_hot(y_true, num_classes=num_classes).permute(0, 3, 1, 2)

    noise = torch.randint(low=0, high=100, size=(1, num_classes, height, width))
    mask_noise = noise < noise_value

    y_pred_labels[mask_noise] = torch.randint(
        low=0, high=num_classes,
        size=y_pred_labels[mask_noise].shape
    )

    return y_true, y_pred_labels, num_classes
