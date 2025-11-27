import torch


def dice_score_binary(y_pred: torch.Tensor,
               y_true: torch.Tensor,
               threshold: float = 0.5,
               eps: float = 1e-6) -> torch.Tensor:
    """

    :param y_pred:
    :param y_true:
    :param threshold:
    :param eps:
    :return:
    """

    if y_pred.dtype != torch.bool:
        y_pred = torch.sigmoid(y_pred)

    y_pred_bin = (y_pred > threshold).float()
    y_pred_flat = y_pred_bin.view(y_pred_bin.size(0), -1)
    y_true_flat = y_true.view(y_true.size(0), -1)

    intersection = (y_true_flat * y_true_flat).sum(dim=1)
    union = y_pred_flat.sum(dim=1) + y_true_flat.sum(dim=1)

    dice = (2. * intersection + eps) / (union + eps)
    return dice.mean()


def dice_score_multiclass(y_pred: torch.Tensor,
                          y_true: torch.Tensor,
                          num_classes: int,
                          eps: float = 1e-6) -> torch.Tensor:
    """


    :param y_pred:
    :param y_true:
    :param num_classes:
    :param eps:
    :return:
    """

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


def iou_score_binary(y_pred: torch.Tensor,
                     y_true: torch.Tensor,
                     threshold: float = 0.5,
                     eps: float = 1e-6) -> torch.Tensor:
    """

    :param y_pred:
    :param y_true:
    :param threshold:
    :param eps:
    :return:
    """

    if y_pred.dtype != torch.bool:
        y_pred = torch.sigmoid(y_pred)

    y_pred_bin = (y_pred > threshold).float()

    y_pred_flat = y_pred_bin.view(y_pred_bin.size(0), -1)
    y_true_flat = y_true.view(y_true.size(0), -1)

    intersection = (y_true_flat * y_true_flat).sum(dim=1)
    union = y_pred_flat.sum(dim=1) + y_true_flat.sum(dim=1) - intersection

    iou = (intersection + eps) / (union + eps)
    return iou.mean()


def iou_score_multiclass(y_pred: torch.Tensor,
                         y_true: torch.Tensor,
                         num_classes: int,
                         eps: float = 1e-6) -> torch.Tensor:
    """

    :param y_pred:
    :param y_true:
    :param num_classes:
    :param eps:
    :return:
    """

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


def get_metric(name: str):
    """

    :param name:
    :return:
    """
    name = name.lower()
    if name == "dice_score_binary":
        return dice_score_binary
    elif name == "dice_score_multiclass":
        return dice_score_multiclass
    elif name == "iou_score_binary":
        return iou_score_binary
    elif name == "iou_score_multiclass":
        return iou_score_multiclass
    else:
        raise ValueError(f"Unknown metric: {name}")
