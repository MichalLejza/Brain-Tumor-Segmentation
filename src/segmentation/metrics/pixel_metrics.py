from typing import Any

import torch


def confusion_counts(predictions: torch.Tensor, mask: torch.Tensor, num_classes: int) -> dict[str, torch.Tensor]:
    """
    Count true/false positives/negatives per sample and per class.

    :param predictions: Model logits of shape (B, C, H, W); the argmax over C is the prediction.
    :param mask: Ground-truth labels of shape (B, 1, H, W) or (B, H, W).
    :param num_classes: Number of classes to count.
    :return: {"tp", "fp", "fn", "tn"}, each a float tensor of shape (B, num_classes).
    """
    batch_size: int = predictions.shape[0]
    classes: torch.Tensor = torch.arange(num_classes, device=predictions.device)
    predicted_labels: torch.Tensor = torch.argmax(predictions, dim=1).reshape(batch_size, -1, 1)
    true_labels: torch.Tensor = mask.reshape(batch_size, -1, 1)

    # One-hot via comparison (B, pixels, C); labels outside [0, num_classes) simply match no class.
    predicted_one_hot: torch.Tensor = (predicted_labels == classes).float()
    true_one_hot: torch.Tensor = (true_labels == classes).float()

    return {
        "tp": (predicted_one_hot * true_one_hot).sum(dim=1),
        "fp": (predicted_one_hot * (1 - true_one_hot)).sum(dim=1),
        "fn": ((1 - predicted_one_hot) * true_one_hot).sum(dim=1),
        "tn": ((1 - predicted_one_hot) * (1 - true_one_hot)).sum(dim=1),
    }


def summarize_per_class(scores: torch.Tensor) -> dict[str, Any]:
    """
    Average per-sample scores over the batch, per class and overall.

    :param scores: Tensor of shape (B, C) with one score per sample and class.
    :return: dict("per_class": {class_index: batch-mean score, ...}, "mean": mean over classes)
    """
    class_means: torch.Tensor = scores.mean(dim=0)
    per_class: dict[int, float] = {class_index: value.item() for class_index, value in enumerate(class_means)}
    return {"per_class": per_class, "mean": class_means.mean().item()}


def dice_score(predictions: torch.Tensor, mask: torch.Tensor, num_classes: int, eps: float = 1e-6) -> dict[str, Any]:
    """Dice = 2TP / (2TP + FP + FN) per class. See :func:`confusion_counts` for input shapes."""
    counts: dict[str, torch.Tensor] = confusion_counts(predictions, mask, num_classes)
    true_positives: torch.Tensor = counts["tp"]
    return summarize_per_class((2 * true_positives + eps) / (2 * true_positives + counts["fp"] + counts["fn"] + eps))


def iou_score(predictions: torch.Tensor, mask: torch.Tensor, num_classes: int, eps: float = 1e-6) -> dict[str, Any]:
    """IoU = TP / (TP + FP + FN) per class. See :func:`confusion_counts` for input shapes."""
    counts: dict[str, torch.Tensor] = confusion_counts(predictions, mask, num_classes)
    return summarize_per_class((counts["tp"] + eps) / (counts["tp"] + counts["fp"] + counts["fn"] + eps))


def recall(predictions: torch.Tensor, mask: torch.Tensor, num_classes: int, eps: float = 1e-6) -> dict[str, Any]:
    """Recall = TP / (TP + FN) per class. See :func:`confusion_counts` for input shapes."""
    counts: dict[str, torch.Tensor] = confusion_counts(predictions, mask, num_classes)
    return summarize_per_class((counts["tp"] + eps) / (counts["tp"] + counts["fn"] + eps))


def precision(predictions: torch.Tensor, mask: torch.Tensor, num_classes: int, eps: float = 1e-6) -> dict[str, Any]:
    """Precision = TP / (TP + FP) per class. See :func:`confusion_counts` for input shapes."""
    counts: dict[str, torch.Tensor] = confusion_counts(predictions, mask, num_classes)
    return summarize_per_class((counts["tp"] + eps) / (counts["tp"] + counts["fp"] + eps))


def specificity(predictions: torch.Tensor, mask: torch.Tensor, num_classes: int, eps: float = 1e-6) -> dict[str, Any]:
    """Specificity = TN / (TN + FP) per class. See :func:`confusion_counts` for input shapes."""
    counts: dict[str, torch.Tensor] = confusion_counts(predictions, mask, num_classes)
    return summarize_per_class((counts["tn"] + eps) / (counts["tn"] + counts["fp"] + eps))
