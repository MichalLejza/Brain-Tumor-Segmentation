from collections.abc import Callable
from typing import Any

import numpy as np
import torch
from scipy.ndimage import binary_erosion, distance_transform_edt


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


def surface_distances(
    predicted_region: np.ndarray,
    true_region: np.ndarray,
    spacing: tuple[float, float],
    max_distance: float,
) -> list[float]:
    """
    Symmetric surface distances between two binary masks of one class in one image.

    :param predicted_region: Boolean (H, W) mask of the predicted class.
    :param true_region: Boolean (H, W) mask of the ground-truth class.
    :param spacing: Pixel spacing (dy, dx) in physical units.
    :param max_distance: Penalty used when only one mask contains the class.
    :return: Distances from each surface pixel to the other mask; [] when the class is absent
             from both masks, [max_distance] when it is present in only one.
    """
    if not predicted_region.any() and not true_region.any():
        return []
    if not predicted_region.any() or not true_region.any():
        return [max_distance]

    neighbourhood: np.ndarray = np.ones((3, 3), dtype=bool)
    predicted_surface: np.ndarray = predicted_region ^ binary_erosion(predicted_region, neighbourhood, border_value=0)
    true_surface: np.ndarray = true_region ^ binary_erosion(true_region, neighbourhood, border_value=0)

    distance_to_true: np.ndarray = distance_transform_edt(~true_region, sampling=spacing)
    distance_to_predicted: np.ndarray = distance_transform_edt(~predicted_region, sampling=spacing)
    distances: np.ndarray = np.concatenate([distance_to_true[predicted_surface], distance_to_predicted[true_surface]])
    return distances.tolist()


def hd95(
    predictions: torch.Tensor,
    mask: torch.Tensor,
    num_classes: int,
    spacing: tuple[float, float] = (1.0, 1.0),
) -> dict[str, Any]:
    """
    95th percentile Hausdorff distance per class.

    Surface distances of all images in the batch are pooled per class before taking the
    percentile. A class missing from both prediction and ground truth everywhere scores 0;
    a class present on only one side gets the image diagonal as penalty.

    :param predictions: Model logits of shape (B, C, H, W).
    :param mask: Ground-truth labels of shape (B, 1, H, W) or (B, H, W).
    :param num_classes: Number of classes.
    :param spacing: Pixel spacing (dy, dx); the default assumes 1.0 in both directions.
    :return: dict("per_class": {class_index: hd95, ...}, "mean": mean over classes)
    """
    predicted_labels: np.ndarray = torch.argmax(predictions, dim=1).cpu().numpy()
    true_labels: np.ndarray = mask.reshape(predicted_labels.shape).cpu().numpy()
    batch_size, height, width = predicted_labels.shape
    max_distance: float = float(np.hypot(max(height - 1, 1) * spacing[0], max(width - 1, 1) * spacing[1]))

    per_class: dict[int, float] = {}
    for class_index in range(num_classes):
        class_distances: list[float] = []
        for sample_index in range(batch_size):
            class_distances += surface_distances(
                predicted_labels[sample_index] == class_index,
                true_labels[sample_index] == class_index,
                spacing,
                max_distance,
            )
        per_class[class_index] = float(np.percentile(class_distances, 95)) if class_distances else 0.0

    return {"per_class": per_class, "mean": float(np.mean(list(per_class.values())))}


def brats_regions() -> dict[str, tuple[int, ...]]:
    """
    BraTS evaluation regions built from the label classes
    (1 = non-enhancing tumor core, 2 = edema, 3 = enhancing tumor).
    """
    return {
        "WT": (1, 2, 3),  # whole tumor
        "TC": (1, 3),     # tumor core
        "ET": (3,),       # enhancing tumor
    }


def brats_region_dice(
    prediction: np.ndarray | torch.Tensor,
    target: np.ndarray | torch.Tensor,
    regions: dict[str, tuple[int, ...]] | None = None,
) -> dict[str, Any]:
    """
    Dice score for the BraTS tumor regions, computed over the whole input at once.

    Unlike :func:`dice_score`, this metric:
      - ignores the background (only tumor regions are scored),
      - is meant for a whole patient volume (all slices stacked), not a single slice,
      - follows the BraTS convention for empty regions: 1.0 if both prediction and target
        are empty, 0.0 if only one of them is.

    :param prediction: Integer label map of any shape, e.g. (D, H, W) for one patient.
    :param target: Ground-truth label map with the same shape as `prediction`.
    :param regions: Mapping region name -> labels forming the region; defaults to :func:`brats_regions`.
    :return: dict("per_class": {region_name: dice, ...}, "mean": mean over regions)
    :raises ValueError: If shapes differ.
    """
    predicted_labels: torch.Tensor = torch.as_tensor(prediction).long()
    true_labels: torch.Tensor = torch.as_tensor(target).long()
    if predicted_labels.shape != true_labels.shape:
        raise ValueError(
            f"Shape mismatch: prediction {tuple(predicted_labels.shape)} vs target {tuple(true_labels.shape)}"
        )

    per_region: dict[str, float] = {}
    for region_name, labels in (regions if regions is not None else brats_regions()).items():
        label_tensor: torch.Tensor = torch.tensor(labels)
        predicted_region: torch.Tensor = torch.isin(predicted_labels, label_tensor)
        true_region: torch.Tensor = torch.isin(true_labels, label_tensor)

        region_pixel_count: int = int(predicted_region.sum() + true_region.sum())
        overlap: int = int((predicted_region & true_region).sum())
        per_region[region_name] = 1.0 if region_pixel_count == 0 else 2.0 * overlap / region_pixel_count

    return {"per_class": per_region, "mean": float(np.mean(list(per_region.values())))}


def get_metric(name: str) -> Callable[..., dict[str, Any]]:
    """
    Look up a metric function by its config name (case-insensitive).

    :raises ValueError: If the name is unknown.
    """
    metrics_by_name: dict[str, Callable[..., dict[str, Any]]] = {
        "dice_score": dice_score,
        "iou_score": iou_score,
        "recall": recall,
        "precision": precision,
        "specificity": specificity,
        "hd95": hd95,
    }
    metric_name: str = name.lower()
    if metric_name not in metrics_by_name:
        raise ValueError(f"Unknown metric: {metric_name}")
    return metrics_by_name[metric_name]
