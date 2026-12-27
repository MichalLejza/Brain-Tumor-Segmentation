from typing import Any

import numpy as np
import torch
from scipy.ndimage import binary_erosion, distance_transform_edt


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
