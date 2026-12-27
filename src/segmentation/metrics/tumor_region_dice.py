from typing import Any

import numpy as np
import torch

from segmentation.brats.tumor_labels import brats_regions


def brats_region_dice(
    prediction: np.ndarray | torch.Tensor,
    target: np.ndarray | torch.Tensor,
    regions: dict[str, tuple[int, ...]] | None = None,
) -> dict[str, Any]:
    """
    Dice score for the BraTS tumor regions, computed over the whole input at once.

    Unlike :func:`segmentation.metrics.dice_score`, this metric:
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
