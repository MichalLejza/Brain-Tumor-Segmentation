import numpy as np
import torch
from scipy.ndimage import binary_erosion, distance_transform_edt


def dice_score(predictions: torch.Tensor, mask: torch.Tensor, num_classes: int, eps: float = 1e-6) -> dict:
    """
    Computes the Dice Score for each class separately and the global mean Dice.

    Dice formula: Dice = (2 * TP) / (2 * TP + FP + FN)

    :param predictions: PyTorch Tensor representing model output of shape (B, C, H, W)
    :param mask: PyTorch Tensor representing ground truth mask of shape (B, 1, H, W)
    :param num_classes: Number of classes
    :param eps: Epsilon - very small number to avoid division by zero
    :return: dict("per_class": {class_idx: dice_value, ...}, "mean": mean_dice)
    """
    # Convert predictions to predicted Labels (B, H, W)
    predictions_labels: torch.Tensor = torch.argmax(predictions, dim=1)

    dice_per_class: list[torch.Tensor] = []
    per_class_results: dict[int, float] = {}

    for class_idx in range(num_classes):
        # Binary masks for this class
        prediction_class: torch.Tensor = (predictions_labels == class_idx).float()
        mask_class: torch.Tensor = (mask == class_idx).float()

        # Flatten spatial dims to (B, H*W)
        predictions_flatten: torch.Tensor = prediction_class.view(prediction_class.size(0), -1)
        mask_flatten: torch.Tensor = mask_class.view(mask_class.size(0), -1)

        # Compute: intersection = TP, union = TP + FP + FN
        intersection: torch.Tensor = (predictions_flatten * mask_flatten).sum(dim=1)
        union: torch.Tensor = predictions_flatten.sum(dim=1) + mask_flatten.sum(dim=1)

        # Dice for each class and mean value of it
        dice: torch.Tensor = (2 * intersection + eps) / (union + eps)
        dice_mean: torch.Tensor = dice.mean()

        dice_per_class.append(dice_mean)
        per_class_results[class_idx] = dice_mean.item()

    mean_value = torch.stack(dice_per_class).mean()

    return {
        "per_class": per_class_results,
        "mean": mean_value.item()
    }


def iou_score(predictions: torch.Tensor, mask: torch.Tensor, num_classes: int, eps: float = 1e-6) -> dict:
    """
    Computes the Intersection-over-Union (IoU) score for each class separately
    and returns both the per-class IoU values and the overall mean IoU.

    IoU formula: IoU = TP / (TP + FP + FN)

    :param predictions: PyTorch Tensor representing model output of shape (B, C, H, W)
    :param mask: PyTorch Tensor representing ground truth mask of shape (B, 1, H, W)
    :param num_classes: Number of classes
    :param eps: Epsilon - very small number to avoid division by zero
    :return: dict("per_class": {class_idx: iou_value, ...}, "mean": mean_iou)
    """
    # Convert logits to predicted labels (B, H, W)
    predicted_labels: torch.Tensor = torch.argmax(predictions, dim=1)

    per_class_results: dict[int, float] = {}
    iou_per_class: list[torch.Tensor] = []

    for class_idx in range(num_classes):
        # Binary mask for this class (1 where class matches, else 0)
        predicted_class: torch.Tensor = (predicted_labels == class_idx).float()
        mask_class: torch.Tensor = (mask == class_idx).float()

        # Flatten spatial dimensions → shape (B, H*W)
        predicted_flat: torch.Tensor = predicted_class.view(predicted_class.size(0), -1)
        mask_flat: torch.Tensor = mask_class.view(mask_class.size(0), -1)

        # Compute: intersection = TP, union = TP + FP + FN
        intersection: torch.Tensor = (predicted_flat * mask_flat).sum(dim=1)
        union: torch.Tensor = (predicted_flat.sum(dim=1) + mask_flat.sum(dim=1) - intersection)

        # IoU for each item in batch, then averaged over batch
        iou_value: torch.Tensor = (intersection + eps) / (union + eps)
        iou_mean: torch.Tensor = iou_value.mean()

        iou_per_class.append(iou_mean)
        per_class_results[class_idx] = iou_mean.item()

    # Global mean across all classes
    mean_iou: torch.Tensor = torch.stack(iou_per_class).mean()

    return {
        "per_class": per_class_results,
        "mean": mean_iou.item()
    }


def recall(predictions: torch.Tensor, mask: torch.Tensor, num_classes: int, eps: float = 1e-6) -> dict:
    """
    Computes the Recall (Sensitivity, True Positive Rate) for each class and returns both per-class
    results and the overall mean Recall.

    Recall formula: Recall = TP / (TP + FN)

    :param predictions: PyTorch Tensor representing model output of shape (B, C, H, W)
    :param mask: PyTorch Tensor representing ground truth mask of shape (B, 1, H, W)
    :param num_classes: Number of classes
    :param eps: Epsilon - very small number to avoid division by zero
    :return: dict("per_class": {class_idx: recall_value, ...}, "mean": mean_recall)
    """
    # Convert logits → predicted class labels
    predicted_labels: torch.Tensor = torch.argmax(predictions, dim=1)  # (B, H, W)

    recall_values: list[torch.Tensor] = []
    per_class_results: dict[int, float] = {}

    for class_idx in range(num_classes):
        # Binary maps for this class
        predicted_class: torch.Tensor = (predicted_labels == class_idx).float()
        mask_class: torch.Tensor = (mask == class_idx).float()

        # Flatten spatial dimension → shape (B, H*W)
        predicted_flat: torch.Tensor = predicted_class.view(predicted_class.size(0), -1)
        mask_flat: torch.Tensor = mask_class.view(mask_class.size(0), -1)

        # True positives and false negatives
        tp: torch.Tensor = (predicted_flat * mask_flat).sum(dim=1)
        fn: torch.Tensor = ((1 - predicted_flat) * mask_flat).sum(dim=1)

        # Recall for each batch sample, then averaged
        recall_value: torch.Tensor = (tp + eps) / (tp + fn + eps)
        recall_mean: torch.Tensor = recall_value.mean()

        recall_values.append(recall_mean)
        per_class_results[class_idx] = recall_mean.item()

    # Mean recall across all classes
    mean_recall: torch.Tensor = torch.stack(recall_values).mean()

    return {
        "per_class": per_class_results,
        "mean": mean_recall.item()
    }


def specificity(predictions: torch.Tensor, mask: torch.Tensor, num_classes: int, eps: float = 1e-6) -> dict:
    """
    Computes Specificity (True Negative Rate) for each class and returns
    both per-class results and the mean Specificity.

    Specificity formula: Specificity = TN / (TN + FP)

    :param predictions: PyTorch Tensor representing model output of shape (B, C, H, W)
    :param mask: PyTorch Tensor representing ground truth mask of shape (B, 1, H, W)
    :param num_classes: Number of classes
    :param eps: Epsilon - very small number to avoid division by zero
    :return: dict("per_class": {class_idx: specificity_value, ...}, "mean": mean_specificity)
    """
    # Convert logits into predicted class labels
    predicted_labels: torch.Tensor = torch.argmax(predictions, dim=1)  # (B, H, W)

    specificity_values: list[torch.Tensor] = []
    per_class_results: dict[int, float] = {}

    for class_idx in range(num_classes):
        # Binary maps for selected class
        predicted_class: torch.Tensor = (predicted_labels == class_idx).float()
        mask_class: torch.Tensor = (mask == class_idx).float()

        # Flatten spatial dimension
        predicted_flat: torch.Tensor = predicted_class.view(predicted_class.size(0), -1)
        mask_flat: torch.Tensor = mask_class.view(mask_class.size(0), -1)

        # False positives and true negatives
        fp: torch.Tensor = (predicted_flat * (1 - mask_flat)).sum(dim=1)
        tn: torch.Tensor = ((1 - predicted_flat) * (1 - mask_flat)).sum(dim=1)

        # Specificity computation
        specificity_value: torch.Tensor = (tn + eps) / (tn + fp + eps)
        specificity_mean: torch.Tensor = specificity_value.mean()

        specificity_values.append(specificity_mean)
        per_class_results[class_idx] = specificity_mean.item()

    # Compute mean across all classes
    mean_specificity: torch.Tensor = torch.stack(specificity_values).mean()

    return {
        "per_class": per_class_results,
        "mean": mean_specificity.item()
    }


def precision(predictions: torch.Tensor, mask: torch.Tensor, num_classes: int, eps: float = 1e-6) -> dict:
    """
    Computes Precision for each class separately and the global mean Precision.

    Precision definition: Precision = TP / (TP + FP)

    :param predictions: PyTorch Tensor representing model output of shape (B, C, H, W)
    :param mask: PyTorch Tensor representing ground truth mask of shape (B, 1, H, W)
    :param num_classes: Number of classes
    :param eps: Epsilon - very small number to avoid division by zero
    :return: dict("per_class": {class_idx: precision_value, ...}, "mean": mean_precision)
    """
    # Convert logits to predicted labels (B, H, W)
    predicted_labels: torch.Tensor = torch.argmax(predictions, dim=1)

    precision_values: list[torch.Tensor] = []
    per_class_results: dict[int, float] = {}

    for class_idx in range(num_classes):
        # Create binary masks for the class
        predicted_class: torch.Tensor = (predicted_labels == class_idx).float()
        mask_class: torch.Tensor = (mask == class_idx).float()

        # Flatten spatial dimensions
        predicted_flat: torch.Tensor = predicted_class.view(predicted_class.size(0), -1)
        mask_flat: torch.Tensor = mask_class.view(mask_class.size(0), -1)

        # True positives and false positives
        tp: torch.Tensor = (predicted_flat * mask_flat).sum(dim=1)
        fp: torch.Tensor = (predicted_flat * (1 - mask_flat)).sum(dim=1)

        # Precision calculation
        precision_value: torch.Tensor = (tp + eps) / (tp + fp + eps)
        precision_mean: torch.Tensor = precision_value.mean()

        precision_values.append(precision_mean)
        per_class_results[class_idx] = precision_mean.item()

    # Mean precision across all classes
    mean_precision: torch.Tensor = torch.stack(precision_values).mean()

    return {
        "per_class": per_class_results,
        "mean": mean_precision.item()
    }


def hd95(predictions: torch.Tensor, mask: torch.Tensor, num_classes: int, spacing: tuple[float, float] = (1.0, 1.0)) -> dict:
    """
    Computes 95th percentile Hausdorff Distance (HD95) using surface distances,
    similar to implementations used in medical imaging toolkits (e.g. MONAI).

    :param predictions: PyTorch Tensor representing model output of shape (B, C, H, W)
    :param mask: PyTorch Tensor representing ground truth mask of shape (B, 1, H, W)
    :param num_classes: Number of classes
    :param spacing: Physical voxel spacing (dy, dx). Default assumes isotropic spacing 1.0.
    :return: dict("per_class": {class_idx: hd95_value, ...}, "mean": mean_hd95)
    """
    # Convert logits to predicted labels: (B, H, W)
    predicted_labels: torch.Tensor = torch.argmax(predictions, dim=1).cpu()

    # Ensure ground truth has shape (B, H, W)
    if mask.ndim == 4 and mask.shape[1] == 1:
        true_labels: torch.Tensor = mask.squeeze(1).cpu()
    else:
        true_labels = mask.cpu()

    batch_size, height, width = predicted_labels.shape

    # Max possible distance in the image (diagonal in physical units)
    max_distance: float = float(np.linalg.norm(np.array([max(height - 1, 1) * spacing[0], max(width - 1, 1) * spacing[1]])))

    structure = np.ones((3, 3), dtype=bool)

    per_class_results: dict[int, float] = {}
    hd95_values: list[torch.Tensor] = []

    for class_idx in range(num_classes):
        class_distances: list[float] = []
        for b in range(batch_size):
            # Binary masks for class_idx
            pred_mask: np.ndarray = (predicted_labels[b] == class_idx).numpy().astype(bool)   # (H, W)
            true_mask: np.ndarray = (true_labels[b] == class_idx).numpy().astype(bool)        # (H, W)

            has_pred: bool = pred_mask.any()
            has_true: bool = true_mask.any()

            # If neither prediction nor GT has this class -> ignore this sample
            if not has_pred and not has_true:
                continue

            # If only one side has the structure -> maximal distance penalty
            if not has_pred or not has_true:
                class_distances.append(max_distance)
                continue

            # Compute surfaces via erosion
            pred_surface: np.ndarray = pred_mask ^ binary_erosion(pred_mask, structure=structure, border_value=0)
            true_surface: np.ndarray = true_mask ^ binary_erosion(true_mask, structure=structure, border_value=0)

            # Fallback: if surfaces are empty (degenerate case)
            if not pred_surface.any() or not true_surface.any():
                class_distances.append(max_distance)
                continue

            # Distance transform: distance to nearest foreground pixel
            dt_true= distance_transform_edt(~true_mask, sampling=spacing)
            dt_pred = distance_transform_edt(~pred_mask, sampling=spacing)

            # Distances from pred surface to true mask
            distances_pred_to_true = dt_true[pred_surface]
            # Distances from true surface to pred mask
            distances_true_to_pred = dt_pred[true_surface]

            all_distances = np.concatenate([distances_pred_to_true, distances_true_to_pred])
            if all_distances.size > 0:
                class_distances.extend(all_distances.tolist())

        if not class_distances:
            # Class never present in batch at all
            per_class_results[class_idx] = 0.0
            hd95_values.append(torch.tensor(0.0))
        else:
            hd95_value = float(np.percentile(class_distances, 95))
            per_class_results[class_idx] = hd95_value
            hd95_values.append(torch.tensor(hd95_value))

    mean_hd95: float = float(torch.stack(hd95_values).mean())

    return {
        "per_class": per_class_results,
        "mean": mean_hd95
    }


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
    elif name == "precision":
        return precision
    else:
        raise ValueError(f"Unknown metric: {name}")
