import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from matplotlib import pyplot as plt

from segmentation.config import TransformsConfig
from segmentation.data.transforms import Transforms
from segmentation.metrics import brats_region_dice


class SegmentationInference:
    """
    Helper class for running segmentation inference on pre-sliced `.npy` data and visualizing results.

    Responsibilities:
      - Load model weights and move the model to the specified device.
      - Apply the same preprocessing transforms used during training/inference.
      - Run prediction (argmax over class logits).
      - Create color overlays for ground-truth and predicted masks.
      - Save side-by-side visualizations for all slices in a patient directory.

    Expected data format (patient directory):
      - slice_*.npy : image slices (typically multi-modal arrays; this code visualizes channel index 2)
      - mask_*.npy  : ground truth masks (saved as numpy arrays)
    """

    def __init__(
        self,
        model: torch.nn.Module,
        model_path: str,
        device: str,
        class_colors: dict[int, tuple[int, int, int]],
        transform_list: TransformsConfig,
    ) -> None:
        """
        Initialize inference helper, load weights, and build transforms.

        Notes:
          - `device` is passed directly to `.to(device)` and `torch.load(map_location=device)`.
          - `model` is set to eval mode immediately.
          - If `class_colors` is falsy (e.g., None or {}), a default palette is used.

        :param model: PyTorch segmentation model that returns logits of shape (B, C, H, W).
        :param model_path: Path to a serialized PyTorch state_dict.
        :param device: Device identifier string (e.g., "cpu", "cuda", "cuda:0").
        :param class_colors: Mapping from class id to RGB color tuple (0-255 range).
        :param transform_list: Transform configuration used to construct the Transforms pipeline.
        """
        self.device: str = device
        self.model: torch.nn.Module = model.to(self.device)
        self.model.eval()
        self.transform: Transforms = Transforms(transform_list)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.class_colors: dict[int, tuple[int, int, int]] = class_colors or {
            1: (0, 255, 0),
            2: (255, 255, 0),
            3: (255, 0, 0),
        }

    @staticmethod
    def load_patient_slices(patient_path: str) -> list[tuple[np.ndarray, np.ndarray]]:
        """
        Load all (slice, mask) pairs of a patient directory in slice order.

        Masks are matched to slices by their index (slice_012.npy <-> mask_012.npy), so a
        removed slice cannot shift the pairing. Slices without a mask are skipped.

        :param patient_path: Directory with slice_XXX.npy / mask_XXX.npy files.
        :return: List of (image (C, H, W), mask (1, H, W)) arrays.
        """
        pairs: list[tuple[np.ndarray, np.ndarray]] = []
        for slice_file in sorted(name for name in os.listdir(patient_path) if name.startswith("slice_")):
            mask_path: str = os.path.join(patient_path, slice_file.replace("slice_", "mask_", 1))
            if os.path.exists(mask_path):
                pairs.append((np.load(os.path.join(patient_path, slice_file)), np.load(mask_path)))
        return pairs

    def predict_patient(self, patient_path: str) -> tuple[np.ndarray, np.ndarray]:
        """
        Predict every slice of a patient and stack the results into volumes.

        Ground truth goes through the same transforms as the image (e.g. nearest-neighbour
        resize), so both volumes share the model's resolution.

        :param patient_path: Directory with slice_XXX.npy / mask_XXX.npy files.
        :return: (prediction, ground_truth) label volumes of shape (D, H, W).
        """
        predictions: list[np.ndarray] = []
        ground_truth: list[np.ndarray] = []
        for image, mask in self.load_patient_slices(patient_path):
            image_tensor, mask_tensor = self.transform(image, mask)
            predictions.append(self.predict(image_tensor.to(self.device).unsqueeze(0)).numpy())
            ground_truth.append(mask_tensor.squeeze(0).cpu().numpy())
        return np.stack(predictions), np.stack(ground_truth)

    def evaluate_patients(self, patient_paths: list[str]) -> dict[str, dict[str, Any]]:
        """
        BraTS-style evaluation: tumor-region Dice per patient (whole volume), then averaged.

        :param patient_paths: Patient directories to evaluate (e.g. every folder of the test split).
        :return: {
                   "per_patient": {patient_name: {"WT": ..., "TC": ..., "ET": ...}, ...},
                   "mean": {"WT": ..., "TC": ..., "ET": ...},
                 }
        """
        per_patient: dict[str, dict[str, float]] = {}
        for patient_path in patient_paths:
            prediction, ground_truth = self.predict_patient(patient_path)
            per_patient[Path(patient_path).name] = brats_region_dice(prediction, ground_truth)["per_class"]

        regions: list[str] = list(next(iter(per_patient.values()), {}))
        mean: dict[str, float] = {
            region: float(np.mean([scores[region] for scores in per_patient.values()]))
            for region in regions
        }
        return {"per_patient": per_patient, "mean": mean}

    def predict(self, image: torch.Tensor) -> torch.Tensor:
        """
        Predict the label map of one image.

        :param image: Input tensor of shape (1, C, H, W) on the model's device.
        :return: int64 label map of shape (H, W) on CPU.
        """
        with torch.no_grad():
            logits: torch.Tensor = self.model(image)
        return torch.argmax(logits, dim=1).squeeze(0).cpu()

    def overlay_mask(self, image: np.ndarray, mask: np.ndarray, alpha: float = 0.4) -> np.ndarray:
        """
        Draw the colored label map over a grayscale image.

        :param image: (H, W) image, or a (1, C, H, W) batch from which FLAIR (channel 2) is shown.
        :param mask: (H, W) or (1, H, W) labels, or (1, C, H, W) logits that are argmaxed.
        :param alpha: Opacity of the colors (0 shows only the image, 1 only the colors).
        :return: uint8 RGB image of shape (H, W, 3).
        """
        if image.ndim == 4:
            image = image[0, 2]
        if mask.ndim == 4:
            mask = np.argmax(mask, axis=1).squeeze(0)
        if mask.ndim == 3:
            mask = mask.squeeze(0)

        display_image: np.ndarray = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX)
        image_rgb: np.ndarray = cv2.cvtColor(display_image.astype(np.uint8), cv2.COLOR_GRAY2RGB)
        overlay: np.ndarray = image_rgb.copy()
        for class_id, color in self.class_colors.items():
            overlay[mask == class_id] = color
        return cv2.addWeighted(overlay, alpha, image_rgb, 1 - alpha, 0)

    def visualize_series(self, patient_path: str, save_dir: str) -> None:
        """
        Save a three-panel figure (FLAIR slice, ground truth overlay, prediction overlay)
        for every slice of a patient, as <save_dir>/<patient folder name>/slice_XXX.png.

        :param patient_path: Directory with slice_XXX.npy / mask_XXX.npy files.
        :param save_dir: Root directory for the figures.
        """
        output_dir: Path = Path(save_dir) / Path(patient_path).name
        os.makedirs(output_dir, exist_ok=True)

        for slice_number, (image, mask) in enumerate(self.load_patient_slices(patient_path)):
            image_tensor, mask_tensor = self.transform(image, mask)
            batch: torch.Tensor = image_tensor.to(self.device).unsqueeze(0)
            batch_array: np.ndarray = batch.cpu().numpy()
            panels: list[tuple[str, np.ndarray, str | None]] = [
                ("Slice", image_tensor[2].cpu().numpy(), "gray"),
                ("Ground Truth", self.overlay_mask(batch_array, mask_tensor.cpu().numpy()), None),
                ("Prediction", self.overlay_mask(batch_array, self.predict(batch).numpy()), None),
            ]

            figure, axes = plt.subplots(1, 3, figsize=(15, 5))
            for axis, (title, picture, color_map) in zip(axes, panels):
                axis.imshow(picture, cmap=color_map)
                axis.set_title(title)
                axis.axis("off")
            figure.tight_layout()
            figure.savefig(output_dir / f"slice_{slice_number:03d}.png", dpi=200)
            plt.close(figure)
