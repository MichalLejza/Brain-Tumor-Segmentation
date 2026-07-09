import os
from pathlib import Path

import cv2
import numpy as np
import torch
from matplotlib import pyplot as plt

from src.core.config import TransformsConfig
from src.core.dataset_handler.transforms import Transforms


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

        # Move model to target device and switch to evaluation mode
        self.model: torch.nn.Module = model.to(self.device)
        self.model.eval()

        # Build transforms used before inference
        self.transform: Transforms = Transforms(transform_list)

        # Load weights
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))

        # Class-to-color mapping (RGB)
        self.class_colors: dict[int, tuple[int, int, int]] = class_colors or {
            1: (0, 255, 0),
            2: (255, 255, 0),
            3: (255, 0, 0),
        }

    def predict(self, image: torch.Tensor) -> torch.Tensor:
        """
        Run model inference and return a single predicted mask on CPU.

        The method:
          - applies the model to `image`,
          - takes argmax over channel dimension (class dimension),
          - removes the batch dimension,
          - moves the result to CPU.

        :param image: Input tensor of shape (1, C, H, W) on the same device as the model.
        :return: Predicted mask tensor of shape (H, W) on CPU (dtype depends on argmax result).
        """
        prediction: torch.Tensor = self.model(image)
        prediction = torch.argmax(prediction, dim=1)
        return prediction.squeeze(0).cpu()

    def overlay_mask(self, image: np.ndarray, mask: np.ndarray, alpha: float = 0.4) -> np.ndarray:
        """
        Create an RGB overlay visualization of `mask` on top of a grayscale `image`.

        Input handling (kept consistent with the original code):
          - If image has 4 dims, it is treated as (1, C, H, W) and channel index 2 is used.
          - If mask has 4 dims, it is treated as logits/probabilities (1, C, H, W) and argmax is applied.
          - If mask has 3 dims, it is squeezed on axis 0.

        Visualization:
          - The image is normalized to [0, 255] and converted to RGB.
          - For each class id, pixels where mask == class_id are colored using `class_colors`.
          - The final overlay is blended with the base image using `alpha`.

        :param image: Image array (either (H, W) or (1, C, H, W) expected by this implementation).
        :param mask: Mask array (either (H, W), (1, H, W), or logits-like (1, C, H, W)).
        :param alpha: Blend factor for the colored overlay (0 => no overlay, 1 => only overlay).
        :return: RGB image with overlay applied, dtype uint8, shape (H, W, 3).
        """
        if image.ndim == 4:
            # (1, C, H, W) -> select a single modality channel for visualization
            image = image[0, 2]

        if mask.ndim == 4:
            # (1, C, H, W) -> class map (H, W)
            mask = np.argmax(mask, axis=1)
            mask = mask.squeeze(0)

        if mask.ndim == 3:
            # (1, H, W) -> (H, W)
            mask = mask.squeeze(0)

        # Normalize grayscale image to 0..255 for display
        image_norm: np.ndarray = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX)
        image_rgb: np.ndarray = cv2.cvtColor(image_norm.astype(np.uint8), cv2.COLOR_GRAY2RGB)

        overlay: np.ndarray = image_rgb.copy()

        # Colorize mask regions
        for class_id, color in self.class_colors.items():
            overlay[mask == class_id] = color

        # Blend overlay with original image
        blended: np.ndarray = cv2.addWeighted(overlay, alpha, image_rgb, 1 - alpha, 0)
        return blended

    def visualize_series(self, patient_path: str, save_dir: str) -> None:
        """
        Run inference and save a 3-panel visualization for each slice in a patient directory.

        For each (slice, mask) pair, the function:
          1) Applies `self.transform` to (img, gt).
          2) Runs prediction for the transformed image.
          3) Creates overlays for ground truth and prediction.
          4) Saves a figure with three panels:
               - original slice (channel index 2)
               - ground truth overlay
               - prediction overlay

        Output files are saved to:
            <save_dir>/<patient_number>/slice_XXX.png

        Notes:
          - patient_number is extracted as the last path component of `patient_path`.
          - Assumes slice and mask files are aligned by sorted order and zip().

        :param patient_path: Path to a patient directory containing slice_*.npy and mask_*.npy files.
        :param save_dir: Output directory where visualizations will be written.
        :return: None
        """
        patient_number: str = patient_path.split("/")[-1]

        # Create output directory for this patient
        os.makedirs(os.path.join(save_dir, patient_number), exist_ok=True)
        save_dir_path: Path = Path(save_dir)

        # Collect slice/mask files
        slices_files: list[str] = sorted((f for f in os.listdir(patient_path) if f.startswith("slice_")))
        masks_files: list[str] = sorted((f for f in os.listdir(patient_path) if f.startswith("mask_")))

        # Load numpy arrays
        images: list[np.ndarray] = [np.load(os.path.join(patient_path, f)) for f in slices_files]
        gt_masks: list[np.ndarray] = [np.load(os.path.join(patient_path, f)) for f in masks_files]

        for idx, (img, gt) in enumerate(zip(images, gt_masks)):
            # Apply transforms (expected to return (image_tensor, mask_tensor))
            output = self.transform(img, gt)

            # Prepare model input
            img_tensor: torch.Tensor = output[0].to(self.device).unsqueeze(0)
            gt_tensor: torch.Tensor = output[1]

            # Run prediction and convert to numpy for overlay
            pred: np.ndarray = self.predict(img_tensor).numpy()

            # Build overlays (ground truth and prediction)
            gt_overlay: np.ndarray = self.overlay_mask(img_tensor.cpu().numpy(), gt_tensor.cpu().numpy())
            pred_overlay: np.ndarray = self.overlay_mask(img_tensor.cpu().numpy(), pred)

            # Create 3-panel figure
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))

            axes[0].imshow(output[0][2], cmap="gray")
            axes[0].set_title("Slice")
            axes[0].axis("off")

            axes[1].imshow(gt_overlay)
            axes[1].set_title("Ground Truth")
            axes[1].axis("off")

            axes[2].imshow(pred_overlay)
            axes[2].set_title("Prediction")
            axes[2].axis("off")

            plt.tight_layout()
            plt.savefig(save_dir_path / patient_number / f"slice_{idx:03d}.png", dpi=200)
            plt.close()
