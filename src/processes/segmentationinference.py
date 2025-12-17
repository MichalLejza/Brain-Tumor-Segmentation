import os
from pathlib import Path

import cv2
import numpy as np
import torch
from matplotlib import pyplot as plt

from src.config.dataset_config import TransformsConfig
from src.dataset_handler.transforms import Transforms


class SegmentationInference:
    def __init__(
        self,
        model: torch.nn.Module,
        model_path: str,
        device: str,
        class_colors: dict[int, tuple[int, int, int]],
        transform_list: TransformsConfig
    ) -> None:

        self.device = device
        self.model = model.to(self.device)
        self.model.eval()
        self.transform = Transforms(transform_list)

        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.class_colors = class_colors or {
            1: (0, 255, 0),
            2: (255, 255, 0),
            3: (255, 0, 0),
        }

    def predict(
        self,
        image: torch.Tensor
    ) -> torch.Tensor:
        prediction = self.model(image)
        prediction = torch.argmax(prediction, dim=1)
        return prediction.squeeze(0).cpu()

    def overlay_mask(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        alpha: float = 0.4
    ) -> np.ndarray:
        if image.ndim == 4:
            # (1, C, H, W)
            image = image[0, 2]
        if mask.ndim == 4:
            mask = np.argmax(mask, axis=1)
            mask = mask.squeeze(0)
        if mask.ndim == 3:
            mask = mask.squeeze(0)

        image_norm = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX)
        image_rgb = cv2.cvtColor(image_norm.astype(np.uint8), cv2.COLOR_GRAY2RGB)

        overlay = image_rgb.copy()
        for class_id, color in self.class_colors.items():
            overlay[mask == class_id] = color

        blended = cv2.addWeighted(overlay, alpha, image_rgb, 1 - alpha, 0)
        return blended

    def visualize_series(
        self,
        patient_path: str,
        save_dir: str,
    ):
        patient_number = patient_path.split("/")[-1]
        os.makedirs(os.path.join(save_dir, patient_number), exist_ok=True)
        save_dir = Path(save_dir)

        slices_files = sorted((f for f in os.listdir(patient_path) if f.startswith('slice_')))
        masks_files = sorted((f for f in os.listdir(patient_path) if f.startswith('mask_')))

        images = [np.load(os.path.join(patient_path, f)) for f in slices_files]
        gt_masks = [np.load(os.path.join(patient_path, f)) for f in masks_files]

        for idx, (img, gt) in enumerate(zip(images, gt_masks)):
            output = self.transform(img, gt)
            img = output[0].to(self.device).unsqueeze(0)
            gt = output[1]
            pred = self.predict(img).numpy()

            gt_overlay = self.overlay_mask(img.cpu().numpy(), gt.cpu().numpy())
            pred_overlay = self.overlay_mask(img.cpu().numpy(), pred)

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
            plt.savefig(save_dir/ patient_number / f"slice_{idx:03d}.png", dpi=200)
            plt.close()

