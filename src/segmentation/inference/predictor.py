from pathlib import Path

import numpy as np
import torch
from torch import nn

from segmentation.data.loading.slice_mask_pairs import load_patient_slices
from segmentation.data.transforms.pipeline import Transforms


class Predictor:
    """
    Predicts label maps with a trained segmentation model.

    It receives a model that is already loaded, so one predictor can be created once and
    reused for many images. Images must go through the same transforms as in validation.
    """

    def __init__(self, model: nn.Module, transforms: Transforms, device: str) -> None:
        """
        Move the model to the device and switch it to eval mode.

        :param model: Model with trained weights that returns logits of shape (B, C, H, W).
        :param transforms: Transform pipeline applied to every slice and mask.
        :param device: Device identifier string (e.g., "cpu", "cuda", "cuda:0").
        """
        self.device: str = device
        self.model: nn.Module = model.to(device).eval()
        self.transforms: Transforms = transforms

    def predict(self, image: torch.Tensor) -> torch.Tensor:
        """
        Predict the label map of one image.

        :param image: Transformed input tensor of shape (1, C, H, W), on any device.
        :return: int64 label map of shape (H, W) on CPU.
        """
        with torch.no_grad():
            logits: torch.Tensor = self.model(image.to(self.device))
        return torch.argmax(logits, dim=1).squeeze(0).cpu()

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
        for image, mask in load_patient_slices(Path(patient_path)):
            image_tensor, mask_tensor = self.transforms(image, mask)
            predictions.append(self.predict(image_tensor.unsqueeze(0)).numpy())
            ground_truth.append(mask_tensor.squeeze(0).cpu().numpy())
        return np.stack(predictions), np.stack(ground_truth)
