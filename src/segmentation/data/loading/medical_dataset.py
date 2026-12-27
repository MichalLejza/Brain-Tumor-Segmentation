from __future__ import annotations

import os
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch.utils.data import Dataset

if TYPE_CHECKING:
    from segmentation.data.transforms.pipeline import Transforms


class MedicalDataset(Dataset):
    """
    Custom PyTorch Dataset for multi-modal MRI slices stored as NumPy arrays.

    Each sample is represented as a tuple:
        (image_path, mask_path_or_none)

    Images are expected to be stored as `.npy` files with shape (C, H, W),
    where C == 4 (e.g., four MRI modalities). Masks are optional and may be absent
    (None) or not exist on disk.

    A transform pipeline can be provided. If present, it is applied as:
        image, mask = transform(image, mask)

    The dataset returns:
      - (image, mask) if mask is available
      - image only if mask is missing
    """

    def __init__(self, samples: list[tuple[str, str | None]], transform: Transforms | None = None) -> None:
        """
        Initialize dataset with indexed file paths and optional transforms.

        :param samples: List of (image_path, mask_path_or_none) tuples.
        :param transform: Transform pipeline applied to (image, mask). May be None.
        """
        self.samples: list[tuple[str, str | None]] = samples
        self.transform: Transforms | None = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> np.ndarray | torch.Tensor | tuple[np.ndarray | torch.Tensor, ...]:
        """
        Load a sample (image, optional mask) by index, apply transforms, and return it.

        Notes:
          - Image is loaded with numpy and must have shape (4, H, W).
          - Mask is loaded only if mask_path is not None and exists on disk.
          - If transforms are provided, they are applied to both image and mask.

        :param index: Index of the sample to retrieve.
        :return: (image, mask) if mask exists, otherwise image only.
        """
        image_path, mask_path = self.samples[index]
        image: np.ndarray | torch.Tensor = np.load(image_path)
        # Catch wrongly prepared data early instead of failing deep inside the model.
        assert image.ndim == 3 and image.shape[0] == 4, f"Invalid image shape: {image.shape}"

        mask: np.ndarray | torch.Tensor | None = None
        if mask_path is not None and os.path.exists(mask_path):
            mask = np.load(mask_path)
        if self.transform:
            image, mask = self.transform(image, mask)

        if mask is not None:
            return image, mask
        return image
