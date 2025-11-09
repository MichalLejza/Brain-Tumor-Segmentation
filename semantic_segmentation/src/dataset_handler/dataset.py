import os
from typing import Tuple, Optional, List

import numpy as np
from torch.utils.data import Dataset

from semantic_segmentation.src.dataset_handler.transforms import Transforms


class MedicalDataset(Dataset):
    def __init__(self, samples: List[Tuple[str, Optional[str]]], transform: Transforms = None):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int):
        image_path, mask_path = self.samples[idx]
        image = np.load(image_path)
        mask = None
        assert image.ndim == 3 and image.shape[0] == 4, f'Invalid image shape: {image.shape}'

        if mask_path is not None and os.path.exists(mask_path):
            mask = np.load(mask_path)

        if self.transform:
            image, mask = self.transform(image, mask)

        if mask is not None:
            return image, mask
        return image,
