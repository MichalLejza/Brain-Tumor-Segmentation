import os
from typing import Tuple, Optional, List

import numpy as np
from torch.utils.data import Dataset

from semantic_segmentation.src.dataset_handler.transforms import Transforms


class MedicalDataset(Dataset):
    def __init__(self, samples: List[Tuple[str, Optional[str]]], transform: Transforms = None, device: str = 'cpu'):
        self.samples = samples
        self.transform = transform
        self.device = device

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int):
        image_path, mask_path = self.samples[idx]
        image = np.load(image_path)
        mask = None
        assert image.ndim == 3 and image.shape[0] == 4, f'Invalid image shape: {image.shape}'

        if mask_path is not None and os.path.exists(mask_path):
            mask = np.load(mask_path)
            if mask.ndim == 3 and mask.shape[0] == 1:
                mask = mask.squeeze(0)
            else:
                mask = None

        if self.transform:
            image, mask = self.transform(image, mask)

        image = image.to(self.device)
        if mask is not None:
            mask = mask.to(self.device)
            return image, mask
        return image,
