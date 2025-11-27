import os
import numpy as np

from torch.utils.data import Dataset

from src.dataset_handler.transforms import Transforms


class MedicalDataset(Dataset):
    """

    """
    def __init__(self, samples: list[tuple[str, str | None]], transform: Transforms = None):
        self.samples: list[tuple[str, str | None]] = samples
        self.transform: Transforms = transform

    def __len__(self):
        """

        :return:
        """
        return len(self.samples)

    def __getitem__(self, idx: int):
        """

        :param idx:
        :return:
        """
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
        return image
