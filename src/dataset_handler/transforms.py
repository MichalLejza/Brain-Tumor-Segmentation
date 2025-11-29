import random
import numpy as np
import torch
from torchvision.transforms.v2 import functional as f, InterpolationMode
from src.utils.image_utils import load_dataset_config


class Resize:
    """

    """
    def __init__(self, height: int, width: int):
        self.size: list[int] = [height, width]

    def __call__(self, image, mask):
        image: torch.Tensor = f.resize(image, self.size, interpolation=InterpolationMode.BILINEAR)
        mask: torch.Tensor = f.resize(mask, self.size, interpolation=InterpolationMode.NEAREST)
        return image, mask


class RandomHorizontalFlip:
    """

    """
    def __init__(self, probability: float=0.5):
        self.probability: float = probability

    def __call__(self, img, mask):
        if random.random() < self.probability:
            img: torch.Tensor = f.hflip(img)
            mask: torch.Tensor = f.hflip(mask)
        return img, mask


class RandomRotation:
    """

    """
    def __init__(self, degrees: int=0):
        self.degrees: int = degrees

    def __call__(self, img, mask):
        angle: float = random.uniform(-self.degrees, self.degrees)
        img: torch.Tensor = f.rotate(img, angle, interpolation=InterpolationMode.BILINEAR)
        mask: torch.Tensor = f.rotate(mask, angle, interpolation=InterpolationMode.NEAREST)
        return img, mask


class ToTensor:
    """

    """
    def __call__(self, img: np.ndarray, mask: np.ndarray):
        if isinstance(img, np.ndarray):
            img: torch.Tensor = torch.from_numpy(img).float()
        if isinstance(mask, np.ndarray):
            mask: torch.Tensor = torch.from_numpy(mask).long()
        return img, mask


class Normalize:
    """

    """

    def __init__(self, p_min: float = 0.5, p_max: float = 99.5, eps: float = 1e-8):
        self.p_min = p_min
        self.p_max = p_max
        self.eps = eps

    def __call__(self, img, mask):
        img = img.float()

        C, H, W = img.shape
        out = torch.zeros_like(img)

        for c in range(C):

            channel = img[c]

            # ===== 1) percentile clipping =====
            # flatten channel
            flat = channel.view(-1)

            vmin = torch.quantile(flat, self.p_min / 100)
            vmax = torch.quantile(flat, self.p_max / 100)

            channel = torch.clamp(channel, vmin, vmax)

            # ===== 2) z-score =====
            mean = channel.mean()
            std = channel.std()

            if std < self.eps:
                std = self.eps

            out[c] = (channel - mean) / std

        return out, mask

class Transforms:
    """

    """
    def __init__(self, split: str = 'train'):
        dataset_config: dict = load_dataset_config()
        transform_list: dict = dataset_config.get('transform').get(split)
        self.transforms: list = []
        self.split: str = split

        for transform in transform_list:
            name: str = transform['name']
            if name == 'Resize':
                self.transforms.append(Resize(height=transform['height'], width=transform['width']))
            if name == 'ToTensor':
                self.transforms.append(ToTensor())
            elif name == 'RandomHorizontalFlip':
                probability: float = transform.get('probability', 0.5)
                self.transforms.append(RandomHorizontalFlip(probability=probability))
            elif name == 'RandomRotation':
                degrees: int = transform.get('degrees', 0)
                self.transforms.append(RandomRotation(degrees=degrees))
            elif name == 'Normalize':
                self.transforms.append(Normalize())

    def __call__(self, img, mask):
        """

        :param img:
        :param mask:
        :return:
        """
        for transform in self.transforms:
            img, mask = transform(img, mask)
        return img, mask
