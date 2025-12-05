import random

import numpy as np
import torch
from torchvision.transforms.v2 import functional as f, InterpolationMode
from src.config_load.data_load import TransformsList


class Resize:
    """

    """
    def __init__(self, height: int, width: int):
        self.size: list[int] = [height, width]

    def __call__(self, image, mask) -> tuple[torch.Tensor, torch.Tensor]:
        image: torch.Tensor = f.resize(image, self.size, interpolation=InterpolationMode.BILINEAR)
        mask: torch.Tensor = f.resize(mask, self.size, interpolation=InterpolationMode.NEAREST)
        return image, mask

    def __repr__(self):
        return f"Resize(height: {self.size[0]}, width: {self.size[1]})"


class RandomHorizontalFlip:
    """

    """
    def __init__(self, probability: float=0.5):
        self.probability: float = probability

    def __call__(self, img, mask)  -> tuple[torch.Tensor, torch.Tensor]:
        if random.random() < self.probability:
            img: torch.Tensor = f.hflip(img)
            mask: torch.Tensor = f.hflip(mask)
        return img, mask

    def __repr__(self):
        return f"RandomHorizontalFlip(probability: {self.probability})"


class RandomRotation:
    """

    """
    def __init__(self, degrees: int=0):
        self.degrees: int = degrees

    def __call__(self, img, mask) -> tuple[torch.Tensor, torch.Tensor]:
        angle: float = random.uniform(-self.degrees, self.degrees)
        img: torch.Tensor = f.rotate(img, angle, interpolation=InterpolationMode.BILINEAR)
        mask: torch.Tensor = f.rotate(mask, angle, interpolation=InterpolationMode.NEAREST)
        return img, mask

    def __repr__(self):
        return f"RandomRotation(degrees: {self.degrees})"


class ToTensor:
    """

    """
    def __call__(self, img: np.ndarray, mask: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        if isinstance(img, np.ndarray):
            img: torch.Tensor = torch.from_numpy(img).float()
        if isinstance(mask, np.ndarray):
            mask: torch.Tensor = torch.from_numpy(mask).long()
        return img, mask

    def __repr__(self):
        return f"ToTensor()"


class Normalize:
    """
    MRI preprocessing (recommended):
      - Percentile clipping only on non-zero voxels
      - Z-score normalization only on non-zero voxels
    """

    def __init__(self, p_min: float = 0.5, p_max: float = 99.5, eps: float = 1e-8):
        self.p_min = p_min
        self.p_max = p_max
        self.eps = float(eps)

    def __call__(self, img: torch.Tensor, mask: torch.Tensor):
        img = img.float()
        modalities, height, width = img.shape
        out = torch.zeros_like(img)

        for c in range(modalities):
            channel = img[c]
            nz = channel[channel > 0]
            if nz.numel() == 0:
                out[c] = channel
                continue
            lo = torch.quantile(nz, self.p_min / 100)
            hi = torch.quantile(nz, self.p_max / 100)

            channel = torch.clamp(channel, lo, hi)
            nz = channel[channel > 0]
            mean = nz.mean()
            std = nz.std()
            if std < self.eps:
                std = self.eps
            channel = (channel - mean) / std
            out[c] = channel

        return out, mask

    def __repr__(self):
        return f"Normalize(p_min={self.p_min}, p_max={self.p_max})"


class Transforms:
    """

    """
    def __init__(self, transform_config: TransformsList):
        self.transforms: list = []

        for transform in transform_config.transforms:
            if transform['name'] == 'Resize':
                self.transforms.append(Resize(height=transform['height'], width=transform['width']))
            if transform['name'] == 'ToTensor':
                self.transforms.append(ToTensor())
            elif transform['name'] == 'RandomHorizontalFlip':
                probability: float = transform.get('probability', 0.5)
                self.transforms.append(RandomHorizontalFlip(probability=probability))
            elif transform['name'] == 'RandomRotation':
                degrees: int = transform.get('degrees', 0)
                self.transforms.append(RandomRotation(degrees=degrees))
            elif transform['name'] == 'Normalize':
                self.transforms.append(Normalize(p_min=transform.get('p_min', 0.5), p_max=transform.get('p_max', 99), eps=transform.get('eps', 1e-8)))

    def __call__(self, img, mask):
        """

        :param img:
        :param mask:
        :return:
        """
        for transform in self.transforms:
            img, mask = transform(img, mask)
        return img, mask

    def __repr__(self):
        lines: list[str] = [f"Transforms("]
        for t in self.transforms:
            lines.append(f"\t{t}")
        lines.append(")\n")
        return '\n'.join(lines)
