import random
from collections.abc import Callable
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.transforms.v2 import InterpolationMode
from torchvision.transforms.v2 import functional as vision_functional

from segmentation.config import TransformsConfig


class GaussianNoise:
    """With probability `p`, add Gaussian noise N(mean, std) to the image."""

    def __init__(self, mean: float = 0.0, std: float = 0.05, p: float = 0.5) -> None:
        self.mean: float = mean
        self.std: float = std
        self.p: float = p

    def __call__(self, image: torch.Tensor,
                 mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        if random.random() < self.p:
            return image + torch.randn_like(image) * self.std + self.mean, mask
        return image, mask

    def __repr__(self) -> str:
        return f"GaussianNoise(mean={self.mean}, std={self.std})"


class GaussianBlur:
    """With probability `p`, blur the image with a square Gaussian kernel (odd `kernel_size`)."""

    def __init__(self, kernel_size: int = 5, sigma: float = 1.0, p: float = 0.5) -> None:
        self.kernel_size: list[int] = [kernel_size, kernel_size]
        self.sigma: list[float] = [sigma, sigma]
        self.p: float = p

    def __call__(self, image: torch.Tensor,
                 mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        if random.random() < self.p:
            return vision_functional.gaussian_blur(image, kernel_size=self.kernel_size, sigma=self.sigma), mask
        return image, mask

    def __repr__(self) -> str:
        return f"GaussianBlur(kernel_size={self.kernel_size}, sigma={self.sigma})"


class GammaCorrection:
    """
    With probability `p`, apply image ** gamma with gamma drawn from `gamma_range`. The image
    is rescaled to [0, 1] first and back to its original range afterwards.
    """

    def __init__(self, gamma_range: list[float] | None = None, p: float = 0.5) -> None:
        self.gamma_range: list[float] = gamma_range if gamma_range is not None else [0.7, 1.5]
        self.p: float = p

    def __call__(self, image: torch.Tensor,
                 mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        if random.random() >= self.p:
            return image, mask
        gamma: float = torch.empty(1).uniform_(*self.gamma_range).item()
        lowest: torch.Tensor = image.min()
        value_range: torch.Tensor = image.max() - lowest
        if value_range < 1e-8:
            return image, mask
        rescaled: torch.Tensor = (image - lowest) / value_range
        return rescaled ** gamma * value_range + lowest, mask

    def __repr__(self) -> str:
        return f"GammaCorrection(gamma_range={self.gamma_range})"


class BiasFieldAugmentation:
    """
    With probability `p`, multiply each channel by a smooth random field exp(alpha * noise),
    simulating MRI coil inhomogeneity. The noise is drawn at 1/32 resolution and upsampled.
    """

    def __init__(self, alpha: float = 0.5, p: float = 0.5) -> None:
        self.alpha: float = alpha
        self.p: float = p

    def __call__(self, image: torch.Tensor,
                 mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        if random.random() >= self.p:
            return image, mask
        channel_count, height, width = image.shape
        coarse_field: torch.Tensor = torch.randn(channel_count, height // 32, width // 32, device=image.device)
        field: torch.Tensor = F.interpolate(coarse_field.unsqueeze(1), size=(height, width), mode="bilinear",
                                            align_corners=False).squeeze(1)
        return image * torch.exp(self.alpha * field), mask

    def __repr__(self) -> str:
        return f"BiasFieldAugmentation(alpha={self.alpha})"


class Resize:
    """Resize image (bilinear) and mask (nearest) to `height` x `width`."""

    def __init__(self, height: int, width: int) -> None:
        self.size: list[int] = [height, width]

    def __call__(self, image: torch.Tensor,
                 mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        resized_image: torch.Tensor = vision_functional.resize(image, self.size,
                                                               interpolation=InterpolationMode.BILINEAR)
        if mask is not None:
            mask = vision_functional.resize(mask, self.size, interpolation=InterpolationMode.NEAREST)
        return resized_image, mask

    def __repr__(self) -> str:
        return f"Resize(height={self.size[0]}, width={self.size[1]})"


class RandomVerticalFlip:
    """With the given probability, flip image and mask top to bottom."""

    def __init__(self, probability: float = 0.1) -> None:
        self.probability: float = probability

    def __call__(self, image: torch.Tensor,
                 mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        if random.random() < self.probability:
            image = vision_functional.vflip(image)
            mask = vision_functional.vflip(mask) if mask is not None else None
        return image, mask

    def __repr__(self) -> str:
        return f"RandomVerticalFlip(probability={self.probability})"


class RandomHorizontalFlip:
    """With the given probability, flip image and mask left to right."""

    def __init__(self, probability: float = 0.5) -> None:
        self.probability: float = probability

    def __call__(self, image: torch.Tensor,
                 mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        if random.random() < self.probability:
            image = vision_functional.hflip(image)
            mask = vision_functional.hflip(mask) if mask is not None else None
        return image, mask

    def __repr__(self) -> str:
        return f"RandomHorizontalFlip(probability={self.probability})"


class RandomRotation:
    """Rotate image (bilinear) and mask (nearest) by an angle drawn from [-degrees, degrees]."""

    def __init__(self, degrees: int = 0) -> None:
        self.degrees: int = degrees

    def __call__(self, image: torch.Tensor,
                 mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        angle: float = random.uniform(-self.degrees, self.degrees)
        rotated_image: torch.Tensor = vision_functional.rotate(image, angle, interpolation=InterpolationMode.BILINEAR)
        if mask is not None:
            mask = vision_functional.rotate(mask, angle, interpolation=InterpolationMode.NEAREST)
        return rotated_image, mask

    def __repr__(self) -> str:
        return f"RandomRotation(degrees={self.degrees})"


class ToTensor:
    """Convert numpy arrays to tensors: the image to float32, the mask to int64 class indices."""

    def __call__(self, image: np.ndarray | torch.Tensor,
                 mask: np.ndarray | torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        if isinstance(image, np.ndarray):
            image = torch.from_numpy(image).float()
        if isinstance(mask, np.ndarray):
            mask = torch.from_numpy(mask).long()
        return image, mask

    def __repr__(self) -> str:
        return "ToTensor(Numpy -> PyTorch Tensor)"


class Normalize:
    """
    Per-channel percentile clipping followed by Z-score scaling.

    Percentiles are taken over the non-zero (brain) voxels. Intended: mean and std over brain
    voxels only. Actual: clamping lifts the background zeros to the lower percentile, so mean
    and std cover the whole slice. This known bug is kept on purpose because the trained
    weights expect exactly this preprocessing (see the xfail test).
    """

    def __init__(self, percentile_min: float = 0.5, percentile_max: float = 99.5, epsilon: float = 1e-8) -> None:
        """
        :param percentile_min: Lower clipping percentile.
        :param percentile_max: Upper clipping percentile.
        :param epsilon: Smallest std used, to avoid division by zero.
        """
        self.percentile_min: float = percentile_min
        self.percentile_max: float = percentile_max
        self.epsilon: float = epsilon

    def __call__(self, image: torch.Tensor,
                 mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        image = image.float()
        normalized: torch.Tensor = torch.zeros_like(image)
        for channel_index in range(image.shape[0]):
            channel: torch.Tensor = image[channel_index]
            brain_voxels: torch.Tensor = channel[channel > 0]
            if brain_voxels.numel() == 0:
                normalized[channel_index] = channel
                continue

            lower: torch.Tensor = torch.quantile(brain_voxels, self.percentile_min / 100)
            upper: torch.Tensor = torch.quantile(brain_voxels, self.percentile_max / 100)
            channel = torch.clamp(channel, lower, upper)

            positive_voxels: torch.Tensor = channel[channel > 0]
            std: torch.Tensor = positive_voxels.std()
            if std < self.epsilon:
                std = torch.tensor(self.epsilon, dtype=torch.float)
            normalized[channel_index] = (channel - positive_voxels.mean()) / std
        return normalized, mask

    def __repr__(self) -> str:
        return f"Normalize(p_min={self.percentile_min}, p_max={self.percentile_max})"


def build_transform(spec: dict[str, Any]) -> Callable[..., tuple[torch.Tensor, torch.Tensor | None]]:
    """
    Create one transform from its config entry, e.g. ``{"name": "Resize", "height": 224, "width": 224}``.

    Flips read their probability from ``p`` (like every other random transform), falling back
    to the older ``probability`` key.

    :raises ValueError: If the name is unknown.
    """
    name: str | None = spec.get("name")
    probability: float = float(spec.get("p", 0.0))
    if name == "Resize":
        return Resize(height=spec["height"], width=spec["width"])
    if name == "ToTensor":
        return ToTensor()
    if name in ("RandomVerticalFlip", "RandomHorizontalFlip"):
        flip_class: type = RandomVerticalFlip if name == "RandomVerticalFlip" else RandomHorizontalFlip
        return flip_class(probability=float(spec.get("p", spec.get("probability", 0.5))))
    if name == "RandomRotation":
        return RandomRotation(degrees=spec.get("degrees", 0))
    if name == "Normalize":
        return Normalize(percentile_min=spec.get("p_min", 0.5), percentile_max=spec.get("p_max", 99.5),
                         epsilon=float(spec.get("eps", 1e-8)))
    if name == "GaussianNoise":
        return GaussianNoise(mean=float(spec.get("mean", 0.0)), std=float(spec.get("std", 0.0)), p=probability)
    if name == "GaussianBlur":
        return GaussianBlur(kernel_size=spec.get("kernel_size", 5), sigma=float(spec.get("sigma", 1.0)),
                            p=probability)
    if name == "GammaCorrection":
        return GammaCorrection(gamma_range=spec.get("gamma_range", [0.7, 1.5]), p=probability)
    if name == "BiasFieldAugmentation":
        return BiasFieldAugmentation(alpha=float(spec.get("alpha", 1.0)), p=probability)
    raise ValueError(f"Unknown transform name: {name}")


class Transforms:
    """Pipeline of transforms built from a config list and applied in order to (image, mask)."""

    def __init__(self, transform_config: TransformsConfig) -> None:
        self.transforms: list[Callable[..., tuple[torch.Tensor, torch.Tensor | None]]] = [
            build_transform(spec) for spec in transform_config.transforms
        ]

    def __call__(self, image: np.ndarray | torch.Tensor,
                 mask: np.ndarray | torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        for transform in self.transforms:
            image, mask = transform(image, mask)
        return image, mask

    def __repr__(self) -> str:
        return "\n".join(["Transforms(", *(f"  {transform}" for transform in self.transforms), ")"])
