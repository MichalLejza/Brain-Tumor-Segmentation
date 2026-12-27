from collections.abc import Callable
from typing import Any

import numpy as np
import torch

from segmentation.config import TransformsConfig
from segmentation.data.transforms.augmentations import (
    BiasFieldAugmentation,
    GammaCorrection,
    GaussianBlur,
    GaussianNoise,
    Normalize,
    RandomHorizontalFlip,
    RandomRotation,
    RandomVerticalFlip,
    Resize,
    ToTensor,
)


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
