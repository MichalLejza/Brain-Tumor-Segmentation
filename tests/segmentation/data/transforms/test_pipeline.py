from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from segmentation.config import TransformsConfig, load_config
from segmentation.data import (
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
    Transforms,
    build_transform,
)


def build_pipeline(*specs: dict[str, Any]) -> Transforms:
    return Transforms(TransformsConfig(transforms=list(specs)))


def test_pipeline_builds_transforms_in_order() -> None:
    pipeline: Transforms = build_pipeline(
        {"name": "ToTensor"},
        {"name": "Resize", "height": 32, "width": 32},
        {"name": "RandomHorizontalFlip", "probability": 0.5},
        {"name": "RandomVerticalFlip", "probability": 0.5},
        {"name": "RandomRotation", "degrees": 10},
        {"name": "Normalize", "p_min": 1, "p_max": 99, "eps": "1e-8"},
        {"name": "GaussianNoise", "std": 0.1, "p": 0.5},
        {"name": "GaussianBlur", "kernel_size": 3, "sigma": 0.5, "p": 0.5},
        {"name": "GammaCorrection", "gamma_range": [0.9, 1.1], "p": 0.5},
        {"name": "BiasFieldAugmentation", "alpha": 0.1, "p": 0.5},
    )
    assert [type(transform) for transform in pipeline.transforms] == [
        ToTensor, Resize, RandomHorizontalFlip, RandomVerticalFlip, RandomRotation,
        Normalize, GaussianNoise, GaussianBlur, GammaCorrection, BiasFieldAugmentation,
    ]
    assert pipeline.transforms[5].epsilon == pytest.approx(1e-8)


def test_pipeline_unknown_transform_raises() -> None:
    with pytest.raises(ValueError, match="Unknown transform"):
        build_pipeline({"name": "ElasticDeform"})


def test_repository_val_pipeline_end_to_end(config_path: Path) -> None:
    """The val pipeline from config.yaml turns a raw numpy slice into model input."""
    pipeline: Transforms = Transforms(load_config(config_path).val_transforms)
    raw_image: np.ndarray = np.zeros((4, 182, 218), dtype=np.float32)
    raw_image[:, 40:140, 50:170] = np.random.rand(4, 100, 120) * 1000
    raw_mask: np.ndarray = np.zeros((1, 182, 218), dtype=np.uint8)
    raw_mask[:, 80:100, 90:110] = 2

    out_image, out_mask = pipeline(raw_image, raw_mask)
    assert out_image.shape == (4, 224, 224) and out_image.dtype == torch.float32
    assert out_mask.shape == (1, 224, 224) and out_mask.dtype == torch.int64
    assert set(out_mask.unique().tolist()) == {0, 2}


@pytest.mark.parametrize("name", ["RandomHorizontalFlip", "RandomVerticalFlip"])
@pytest.mark.parametrize("key", ["p", "probability"])
def test_pipeline_reads_flip_probability(name: str, key: str) -> None:
    """config.yaml uses `p` like every other random transform; `probability` still works."""
    assert build_pipeline({"name": name, key: 0.0}).transforms[0].probability == 0.0
    assert build_pipeline({"name": name, key: 1.0}).transforms[0].probability == 1.0


def test_pipeline_flip_probability_defaults_to_half() -> None:
    assert build_pipeline({"name": "RandomHorizontalFlip"}).transforms[0].probability == 0.5


def test_build_transform_creates_single_transform() -> None:
    resize: Callable[..., tuple[torch.Tensor, torch.Tensor | None]] = build_transform(
        {"name": "Resize", "height": 8, "width": 4}
    )
    assert isinstance(resize, Resize) and resize.size == [8, 4]
