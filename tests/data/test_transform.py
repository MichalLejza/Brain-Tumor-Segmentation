import random
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from segmentation.config import TransformsConfig, load_config
from segmentation.data.transforms import (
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

@pytest.fixture
def image() -> torch.Tensor:
    """4-channel 64x48 'MRI' with a zero background and a bright rectangular brain."""
    brain_image: torch.Tensor = torch.zeros(4, 64, 48)
    brain_image[:, 16:48, 12:36] = 100 + 10 * torch.randn(4, 32, 24)
    return brain_image


@pytest.fixture
def mask() -> torch.Tensor:
    labels: torch.Tensor = torch.zeros(1, 64, 48, dtype=torch.long)
    labels[:, 20:30, 15:25] = 1
    labels[:, 30:40, 20:30] = 3
    return labels


@pytest.fixture(
    params=[
        GaussianNoise(mean=0.0, std=0.5, p=1.0),
        GaussianBlur(kernel_size=5, sigma=1.0, p=1.0),
        GammaCorrection(gamma_range=[0.5, 0.6], p=1.0),
        BiasFieldAugmentation(alpha=0.5, p=1.0),
    ],
    ids=["noise", "blur", "gamma", "bias_field"],
)
def intensity_transform(request: pytest.FixtureRequest) -> Callable[..., tuple[torch.Tensor, torch.Tensor | None]]:
    """Every intensity augmentation, configured to always apply."""
    return request.param


@pytest.fixture(
    params=[GaussianNoise(std=0.5, p=0.0), GaussianBlur(p=0.0), GammaCorrection(p=0.0), BiasFieldAugmentation(p=0.0)],
    ids=["noise", "blur", "gamma", "bias_field"],
)
def disabled_intensity_transform(
    request: pytest.FixtureRequest,
) -> Callable[..., tuple[torch.Tensor, torch.Tensor | None]]:
    """Every intensity augmentation, configured to never apply."""
    return request.param


def test_to_tensor_converts_dtypes() -> None:
    raw_image: np.ndarray = np.random.rand(4, 64, 48).astype(np.float64)
    raw_mask: np.ndarray = np.random.randint(0, 4, (1, 64, 48)).astype(np.uint8)
    out_image, out_mask = ToTensor()(raw_image, raw_mask)

    assert out_image.dtype == torch.float32 and out_mask.dtype == torch.int64
    assert torch.allclose(out_image, torch.from_numpy(raw_image).float())
    assert torch.equal(out_mask, torch.from_numpy(raw_mask).long())


def test_to_tensor_without_mask() -> None:
    out_image, out_mask = ToTensor()(np.zeros((4, 64, 48), dtype=np.float32))
    assert isinstance(out_image, torch.Tensor) and out_mask is None


def test_to_tensor_passes_tensors_through(image: torch.Tensor, mask: torch.Tensor) -> None:
    out_image, out_mask = ToTensor()(image, mask)
    assert out_image is image and out_mask is mask


def test_resize_changes_spatial_size(image: torch.Tensor, mask: torch.Tensor) -> None:
    out_image, out_mask = Resize(32, 40)(image, mask)
    assert out_image.shape == (4, 32, 40)
    assert out_mask.shape == (1, 32, 40)


def test_resize_keeps_mask_labels_discrete(image: torch.Tensor, mask: torch.Tensor) -> None:
    """Nearest-neighbour for masks: no interpolated values like 0.5 or 2."""
    _image, out_mask = Resize(37, 29)(image, mask)
    assert set(out_mask.unique().tolist()) <= {0, 1, 3}
    assert out_mask.dtype == torch.int64


def test_resize_without_mask(image: torch.Tensor) -> None:
    out_image, out_mask = Resize(32, 32)(image)
    assert out_image.shape == (4, 32, 32) and out_mask is None


@pytest.mark.parametrize("transform_cls, dim", [(RandomHorizontalFlip, 2), (RandomVerticalFlip, 1)])
def test_flip_always_applied_with_probability_one(
    transform_cls: type,
    dim: int,
    image: torch.Tensor,
    mask: torch.Tensor,
) -> None:
    out_image, out_mask = transform_cls(probability=1.0)(image.clone(), mask.clone())
    assert torch.equal(out_image, torch.flip(image, dims=[dim]))
    assert torch.equal(out_mask, torch.flip(mask, dims=[dim]))


@pytest.mark.parametrize("transform_cls", [RandomHorizontalFlip, RandomVerticalFlip])
def test_flip_never_applied_with_probability_zero(transform_cls: type, image: torch.Tensor, mask: torch.Tensor) -> None:
    out_image, out_mask = transform_cls(probability=0.0)(image, mask)
    assert torch.equal(out_image, image) and torch.equal(out_mask, mask)


@pytest.mark.parametrize("transform_cls", [RandomHorizontalFlip, RandomVerticalFlip])
def test_flip_without_mask(transform_cls: type, image: torch.Tensor) -> None:
    out_image, out_mask = transform_cls(probability=1.0)(image)
    assert out_image.shape == image.shape and out_mask is None


def test_rotation_by_zero_degrees_is_identity(image: torch.Tensor, mask: torch.Tensor) -> None:
    out_image, out_mask = RandomRotation(degrees=0)(image, mask)
    assert torch.allclose(out_image, image)
    assert torch.equal(out_mask, mask)


def test_rotation_keeps_shapes_and_mask_labels(image: torch.Tensor, mask: torch.Tensor) -> None:
    out_image, out_mask = RandomRotation(degrees=30)(image, mask)
    assert out_image.shape == image.shape and out_mask.shape == mask.shape
    assert set(out_mask.unique().tolist()) <= {0, 1, 3}


def test_rotation_samples_angle_within_range(
    monkeypatch: pytest.MonkeyPatch,
    image: torch.Tensor,
    mask: torch.Tensor,
) -> None:
    """Force the largest allowed angle; it must be requested as U(-d, d) and move the mask."""
    requested: list[tuple[float, float]] = []

    def largest_angle(low: float, high: float) -> float:
        requested.append((low, high))
        return high

    monkeypatch.setattr(random, "uniform", largest_angle)

    _image, out_mask = RandomRotation(degrees=30)(image, mask)

    assert requested == [(-30, 30)]
    assert not torch.equal(out_mask, mask)


def test_rotation_moves_image_and_mask_consistently() -> None:
    """A mask equal to (image > 0) must stay equal to it after rotation."""
    square_image: torch.Tensor = torch.zeros(1, 33, 33)
    square_image[:, 5:15, 8:28] = 1.0
    square_mask: torch.Tensor = (square_image > 0).long()

    out_image, out_mask = RandomRotation(degrees=45)(square_image, square_mask)
    agreement: torch.Tensor = ((out_image > 0.5).long() == out_mask).float().mean()
    assert agreement > 0.97


def test_normalize_returns_mask_unchanged(image: torch.Tensor, mask: torch.Tensor) -> None:
    out_image, out_mask = Normalize()(image, mask)
    assert out_mask is mask
    assert out_image.shape == image.shape and out_image.dtype == torch.float32


def test_normalize_leaves_empty_channel_untouched(image: torch.Tensor) -> None:
    image[2] = 0.0
    out_image, _mask = Normalize()(image)
    assert torch.equal(out_image[2], torch.zeros(64, 48))


def test_normalize_clips_outliers(image: torch.Tensor) -> None:
    image[0, 30, 20] = 1e6  # a single hot pixel
    out_image, _mask = Normalize(percentile_min=0.5, percentile_max=99.5)(image)
    assert out_image[0].max() < 10  # would be ~ thousands of std without clipping


def test_normalize_channels_independently(image: torch.Tensor) -> None:
    image[1] *= 50
    out_image, _mask = Normalize()(image)
    assert torch.allclose(out_image[0].mean(), out_image[1].mean(), atol=0.1)


@pytest.mark.xfail(
    strict=True,
    reason="Known bug: clamping to the lower percentile lifts background zeros, so mean/std "
           "are computed over the whole slice instead of over brain (non-zero) voxels only.",
)
def test_normalize_uses_brain_voxels_only(image: torch.Tensor) -> None:
    out_image, _mask = Normalize()(image)
    brain: torch.Tensor = out_image[:, 16:48, 12:36]
    assert brain.mean().item() == pytest.approx(0.0, abs=0.05)
    assert brain.std().item() == pytest.approx(1.0, abs=0.1)


def test_intensity_transform_changes_image_only(
    intensity_transform: Callable[..., tuple[torch.Tensor, torch.Tensor | None]],
    image: torch.Tensor,
    mask: torch.Tensor,
) -> None:
    out_image, out_mask = intensity_transform(image.clone(), mask.clone())
    assert out_image.shape == image.shape
    assert torch.isfinite(out_image).all()
    assert not torch.equal(out_image, image)
    assert torch.equal(out_mask, mask)


def test_intensity_transform_without_mask(
    intensity_transform: Callable[..., tuple[torch.Tensor, torch.Tensor | None]],
    image: torch.Tensor,
) -> None:
    out_image, out_mask = intensity_transform(image.clone())
    assert out_image.shape == image.shape and out_mask is None


def test_intensity_transform_skipped_with_probability_zero(
    disabled_intensity_transform: Callable[..., tuple[torch.Tensor, torch.Tensor | None]],
    image: torch.Tensor,
) -> None:
    out_image, _mask = disabled_intensity_transform(image)
    assert torch.equal(out_image, image)


def test_gaussian_noise_has_requested_std() -> None:
    out_image, _mask = GaussianNoise(mean=0.0, std=0.2, p=1.0)(torch.zeros(4, 128, 128))
    assert out_image.std().item() == pytest.approx(0.2, rel=0.05)


def test_gamma_correction_preserves_intensity_range(image: torch.Tensor) -> None:
    out_image, _mask = GammaCorrection(gamma_range=(0.5, 2.0), p=1.0)(image)
    assert out_image.min().item() == pytest.approx(image.min().item(), abs=1e-4)
    assert out_image.max().item() == pytest.approx(image.max().item(), abs=1e-3)


def test_bias_field_is_multiplicative(image: torch.Tensor) -> None:
    """Background zeros must stay zero under a multiplicative field."""
    out_image, _mask = BiasFieldAugmentation(alpha=0.5, p=1.0)(image)
    assert torch.all(out_image[:, :16, :] == 0)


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
