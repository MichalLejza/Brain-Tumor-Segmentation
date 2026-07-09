import pytest
import torch
import numpy as np

from src.core.dataset_handler.transforms import (
    Resize,
    ToTensor,
    RandomHorizontalFlip,
    RandomVerticalFlip,
    RandomRotation,
    Normalize,
    GaussianNoise,
    GaussianBlur,
    GammaCorrection,
    BiasFieldAugmentation,
    Transforms
)
from src.core.config.dataclasses import TransformsConfig

@pytest.fixture
def sample_transforms_list():
    transforms_list = TransformsConfig([
        {"name": "ToTensor"},
        {"name": "Resize", "height": 128, "width": 128},
        {"name": "RandomHorizontalFlip", "probability": 1.0},
        {"name": "RandomRotation", "degrees": 10},
        {"name": "Normalize", "p_min": 1, "p_max": 99},
        {"name": "GaussianNoise", "mean": 0.0, "std": 0.0},
        {"name": "GaussianBlur", "kernel_size": 5, "sigma": 0.1},
        {"name": "GammaCorrection", "gamma_range": (0.7, 1.5)},
        {"name": "BiasFieldAugmentation", "alpha": 0.5},
    ])
    return transforms_list

@pytest.fixture
def sample_image_pytorch():
    return torch.rand(4, 218, 182).float()

@pytest.fixture
def sample_mask_pytorch():
    mask_np = np.zeros((1, 218, 182), dtype=np.int64)
    mask_np[:, 2:5, 2:5] = 1
    return torch.from_numpy(mask_np)

@pytest.fixture
def sample_image_numpy():
    return np.random.rand(4, 218, 182).astype(np.float32)

@pytest.fixture
def sample_mask_numpy():
    mask_np = np.zeros((1, 218, 182), dtype=np.int64)
    mask_np[:, 2:5, 2:5] = 1
    return mask_np


def test_resize_with_mask(sample_image_pytorch, sample_mask_pytorch):
    transform = Resize(height=128, width=128)
    img, mask = transform(sample_image_pytorch, sample_mask_pytorch)

    assert img.shape == (4, 128, 128)
    assert mask.shape == (1, 128, 128)
    assert set(mask.unique().tolist()) <= {0, 1}  # class labels preserved
    assert isinstance(img, torch.Tensor)
    assert isinstance(mask, torch.Tensor)


def test_resize_without_mask(sample_image_pytorch):
    transform = Resize(height=128, width=128)
    img, mask = transform(sample_image_pytorch)

    assert img.shape == (4, 128, 128)
    assert mask is None
    assert isinstance(img, torch.Tensor)


def test_to_tensor_with_mask(sample_image_numpy, sample_mask_numpy):
    transform = ToTensor()
    img, mask = transform(sample_image_numpy, sample_mask_numpy)

    assert img.dtype == torch.float32
    assert mask.dtype == torch.int64
    assert img.shape == sample_image_numpy.shape
    assert mask.shape == sample_mask_numpy.shape
    assert isinstance(img, torch.Tensor)
    assert isinstance(mask, torch.Tensor)
    assert torch.allclose(img, torch.from_numpy(sample_image_numpy).float())
    assert torch.equal(mask, torch.from_numpy(sample_mask_numpy).long())


def test_to_tensor_without_mask(sample_image_numpy):
    transform = ToTensor()
    img, mask = transform(sample_image_numpy)

    assert isinstance(img, torch.Tensor)
    assert mask is None
    assert img.dtype == torch.float32
    assert img.shape == sample_image_numpy.shape


def test_horizontal_flip_with_mask(sample_image_pytorch, sample_mask_pytorch):
    transform = RandomHorizontalFlip(probability=1.0)
    img, mask = transform(
        sample_image_pytorch.clone(), sample_mask_pytorch.clone()
    )

    assert isinstance(img, torch.Tensor)
    assert isinstance(mask, torch.Tensor)
    assert img.dtype == torch.float32
    assert mask.dtype == torch.int64
    assert img.shape == sample_image_pytorch.shape
    assert mask.shape == sample_mask_pytorch.shape
    assert torch.equal(img, torch.flip(sample_image_pytorch, dims=[2]))
    assert torch.equal(mask, torch.flip(sample_mask_pytorch, dims=[2]))


def test_horizontal_flip_without_mask(sample_image_pytorch):
    transform = RandomHorizontalFlip(probability=1.0)
    img, mask = transform(sample_image_pytorch.clone(), None)

    assert isinstance(img, torch.Tensor)
    assert img.dtype == torch.float32
    assert img.shape == sample_image_pytorch.shape
    assert torch.equal(img, torch.flip(sample_image_pytorch, dims=[2]))
    assert mask is None


def test_vertical_flip_with_mask(sample_image_pytorch, sample_mask_pytorch):
    transform = RandomVerticalFlip(probability=1.0)
    img, mask = transform(
        sample_image_pytorch.clone(), sample_mask_pytorch.clone()
    )

    assert isinstance(img, torch.Tensor)
    assert isinstance(mask, torch.Tensor)
    assert img.dtype == torch.float32
    assert mask.dtype == torch.int64
    assert img.shape == sample_image_pytorch.shape
    assert mask.shape == sample_mask_pytorch.shape
    assert torch.equal(img, torch.flip(sample_image_pytorch, dims=[1]))
    assert torch.equal(mask, torch.flip(sample_mask_pytorch, dims=[1]))


def test_vertical_flip_without_mask(sample_image_pytorch):
    transform = RandomVerticalFlip(probability=1.0)
    img, mask = transform(sample_image_pytorch.clone(), None)

    assert isinstance(img, torch.Tensor)
    assert img.dtype == torch.float32
    assert img.shape == sample_image_pytorch.shape
    assert torch.equal(img, torch.flip(sample_image_pytorch, dims=[1]))
    assert mask is None


def test_rotation_preserves_shape(sample_image_pytorch, sample_mask_pytorch):
    transform = RandomRotation(degrees=20)
    img, mask = transform(sample_image_pytorch, sample_mask_pytorch)

    assert img.shape == sample_image_pytorch.shape
    assert mask.shape == sample_mask_pytorch.shape
    assert isinstance(img, torch.Tensor)
    assert isinstance(mask, torch.Tensor)
    assert img.dtype == torch.float32
    assert mask.dtype == torch.int64


def test_rotation_without_mask(sample_image_pytorch):
    transform = RandomRotation(degrees=20)
    img, mask = transform(sample_image_pytorch, None)

    assert img.shape == sample_image_pytorch.shape
    assert isinstance(img, torch.Tensor)
    assert img.dtype == torch.float32
    assert mask is None


def test_normalize_with_mask(sample_image_pytorch, sample_mask_pytorch):
    transform = Normalize(percentile_min=1, percentile_max=99)
    img, mask = transform(sample_image_pytorch.clone(), sample_mask_pytorch.clone())

    nz = img[img != 0]
    if nz.numel() > 0:
        assert abs(nz.mean().item()) < 0.1
    assert torch.equal(mask, sample_mask_pytorch)
    assert img.shape == sample_image_pytorch.shape
    assert mask.shape == sample_mask_pytorch.shape
    assert isinstance(img, torch.Tensor)
    assert isinstance(mask, torch.Tensor)
    assert img.dtype == torch.float32
    assert mask.dtype == torch.int64


def test_normalize_without_mask(sample_image_pytorch):
    transform = Normalize(percentile_min=1, percentile_max=99)
    img, mask = transform(sample_image_pytorch.clone())

    nz = img[img != 0]
    if nz.numel() > 0:
        assert abs(nz.mean().item()) < 0.1
    assert img.shape == sample_image_pytorch.shape
    assert isinstance(img, torch.Tensor)
    assert img.dtype == torch.float32
    assert mask is None


def test_gaussian_noise_with_mask(sample_image_pytorch, sample_mask_pytorch):
    transform = GaussianNoise(mean=0.0, std=0.05)
    out_img, out_mask = transform(sample_image_pytorch.clone(), sample_mask_pytorch.clone())

    assert out_img.shape == sample_image_pytorch.shape
    assert out_img.dtype == sample_image_pytorch.dtype
    assert torch.equal(out_mask, sample_mask_pytorch)
    assert not torch.equal(out_img, sample_image_pytorch)


def test_gaussian_noise_works_without_mask(sample_image_pytorch):
    transform = GaussianNoise(std=0.1)
    out_img, out_mask = transform(sample_image_pytorch.clone(), mask=None)

    assert out_img.shape == sample_image_pytorch.shape
    assert out_mask is None


def test_gaussian_blur_with_mask(sample_image_pytorch, sample_mask_pytorch):
    transform = GaussianBlur(kernel_size=5, sigma=1.0)
    out_img, out_mask = transform(sample_image_pytorch.clone(), sample_mask_pytorch.clone())
    assert out_img.shape == sample_image_pytorch.shape
    assert out_mask.shape == sample_mask_pytorch.shape
    assert not torch.equal(out_img, sample_image_pytorch)


def test_gaussian_blur_without_mask(sample_image_pytorch):
    transform = GaussianBlur(kernel_size=3, sigma=0.8)
    out_img, out_mask = transform(sample_image_pytorch.clone(), None)

    assert out_img.shape == sample_image_pytorch.shape
    assert out_mask is None


def test_gamma_correction_with_mask(sample_image_pytorch, sample_mask_pytorch):
    transform = GammaCorrection(gamma_range=(0.5, 1.5))
    out_img, out_mask = transform(sample_image_pytorch.clone(), sample_mask_pytorch.clone())

    assert out_img.shape == sample_image_pytorch.shape
    assert out_mask.shape == sample_mask_pytorch.shape
    assert torch.isfinite(out_img).all()
    assert torch.equal(out_mask, sample_mask_pytorch)


def test_gamma_correction_without_mask(sample_image_pytorch):
    transform = GammaCorrection()
    out_img, out_mask = transform(sample_image_pytorch.clone(), None)

    assert out_img.shape == sample_image_pytorch.shape
    assert out_mask is None


def test_bias_field_with_mask(sample_image_pytorch, sample_mask_pytorch):
    transform = BiasFieldAugmentation(alpha=0.5)
    out_img, out_mask = transform(sample_image_pytorch.clone(), sample_mask_pytorch.clone())

    assert out_img.shape == sample_image_pytorch.shape
    assert out_mask.shape == sample_mask_pytorch.shape
    assert not torch.equal(out_img, sample_image_pytorch)
    assert torch.isfinite(out_img).all()
    assert torch.equal(out_mask, sample_mask_pytorch)


def test_bias_field_without_mask(sample_image_pytorch):
    transform = BiasFieldAugmentation(alpha=0.3)
    out_img, out_mask = transform(sample_image_pytorch.clone(), None)

    assert out_img.shape == sample_image_pytorch.shape
    assert out_mask is None


def test_transform_initialization(sample_transforms_list):
    pipeline = Transforms(transform_config=sample_transforms_list)

    assert len(pipeline.transforms) == len(sample_transforms_list.transforms)
    assert isinstance(pipeline.transforms[0], ToTensor)
    assert isinstance(pipeline.transforms[1], Resize)
    assert isinstance(pipeline.transforms[2], RandomHorizontalFlip)
    assert isinstance(pipeline.transforms[3], RandomRotation)
    assert isinstance(pipeline.transforms[4], Normalize)
    assert isinstance(pipeline.transforms[5], GaussianNoise)
    assert isinstance(pipeline.transforms[6], GaussianBlur)
    assert isinstance(pipeline.transforms[7], GammaCorrection)
    assert isinstance(pipeline.transforms[8], BiasFieldAugmentation)


def test_transforms_with_mask(sample_transforms_list, sample_image_pytorch, sample_mask_pytorch):
    pipeline = Transforms(transform_config=sample_transforms_list)
    img, mask = pipeline(sample_image_pytorch, sample_mask_pytorch)

    assert img.shape == (4, 128, 128)
    assert mask.shape == (1, 128, 128)
    assert torch.equal(img, torch.flip(img, dims=[2])) is False
    nz = img[img != 0]
    if nz.numel() > 0:
        assert abs(nz.mean().item()) < 1.0
    assert set(mask.unique().tolist()) <= {0, 1}


def test_transforms_without_mask(sample_transforms_list, sample_image_pytorch):
    pipeline = Transforms(transform_config=sample_transforms_list)
    img, mask = pipeline(sample_image_pytorch)

    assert img.shape == (4, 128, 128)
    assert mask is None
    assert torch.equal(img, torch.flip(img, dims=[2])) is False
    nz = img[img != 0]
    if nz.numel() > 0:
        assert abs(nz.mean().item()) < 1.0
    assert not torch.equal(img, sample_image_pytorch)
