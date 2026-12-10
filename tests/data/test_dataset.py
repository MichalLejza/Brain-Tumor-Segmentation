from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from segmentation.config import TransformsConfig
from segmentation.data import DatasetIndexer, MedicalDataset, Transforms


@pytest.fixture
def samples(processed_split: Path) -> list[tuple[str, str | None]]:
    return DatasetIndexer(str(processed_split), 1.0).get_split()


@pytest.fixture
def to_tensor_resize() -> Transforms:
    return Transforms(TransformsConfig([
        {"name": "ToTensor"},
        {"name": "Resize", "height": 16, "width": 16},
    ]))


def test_length_matches_index(samples: list[tuple[str, str | None]]) -> None:
    assert len(MedicalDataset(samples)) == 5


def test_returns_raw_arrays_without_transform(samples: list[tuple[str, str | None]]) -> None:
    image, mask = MedicalDataset(samples)[0]
    image_path, mask_path = samples[0]

    np.testing.assert_array_equal(image, np.load(image_path))
    np.testing.assert_array_equal(mask, np.load(mask_path))


def test_applies_transform_to_image_and_mask(
    samples: list[tuple[str, str | None]],
    to_tensor_resize: Transforms,
) -> None:
    image, mask = MedicalDataset(samples, to_tensor_resize)[3]
    assert image.shape == (4, 16, 16) and image.dtype == torch.float32
    assert mask.shape == (1, 16, 16) and mask.dtype == torch.int64


def test_returns_image_only_when_mask_is_missing(
    samples: list[tuple[str, str | None]],
    to_tensor_resize: Transforms,
) -> None:
    item: np.ndarray | torch.Tensor = MedicalDataset([(samples[0][0], None)], to_tensor_resize)[0]
    assert isinstance(item, torch.Tensor) and item.shape == (4, 16, 16)


def test_returns_image_only_when_mask_file_does_not_exist(samples: list[tuple[str, str | None]]) -> None:
    item: np.ndarray | torch.Tensor = MedicalDataset([(samples[0][0], "/nonexistent/mask_000.npy")])[0]
    assert isinstance(item, np.ndarray) and item.shape == (4, 32, 32)


def test_rejects_images_without_four_modalities(tmp_path: Path) -> None:
    path: Path = tmp_path / "slice_000.npy"
    np.save(path, np.zeros((3, 8, 8), dtype=np.float32))
    with pytest.raises(AssertionError, match="Invalid image shape"):
        MedicalDataset([(str(path), None)])[0]


def test_works_with_torch_dataloader(samples: list[tuple[str, str | None]], to_tensor_resize: Transforms) -> None:
    loader: DataLoader = DataLoader(MedicalDataset(samples, to_tensor_resize), batch_size=2)
    images, masks = next(iter(loader))
    assert images.shape == (2, 4, 16, 16)
    assert masks.shape == (2, 1, 16, 16)
