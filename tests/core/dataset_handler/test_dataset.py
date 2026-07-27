import numpy as np
import pytest
import torch

from src.core.config import TransformsConfig
from src.core.dataset_handler.dataset import MedicalDataset
from src.core.dataset_handler.transforms import Transforms


def _save_slice(path, shape=(4, 64, 64)):
    arr = np.random.rand(*shape).astype(np.float32)
    np.save(path, arr)


def _save_mask(path, shape=(64, 64)):
    arr = np.zeros(shape, dtype=np.int64)
    arr[10:20, 10:20] = 1
    np.save(path, arr)


@pytest.fixture
def sample_files(tmp_path):
    slice_path = tmp_path / "slice_000.npy"
    mask_path = tmp_path / "mask_000.npy"
    _save_slice(slice_path)
    _save_mask(mask_path)
    return str(slice_path), str(mask_path)


# ------------------------------------------------------------------ #
# __len__
# ------------------------------------------------------------------ #

def test_dataset_len(sample_files):
    img_path, mask_path = sample_files
    ds = MedicalDataset([(img_path, mask_path)] * 5)
    assert len(ds) == 5


def test_dataset_len_empty():
    ds = MedicalDataset([])
    assert len(ds) == 0


# ------------------------------------------------------------------ #
# __getitem__ — with mask
# ------------------------------------------------------------------ #

def test_dataset_getitem_returns_tuple_with_mask(sample_files):
    img_path, mask_path = sample_files
    ds = MedicalDataset([(img_path, mask_path)])

    item = ds[0]

    assert isinstance(item, tuple)
    assert len(item) == 2


def test_dataset_getitem_image_shape(sample_files):
    img_path, mask_path = sample_files
    ds = MedicalDataset([(img_path, mask_path)])

    img, _ = ds[0]

    assert img.shape == (4, 64, 64)
    assert img.dtype == np.float32


def test_dataset_getitem_mask_shape(sample_files):
    img_path, mask_path = sample_files
    ds = MedicalDataset([(img_path, mask_path)])

    _, mask = ds[0]

    assert mask.shape == (64, 64)


# ------------------------------------------------------------------ #
# __getitem__ — without mask (mask_path is None)
# ------------------------------------------------------------------ #

def test_dataset_getitem_returns_image_only_when_no_mask(tmp_path):
    slice_path = tmp_path / "slice_000.npy"
    _save_slice(slice_path)
    ds = MedicalDataset([(str(slice_path), None)])

    item = ds[0]

    assert not isinstance(item, tuple)
    assert item.shape == (4, 64, 64)


# ------------------------------------------------------------------ #
# __getitem__ — mask_path given but file does not exist on disk
# ------------------------------------------------------------------ #

def test_dataset_getitem_returns_image_only_when_mask_file_missing(tmp_path):
    slice_path = tmp_path / "slice_000.npy"
    _save_slice(slice_path)
    missing_mask = str(tmp_path / "mask_000.npy")

    ds = MedicalDataset([(str(slice_path), missing_mask)])

    item = ds[0]

    assert not isinstance(item, tuple)


# ------------------------------------------------------------------ #
# __getitem__ — with transforms
# ------------------------------------------------------------------ #

def test_dataset_applies_transforms(sample_files):
    img_path, mask_path = sample_files
    cfg = TransformsConfig(transforms=[
        {"name": "ToTensor"},
        {"name": "Resize", "height": 32, "width": 32},
    ])
    ds = MedicalDataset([(img_path, mask_path)], transform=Transforms(cfg))

    img, mask = ds[0]

    assert isinstance(img, torch.Tensor)
    assert img.shape == (4, 32, 32)
    assert img.dtype == torch.float32


def test_dataset_without_transforms_returns_numpy(sample_files):
    img_path, mask_path = sample_files
    ds = MedicalDataset([(img_path, mask_path)])

    img, mask = ds[0]

    assert isinstance(img, np.ndarray)
    assert isinstance(mask, np.ndarray)


# ------------------------------------------------------------------ #
# Multiple samples
# ------------------------------------------------------------------ #

def test_dataset_multiple_samples_independent(tmp_path):
    paths = []
    for i in range(3):
        sp = tmp_path / f"slice_{i:03d}.npy"
        mp = tmp_path / f"mask_{i:03d}.npy"
        _save_slice(sp)
        _save_mask(mp)
        paths.append((str(sp), str(mp)))

    ds = MedicalDataset(paths)

    assert len(ds) == 3
    for i in range(3):
        img, mask = ds[i]
        assert img.shape == (4, 64, 64)
