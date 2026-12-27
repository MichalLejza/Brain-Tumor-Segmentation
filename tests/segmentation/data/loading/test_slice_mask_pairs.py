from pathlib import Path

import numpy as np
import pytest

from segmentation.data import load_patient_slices, load_slice_pair


def test_load_slice_pair_returns_requested_slice(processed_split: Path) -> None:
    patient: Path = processed_split / "0"
    image, mask = load_slice_pair(patient, 2)
    np.testing.assert_array_equal(image, np.load(patient / "slice_002.npy"))
    np.testing.assert_array_equal(mask, np.load(patient / "mask_002.npy"))


def test_load_slice_pair_uses_slice_number_not_position(processed_split: Path) -> None:
    """After filtering, slice 2 is the second file on disk but must still be loaded as number 2."""
    patient: Path = processed_split / "0"
    (patient / "slice_001.npy").unlink()
    (patient / "mask_001.npy").unlink()
    image, _mask = load_slice_pair(patient, 2)
    np.testing.assert_array_equal(image, np.load(patient / "slice_002.npy"))


def test_load_slice_pair_missing_file_raises(processed_split: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_slice_pair(processed_split / "0", 99)


def test_load_patient_slices_skips_slices_without_mask(tmp_path: Path) -> None:
    """A missing mask in the middle must not shift later slices onto the wrong masks."""
    for slice_index in (0, 1, 2):
        np.save(tmp_path / f"slice_{slice_index:03d}.npy", np.full((4, 8, 8), slice_index, dtype=np.float32))
        np.save(tmp_path / f"mask_{slice_index:03d}.npy", np.full((1, 8, 8), slice_index, dtype=np.uint8))
    (tmp_path / "mask_001.npy").unlink()

    pairs: list[tuple[np.ndarray, np.ndarray]] = load_patient_slices(tmp_path)
    assert [(int(image[0, 0, 0]), int(mask[0, 0, 0])) for image, mask in pairs] == [(0, 0), (2, 2)]
