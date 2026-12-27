from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from segmentation.data.preprocessing.nifti_to_slices import (
    load_modalities,
    prepare_dataset,
    process_patient,
    save_slices,
)


def test_load_modalities_stacks_channels_in_sorted_order(
    tmp_path: Path,
    make_brats_case: Callable[..., dict[str, np.ndarray]],
) -> None:
    volumes: dict[str, np.ndarray] = make_brats_case(tmp_path)
    images, mask = load_modalities(tmp_path)

    assert images.shape == (4, 5, 6, 3) and images.dtype == np.float32
    assert mask.shape == (5, 6, 3) and mask.dtype == np.uint8
    for channel, modality in enumerate(["t1c", "t1n", "t2f", "t2w"]):
        np.testing.assert_allclose(images[channel, :, :, 1], volumes[modality][1])
    np.testing.assert_array_equal(mask[:, :, 2], volumes["seg"][2])


def test_load_modalities_without_segmentation(
    tmp_path: Path,
    make_brats_case: Callable[..., dict[str, np.ndarray]],
) -> None:
    make_brats_case(tmp_path, with_seg=False)
    images, mask = load_modalities(tmp_path)
    assert images.shape[0] == 4 and mask is None


def test_process_patient_writes_one_file_pair_per_slice(
    tmp_path: Path,
    make_brats_case: Callable[..., dict[str, np.ndarray]],
) -> None:
    volumes: dict[str, np.ndarray] = make_brats_case(tmp_path / "raw" / "17")
    process_patient(tmp_path / "raw" / "17", tmp_path / "out")

    output_dir: Path = tmp_path / "out" / "17"
    assert sorted(path.name for path in output_dir.iterdir()) == [
        "mask_000.npy", "mask_001.npy", "mask_002.npy",
        "slice_000.npy", "slice_001.npy", "slice_002.npy",
    ]
    image: np.ndarray = np.load(output_dir / "slice_001.npy")
    mask: np.ndarray = np.load(output_dir / "mask_001.npy")
    assert image.shape == (4, 5, 6) and mask.shape == (1, 5, 6)
    np.testing.assert_allclose(image[2], volumes["t2f"][1])
    np.testing.assert_array_equal(mask[0], volumes["seg"][1])


def test_save_slices_rejects_mismatched_mask(tmp_path: Path) -> None:
    images: np.ndarray = np.zeros((4, 5, 6, 3), dtype=np.float32)
    mask: np.ndarray = np.zeros((5, 6, 4), dtype=np.uint8)
    with pytest.raises(ValueError, match="does not match"):
        save_slices(images, mask, tmp_path)


def test_prepare_dataset_processes_every_split(
    tmp_path: Path,
    make_brats_case: Callable[..., dict[str, np.ndarray]],
) -> None:
    make_brats_case(tmp_path / "raw" / "train" / "0")
    make_brats_case(tmp_path / "raw" / "test" / "1")
    prepare_dataset(str(tmp_path / "raw"), str(tmp_path / "processed"))

    assert len(list((tmp_path / "processed" / "train" / "0").glob("slice_*.npy"))) == 3
    assert len(list((tmp_path / "processed" / "test" / "1").glob("mask_*.npy"))) == 3
