from pathlib import Path

import numpy as np
import pytest

from segmentation.data.preprocessing.filter_slices import (
    filter_all_black_photos,
    filter_data_black,
    filter_no_tumor_photos,
    filter_photos_without_tumor_by_percentage,
)


def write_slice(patient: Path, slice_index: int, brain_fraction: float, tumor: bool = False) -> None:
    """Write a 10x10 slice whose first `brain_fraction` of pixels are brain, plus its mask."""
    patient.mkdir(parents=True, exist_ok=True)
    image: np.ndarray = np.zeros((4, 10, 10), dtype=np.float32)
    brain_pixel_count: int = int(round(brain_fraction * 100))
    image.reshape(4, -1)[:, :brain_pixel_count] = 1.0
    mask: np.ndarray = np.zeros((1, 10, 10), dtype=np.uint8)
    if tumor:
        mask[0, 0, 0] = 2
    np.save(patient / f"slice_{slice_index:03d}.npy", image)
    np.save(patient / f"mask_{slice_index:03d}.npy", mask)


def remaining_slices(patient: Path) -> list[int]:
    """Indices of the slices still on disk."""
    return sorted(int(path.stem.split("_")[1]) for path in patient.glob("slice_*.npy"))


def test_filter_all_black_keeps_exactly_one_black_slice(tmp_path: Path) -> None:
    for slice_index in range(4):
        write_slice(tmp_path, slice_index, brain_fraction=0.0)
    write_slice(tmp_path, 4, brain_fraction=0.5)

    assert filter_all_black_photos(tmp_path) == 3
    assert remaining_slices(tmp_path) == [0, 4]
    assert sorted(path.name for path in tmp_path.glob("mask_*.npy")) == ["mask_000.npy", "mask_004.npy"]


def test_filter_all_black_with_single_black_slice_removes_nothing(tmp_path: Path) -> None:
    write_slice(tmp_path, 0, brain_fraction=0.0)
    write_slice(tmp_path, 1, brain_fraction=0.3)
    assert filter_all_black_photos(tmp_path) == 0


def test_filter_data_black_runs_on_every_patient(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    for patient in ("a", "b"):
        for slice_index in range(3):
            write_slice(tmp_path / patient, slice_index, brain_fraction=0.0)
    filter_data_black(tmp_path)

    assert remaining_slices(tmp_path / "a") == [0] and remaining_slices(tmp_path / "b") == [0]
    assert "Removed 4 black photos" in capsys.readouterr().out


def test_tumor_filter_never_removes_tumor_slices(tmp_path: Path) -> None:
    for slice_index in range(5):
        write_slice(tmp_path, slice_index, brain_fraction=0.05, tumor=True)
    removed: int = filter_photos_without_tumor_by_percentage(tmp_path, {(0, 100): 0.0})
    assert removed == 0 and remaining_slices(tmp_path) == list(range(5))


def test_tumor_filter_applies_keep_ratio_per_brain_size_bin(tmp_path: Path) -> None:
    for slice_index in range(4):  # small brain area (3%) -> bin (0, 5], keep 50%
        write_slice(tmp_path, slice_index, brain_fraction=0.03)
    for slice_index in range(4, 8):  # large brain area (60%) -> bin (50, 100], keep all
        write_slice(tmp_path, slice_index, brain_fraction=0.6)

    removed: int = filter_photos_without_tumor_by_percentage(tmp_path, {(0, 5): 0.5, (50, 100): 1.0})

    remaining: list[int] = remaining_slices(tmp_path)
    assert removed == 2
    assert len([index for index in remaining if index < 4]) == 2
    assert [index for index in remaining if index >= 4] == [4, 5, 6, 7]


def test_filter_no_tumor_photos_runs_on_every_patient(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    for patient in ("a", "b"):
        for slice_index in range(2):
            write_slice(tmp_path / patient, slice_index, brain_fraction=0.5)
    filter_no_tumor_photos(tmp_path, {(0, 100): 0.0})

    assert remaining_slices(tmp_path / "a") == [] and remaining_slices(tmp_path / "b") == []
    assert "Removed 4 tumor-free photos" in capsys.readouterr().out
