from collections.abc import Callable
from pathlib import Path

import numpy as np

from segmentation.data import DatasetIndexer


def short_path(path: str | None) -> str | None:
    """Make a path readable: '/tmp/.../train/0/slice_000.npy' -> '0/slice_000.npy'."""
    return None if path is None else "/".join(Path(path).parts[-2:])


def short_names(pairs: list[tuple[str, str | None]]) -> list[tuple[str | None, str | None]]:
    return [(short_path(image_path), short_path(mask_path)) for image_path, mask_path in pairs]


def test_indexes_all_slices_with_their_masks(processed_split: Path) -> None:
    pairs: list[tuple[str, str | None]] = DatasetIndexer(str(processed_split), percent=1.0).get_split()
    assert short_names(pairs) == [
        ("0/slice_000.npy", "0/mask_000.npy"),
        ("0/slice_001.npy", "0/mask_001.npy"),
        ("0/slice_002.npy", "0/mask_002.npy"),
        ("1/slice_000.npy", "1/mask_000.npy"),
        ("1/slice_001.npy", "1/mask_001.npy"),
    ]


def test_slice_without_mask_is_paired_with_none(processed_split: Path) -> None:
    (processed_split / "1" / "mask_001.npy").unlink()
    pairs: list[tuple[str, str | None]] = DatasetIndexer(str(processed_split), 1.0).get_split()
    mask_by_slice: dict[str | None, str | None] = dict(short_names(pairs))
    assert mask_by_slice["1/slice_001.npy"] is None
    assert mask_by_slice["1/slice_000.npy"] == "1/mask_000.npy"


def test_masks_are_matched_by_id_not_by_position(tmp_path: Path) -> None:
    """If a slice in the middle was filtered out, later masks must not shift."""
    patient: Path = tmp_path / "split" / "7"
    patient.mkdir(parents=True)
    for patient_number in (0, 2, 5):
        np.save(patient / f"slice_{patient_number:03d}.npy", np.zeros((4, 2, 2), np.float32))
        np.save(patient / f"mask_{patient_number:03d}.npy", np.zeros((1, 2, 2), np.uint8))

    for image_path, mask_path in DatasetIndexer(str(tmp_path / "split"), 1.0).get_split():
        assert Path(image_path).name.replace("slice_", "") == Path(mask_path).name.replace("mask_", "")


def test_files_at_split_root_are_ignored(processed_split: Path) -> None:
    (processed_split / "README.txt").write_text("not a patient")
    assert len(DatasetIndexer(str(processed_split), 1.0).get_split()) == 5


def test_percent_selects_a_subset(processed_split: Path, make_patient: Callable[..., Path]) -> None:
    for patient_number in range(2, 10):
        make_patient(processed_split / str(patient_number), slice_count=5)  # 5 + 40 = 45 slices
    pairs: list[tuple[str, str | None]] = DatasetIndexer(str(processed_split), percent=0.2).get_split()
    assert len(pairs) == 9
    assert len(set(pairs)) == 9  # no duplicates


def test_percent_subset_is_reproducible(processed_split: Path, make_patient: Callable[..., Path]) -> None:
    for patient_number in range(2, 10):
        make_patient(processed_split / str(patient_number), slice_count=5)
    first: list[tuple[str, str | None]] = DatasetIndexer(str(processed_split), percent=0.3).get_split()
    second: list[tuple[str, str | None]] = DatasetIndexer(str(processed_split), percent=0.3).get_split()
    assert first == second


def test_empty_split_gives_empty_index(tmp_path: Path) -> None:
    (tmp_path / "empty").mkdir()
    assert DatasetIndexer(str(tmp_path / "empty"), 1.0).get_split() == []
