from pathlib import Path

import pytest

from src.core.dataset_handler.dataset_indexer import DatasetIndexer


def _create_patient(root: Path, patient_id: str, num_slices: int, include_masks: bool = True):
    patient_dir = root / patient_id
    patient_dir.mkdir()
    for i in range(num_slices):
        (patient_dir / f"slice_{i:03d}.npy").write_bytes(b"fake")
        if include_masks:
            (patient_dir / f"mask_{i:03d}.npy").write_bytes(b"fake")


def test_indexer_total_count(tmp_path):
    _create_patient(tmp_path, "001", 5)
    _create_patient(tmp_path, "002", 3)

    indexer = DatasetIndexer(path=str(tmp_path), percent=1.0)

    assert len(indexer.get_split()) == 8


def test_indexer_all_entries_are_tuples(tmp_path):
    _create_patient(tmp_path, "001", 3)

    indexer = DatasetIndexer(path=str(tmp_path), percent=1.0)

    for entry in indexer.get_split():
        assert isinstance(entry, tuple)
        assert len(entry) == 2


def test_indexer_masks_paired_correctly(tmp_path):
    _create_patient(tmp_path, "001", 4)

    indexer = DatasetIndexer(path=str(tmp_path), percent=1.0)

    for img_path, mask_path in indexer.get_split():
        assert mask_path is not None
        img_idx = Path(img_path).stem.replace("slice_", "")
        mask_idx = Path(mask_path).stem.replace("mask_", "")
        assert img_idx == mask_idx


def test_indexer_no_masks_gives_none(tmp_path):
    _create_patient(tmp_path, "001", 4, include_masks=False)

    indexer = DatasetIndexer(path=str(tmp_path), percent=1.0)

    for _, mask_path in indexer.get_split():
        assert mask_path is None


def test_indexer_partial_masks(tmp_path):
    patient_dir = tmp_path / "001"
    patient_dir.mkdir()
    for i in range(4):
        (patient_dir / f"slice_{i:03d}.npy").write_bytes(b"fake")
    (patient_dir / "mask_001.npy").write_bytes(b"fake")
    (patient_dir / "mask_003.npy").write_bytes(b"fake")

    indexer = DatasetIndexer(path=str(tmp_path), percent=1.0)
    split = {Path(img).stem: mask for img, mask in indexer.get_split()}

    assert split["slice_000"] is None
    assert split["slice_001"] is not None
    assert split["slice_002"] is None
    assert split["slice_003"] is not None


def test_indexer_percent_subset_size(tmp_path):
    _create_patient(tmp_path, "001", 20)

    indexer = DatasetIndexer(path=str(tmp_path), percent=0.5)

    assert len(indexer.get_split()) == 10


def test_indexer_percent_subset_is_deterministic(tmp_path):
    _create_patient(tmp_path, "001", 20)

    idx1 = DatasetIndexer(path=str(tmp_path), percent=0.5)
    idx2 = DatasetIndexer(path=str(tmp_path), percent=0.5)

    assert idx1.get_split() == idx2.get_split()


def test_indexer_empty_directory(tmp_path):
    indexer = DatasetIndexer(path=str(tmp_path), percent=1.0)

    assert indexer.get_split() == []


def test_indexer_full_percent_keeps_all(tmp_path):
    _create_patient(tmp_path, "001", 10)

    indexer = DatasetIndexer(path=str(tmp_path), percent=1.0)

    assert len(indexer.get_split()) == 10


def test_indexer_patients_iterated_in_sorted_order(tmp_path):
    _create_patient(tmp_path, "002", 2)
    _create_patient(tmp_path, "001", 3)

    indexer = DatasetIndexer(path=str(tmp_path), percent=1.0)
    patient_names = [Path(img).parent.name for img, _ in indexer.get_split()]

    assert patient_names[:3] == ["001", "001", "001"]
    assert patient_names[3:] == ["002", "002"]


def test_indexer_repr_contains_path_and_count(tmp_path):
    _create_patient(tmp_path, "001", 5)

    indexer = DatasetIndexer(path=str(tmp_path), percent=1.0)
    r = repr(indexer)

    assert str(tmp_path) in r
    assert "5" in r
