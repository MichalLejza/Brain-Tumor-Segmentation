from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from segmentation.data.preprocessing.nifti_reader import get_all_file_types, get_file_from_modality


def test_get_file_from_modality(tmp_path: Path, make_brats_case: Callable[..., dict[str, np.ndarray]]) -> None:
    make_brats_case(tmp_path)
    assert get_file_from_modality(tmp_path, "t2w").name == "BraTS-GLI-00001-000-t2w.nii.gz"


def test_get_file_from_modality_missing_modality_raises(
    tmp_path: Path,
    make_brats_case: Callable[..., dict[str, np.ndarray]],
) -> None:
    make_brats_case(tmp_path, with_seg=False)
    with pytest.raises(ValueError, match="seg"):
        get_file_from_modality(tmp_path, "seg")


def test_get_file_from_modality_missing_dir_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        get_file_from_modality(tmp_path / "nope", "t1n")


def test_get_all_file_types_is_sorted_and_recursive(
    tmp_path: Path,
    make_brats_case: Callable[..., dict[str, np.ndarray]],
) -> None:
    make_brats_case(tmp_path / "train" / "a")
    make_brats_case(tmp_path / "val" / "b", with_seg=False)
    (tmp_path / "train" / "a" / "notes-readme.txt").write_text("ignored")
    assert get_all_file_types(str(tmp_path)) == ["seg", "t1c", "t1n", "t2f", "t2w"]
