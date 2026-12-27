from collections.abc import Callable
from pathlib import Path

import numpy as np

from segmentation.data.preprocessing import filter_damaged_photos


def test_filter_damaged_photos_dry_run_keeps_folders(
    tmp_path: Path,
    make_brats_case: Callable[..., dict[str, np.ndarray]],
) -> None:
    make_brats_case(tmp_path / "train" / "bad", scale=1000)
    filter_damaged_photos(str(tmp_path), threshold_p99=5000, dry_run=True)
    assert (tmp_path / "train" / "bad").exists()


def test_filter_damaged_photos_removes_only_suspicious_folders(
    tmp_path: Path,
    make_brats_case: Callable[..., dict[str, np.ndarray]],
) -> None:
    make_brats_case(tmp_path / "train" / "good")  # p99 ~ 3100
    make_brats_case(tmp_path / "train" / "bad", scale=1000)  # p99 ~ 100000
    filter_damaged_photos(str(tmp_path), threshold_p99=5000, dry_run=False)

    assert (tmp_path / "train" / "good").exists()
    assert not (tmp_path / "train" / "bad").exists()
