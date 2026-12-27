from collections.abc import Callable
from pathlib import Path

import pytest

from segmentation.data.preprocessing.dataset_statistics import percent_bucket, print_data_stats


def test_print_data_stats_reports_counts(
    tmp_path: Path,
    make_patient: Callable[..., Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    make_patient(tmp_path / "train" / "0", slice_count=3)
    make_patient(tmp_path / "train" / "1", slice_count=2)
    make_patient(tmp_path / "val" / "2", slice_count=1)
    (tmp_path / "test").mkdir()

    print_data_stats(str(tmp_path))
    output: str = capsys.readouterr().out
    train_section: str = output.split("TRAIN")[1].split("VAL")[0]
    assert "Number of patients:    2" in train_section
    assert "Number of slices:    5" in train_section


def test_print_data_stats_missing_dir_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        print_data_stats(str(tmp_path / "nope"))


@pytest.mark.parametrize("fraction, bucket", [(0.0, None), (0.03, "0-5%"), (0.12, "10-15%"), (1.0, None)])
def test_percent_bucket(fraction: float, bucket: str | None) -> None:
    assert percent_bucket(fraction) == bucket
