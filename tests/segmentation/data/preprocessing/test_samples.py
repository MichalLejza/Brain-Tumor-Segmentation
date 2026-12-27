from collections.abc import Callable
from pathlib import Path

from segmentation.data.preprocessing import create_samples


def test_create_samples_copies_random_patients(
    processed_split: Path,
    make_patient: Callable[..., Path],
    tmp_path: Path,
) -> None:
    for patient_number in range(2, 6):
        make_patient(processed_split / str(patient_number), slice_count=1)
    create_samples(str(processed_split), number_of_samples=3, sample_path=str(tmp_path / "s"))

    copied: list[Path] = list((tmp_path / "s").iterdir())
    assert len(copied) == 3
    for patient in copied:
        original: Path = processed_split / patient.name
        assert sorted(path.name for path in patient.iterdir()) == sorted(path.name for path in original.iterdir())
