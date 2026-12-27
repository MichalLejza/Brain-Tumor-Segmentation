import pytest

from segmentation.brats import get_file_modality, patient_id


@pytest.mark.parametrize(
    "filename, modality",
    [("BraTS-GLI-00000-000-t1n.nii.gz", "t1n"), ("subject-123-seg.nii", "seg"),
     ("BraTS-GLI-00000-000-t2f.nii.gz", "t2f")],
)
def test_get_file_modality(filename: str, modality: str) -> None:
    assert get_file_modality(filename) == modality


@pytest.mark.parametrize(
    "name, expected",
    [("BraTS-GLI-00000-000", "BraTS-GLI-00000"), ("BraTS-GLI-00000-001", "BraTS-GLI-00000"),
     ("case7", "case7")],
)
def test_patient_id(name: str, expected: str) -> None:
    assert patient_id(name) == expected
