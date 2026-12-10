import os
from pathlib import Path


def get_file_modality(filename: str) -> str:
    """
    Modality tag of a BraTS file name: the part after the last "-" and before the first ".".

    Examples: "BraTS-GLI-00000-000-t1n.nii.gz" -> "t1n", "subject-123-seg.nii" -> "seg".
    """
    return filename.split("-")[-1].split(".")[0]


def get_file_from_modality(patient_dir: Path, modality: str) -> Path:
    """
    Path of the file in `patient_dir` with the given modality tag (e.g. "t1n", "seg").

    :raises FileNotFoundError: If the patient directory does not exist.
    :raises ValueError: If no file has that modality.
    """
    if not patient_dir.exists():
        raise FileNotFoundError(f"[ERROR] Patient directory does not exist: {patient_dir}")
    for file_name in os.listdir(patient_dir):
        if get_file_modality(file_name) == modality:
            return patient_dir / file_name
    raise ValueError(f"[ERROR] Modality '{modality}' not found in directory: {patient_dir}")


def get_all_file_types(raw_path: str) -> list[str]:
    """
    Sorted, unique modality tags of all NIfTI files anywhere under `raw_path` (case-insensitive).

    :raises FileNotFoundError: If `raw_path` does not exist.
    """
    if not os.path.exists(raw_path):
        raise FileNotFoundError(f"[ERROR] Raw data directory does not exist: {raw_path}")
    file_types: set[str] = set()
    for _directory, _subdirectories, file_names in os.walk(raw_path):
        for file_name in file_names:
            lowercase_name: str = file_name.lower()
            if lowercase_name.endswith((".nii.gz", ".nii")) and get_file_modality(lowercase_name):
                file_types.add(get_file_modality(lowercase_name))
    return sorted(file_types)
