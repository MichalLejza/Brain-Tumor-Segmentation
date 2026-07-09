import os
from pathlib import Path


def generate_unique_dir(base_path: str, name: str) -> str:
    """
    Create (and return) a unique directory path under `base_path` for a given experiment name.

    If the directory `<base_path>/<name>` does not exist, it is created and returned.
    If it already exists, the function appends an incrementing suffix until it finds
    a free name:

        runs/Experiment       -> exists
        runs/Experiment-1     -> exists
        runs/Experiment-2     -> created and returned

    Notes:
      - The directory is created with parents=True.
      - The function returns the path as a string for convenience in logging/config.

    :param base_path: Base directory where the experiment directories should be created.
    :param name: Desired directory name (e.g., experiment name).
    :return: Full path to the created directory as a string.
    """
    base: Path = Path(base_path) / name

    # Fast path: create the base directory if it does not exist
    if not base.exists():
        base.mkdir(parents=True)
        return str(base)

    # Otherwise, search for the next available suffixed directory
    counter: int = 1
    while True:
        new_dir: Path = Path(f"{base_path}/{name}-{counter}")
        if not new_dir.exists():
            new_dir.mkdir(parents=True)
            return str(new_dir)
        counter += 1


def get_file_from_modality(patient_dir: Path, modality: str) -> Path:
    """
    Find and return a file from `patient_dir` that matches the requested modality.

    The modality is determined by `get_file_modality`, which expects filenames of the form:
        <anything>-<modality>.<ext>   (e.g., BraTS naming like "...-t1n.nii.gz")

    This function scans files in the directory and returns the first match.

    :param patient_dir: Path to a patient directory containing modality files.
    :param modality: Expected modality identifier (e.g., "t1n", "t2f", "t2w", "seg").
    :return: Full path to the file corresponding to the requested modality.
    :raises FileNotFoundError: If the patient directory does not exist.
    :raises ValueError: If no file with the requested modality is found.
    """
    if not patient_dir.exists():
        raise FileNotFoundError(f"[ERROR] Patient directory does not exist: {patient_dir}")

    # Iterate over filenames and compare extracted modality
    for file in os.listdir(patient_dir):
        if get_file_modality(file) == modality:
            return patient_dir / file

    raise ValueError(f"[ERROR] Modality '{modality}' not found in directory: {patient_dir}")


def get_file_modality(filename: str) -> str:
    """
    Extract a modality tag from a filename.

    Expected naming convention:
        <prefix>-<modality>.<ext>
    Examples:
        "BraTS-GLI-00000-000-t1n.nii.gz" -> "t1n"
        "subject-123-seg.nii"            -> "seg"

    Implementation details:
      - Takes the substring after the last '-' character.
      - Then takes the substring before the first '.' character.

    :param filename: Filename (or path string) for a NIfTI file.
    :return: Modality identifier (e.g., "t1n", "t2f", "t2w", "seg").
    """
    last_part: str = filename.split("-")[-1]
    modality: str = last_part.split(".")[0]
    return modality


def get_all_file_types(raw_path: str) -> list[str]:
    """
    Scan `raw_path` recursively and return all unique NIfTI modality identifiers.

    The modality identifier is extracted from filenames similarly to `get_file_modality`,
    but only for files with extensions ".nii.gz" or ".nii". The identifier is taken from:

        <anything>-<file_type>.nii.gz
        <anything>-<file_type>.nii

    The function returns the modalities in sorted order.

    :param raw_path: Root directory containing raw data across splits (train/val/test).
    :return: Sorted list of unique modality identifiers found in the tree.
    :raises FileNotFoundError: If `raw_path` does not exist.
    """
    if not os.path.exists(raw_path):
        raise FileNotFoundError(f"[ERROR] Raw data directory does not exist: {raw_path}")

    file_types: set[str] = set()

    # Walk through all subdirectories and collect modality tags from NIfTI files
    for root, dirs, files in os.walk(raw_path):
        for file in files:
            filename: str = file.lower()

            # Consider only NIfTI files
            if filename.endswith((".nii.gz", ".nii")):
                ending: str = filename.split("-")[-1]
                file_type: str = ending.split(".")[0]

                if file_type:
                    file_types.add(file_type)

    return sorted(file_types)
