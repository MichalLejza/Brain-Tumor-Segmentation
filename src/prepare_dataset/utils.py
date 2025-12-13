import os

from src.config_load.data_load import *


def generate_unique_dir(base_path: str, name: str) -> str:
    """
    Generates a unique directory name if one already exists.
    Example:
        runs/Experiment → exists
        runs/Experiment-1 → exists
        runs/Experiment-2 → created
    """
    base = Path(base_path) / name
    if not base.exists():
        base.mkdir(parents=True)
        return str(base)

    counter = 1
    while True:
        new_dir = Path(f"{base_path}/{name}-{counter}")
        if not new_dir.exists():
            new_dir.mkdir(parents=True)
            return str(new_dir)
        counter += 1


def get_file_from_modality(patient_dir: Path, modality: str) -> Path:
    """


    :param patient_dir: Path to the patient directory
    :param modality: Modality of a file (t1n, t2f, t2w, seg...)
    :return: Full path to the file of a given modality
    """

    if not patient_dir.exists():
        raise FileNotFoundError(f"[ERROR] Patient directory does not exist: {patient_dir}")

    for file in os.listdir(patient_dir):
        if get_file_modality(file) == modality:
            return patient_dir / file

    raise ValueError(f"[ERROR] Modality '{modality}' not found in directory: {patient_dir}")


def get_file_modality(filename: str) -> str:
    """


    :param filename: Full path to a NiFTI file or just name of NiFTI file
    :return: Modality of a file (t1n, t2f, t2w, seg...)
    """

    last_part: str = filename.split('-')[-1]
    modality: str = last_part.split('.')[0]

    return modality


def get_all_file_types() -> list[str]:
    """


    :return: List of all modalities that exist across all splits
    """

    config: DatasetConfig = load_dataset_config()
    raw_path: Path = Path(config.raw_dirs.raw_dir)

    if not raw_path.exists():
        raise FileNotFoundError(f"[ERROR] Raw data directory does not exist: {raw_path}")

    file_types: set[str] = set()

    for root, dirs, files in os.walk(raw_path):
        for file in files:
            filename: str = file.lower()

            if filename.endswith((".nii.gz", ".nii")):
                ending: str = filename.split("-")[-1]
                file_type: str = ending.split(".")[0]

                if file_type:
                    file_types.add(file_type)

    return sorted(file_types)
