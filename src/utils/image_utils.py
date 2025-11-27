import os
import SimpleITK as sitk
import numpy as np
import yaml

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / 'config'


def get_file_from_modality(patient_dir: Path, modality: str) -> Path:
    """
    Zwraca pełną ścieżkę do pliku .nii z podaną modalnością dla danego pacjenta.
    """
    if not patient_dir.exists():
        raise FileNotFoundError(f"[ERROR] Patient directory does not exist: {patient_dir}")

    for file in os.listdir(patient_dir):
        if get_file_modality(file) == modality:
            return patient_dir / file

    raise ValueError(f"[ERROR] Modality '{modality}' not found in directory: {patient_dir}")


def get_file_modality(filename: str) -> str:
    """
    Zwraca modalność danego pliku.
    """
    last_part: str = filename.split('-')[-1]
    modality: str = last_part.split('.')[0]
    return modality


def load_dataset_config() -> dict:
    """
    Funkcja wczytuje plik 'dataset_config.yaml' i zwraca jego zawartość jako słownik
    """
    dataset_config_path: Path = CONFIG_DIR / "dataset_config.yaml"

    if not dataset_config_path.exists():
        raise FileNotFoundError(f"[ERROR] Configuration file not found: {dataset_config_path}")

    try:
        with open(dataset_config_path, "r") as f:
            config: dict = yaml.safe_load(f)
    except yaml.YAMLError as e:
        raise yaml.YAMLError(f"[ERROR] Invalid YAML syntax detected in {dataset_config_path}.\n{e}")
    except Exception as e:
        raise RuntimeError(f"[ERROR] Unexpected error while reading {dataset_config_path}.\n{e}")

    if config is None:
        raise ValueError(f"[ERROR] The configuration file '{dataset_config_path}' is empty.")

    return config

def load_model_config() -> dict:
    """
    Funkcja wczytuje plik 'model_config.yaml' i zwraca jego zawartość jako słownik
    """
    model_config_path: Path = CONFIG_DIR / 'model_config.yaml'

    if not model_config_path.exists():
        raise FileNotFoundError(f"[ERROR] Configuration file not found: {model_config_path}")

    try:
        with open(model_config_path, "r") as f:
            config: dict = yaml.safe_load(f)
    except yaml.YAMLError as e:
        raise yaml.YAMLError(f"[ERROR] Invalid YAML syntax detected in {model_config_path}.\n{e}")
    except Exception as e:
        raise RuntimeError(f"[ERROR] Unexpected error while reading {model_config_path}.\n{e}")

    if config is None:
        raise ValueError(f"[ERROR] The configuration file '{model_config_path}' is empty.")

    return config


def get_all_file_types() -> list[str]:
    """

    """
    config: dict = load_dataset_config()

    try:
        raw_dir: str = config["data"]["raw"]["raw_dir"]
    except KeyError as e:
        raise ValueError(f"[ERROR] Missing required key in dataset_config.yaml.\n{e}")

    raw_path: Path = Path(raw_dir)

    if not raw_path.exists():
        raise FileNotFoundError(f"[ERROR] Raw data directory does not exist: {raw_path}")

    if not raw_path.is_dir():
        raise NotADirectoryError(f"[ERROR] Expected directory but got file: {raw_path}")

    file_types: set[str] = set()

    for root, dirs, files in os.walk(raw_path):
        for file in files:
            filename: str = file.lower()

            if filename.endswith((".nii.gz", ".nii")):
                try:
                    ending: str = filename.split("-")[-1]
                    file_type: str = ending.split(".")[0]

                    if file_type:
                        file_types.add(file_type)

                except Exception as e:
                    raise RuntimeError(f"[ERROR] Failed to extract file type from filename '{file}'.\n{e}")

    return sorted(file_types)


def load_image_to_numpy(dir_path: str) -> dict[str, np.ndarray]:
    """

    """
    dir_path: Path = Path(dir_path)

    if not dir_path.exists():
        raise FileNotFoundError(f"[ERROR] Directory does not exist: {dir_path}")

    if not dir_path.is_dir():
        raise NotADirectoryError(f"[ERROR] Expected directory but got file: {dir_path}")

    expected_modalities = set(get_all_file_types())
    mapping: dict[str, np.ndarray] = {}

    for file in os.listdir(dir_path):
        file_path: Path = dir_path / file
        file_lower: str = file.lower()

        if not (file_lower.endswith(".nii.gz") or file_lower.endswith(".nii")):
            continue

        try:
            ending: str = file_lower.split("-")[-1]  # "t1c.nii.gz"
            file_type: str = ending.split(".")[0]    # "t1c"
        except Exception as e:
            raise RuntimeError(f"[ERROR] Cannot parse modality from filename '{file}'.\n{e}")

        if file_type not in expected_modalities:
            raise ValueError(f"[ERROR] Unknown modality '{file_type}' detected in file '{file}'.\nExpected one of: {sorted(expected_modalities)}")

        try:
            image = sitk.ReadImage(str(file_path))
            array = sitk.GetArrayFromImage(image)
            mapping[file_type] = array

        except Exception as e:
            raise RuntimeError(f"[ERROR] Failed to load image '{file_path}'.\n{e}")

    if not mapping:
        raise ValueError(f"[ERROR] No valid NIfTI images found in directory: {dir_path}")

    return mapping
