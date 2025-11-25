import os
from pathlib import Path
import SimpleITK as sitk
import numpy as np
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / 'config'


def get_file_from_modality(patient_dir: Path, modality: str) -> Path:
    """
    Zwraca pełną ścieżkę do pliku .nii z podaną modalnością dla danego pacjenta.

    Args:
        patient_dir (Path): Pełna ścieżka do folderu (pacjent)
        modality (str): Modalność dla której chcemy plik

    Returns:
        Path: Pełną ścieżkę pliku z podaną modalnością

    Raises:
        FileNotFoundError: Jeśli podany folder (pacjent) nie istnieje
        ValueError: Jeśli podana modalność nie istnieje
    """
    if not patient_dir.exists():
        raise FileNotFoundError(f"[ERROR] Patient directory does not exist: {patient_dir}")

    for file in os.listdir(patient_dir):
        if get_file_modality(file) == modality:
            return patient_dir / file

    raise ValueError(f"[ERROR] Modality '{modality}' not found in directory: {patient_dir}")


def get_file_modality(filename: str) -> str:
    """


    Args:
        filename (str):

    Returns:
        str:
    """
    last_part: str = filename.split('-')[-1]
    modality: str = last_part.split('.')[0]
    return modality


def load_dataset_config() -> dict:
    """
    Funkcja wczytuje plik 'dataset_config.yaml' i zwraca jego zawartość jako słownik

    :return: Słownik z zawartością pliku 'dataset_config.yaml'
    """
    dataset_config_path: Path = CONFIG_DIR / 'dataset_config.yaml'
    with open(dataset_config_path, 'r') as f:
        dataset_config = yaml.safe_load(f)
    return dataset_config


def load_model_config() -> dict:
    """
    Funkcja wczytuje plik 'model_config.yaml' i zwraca jego zawartośc jako słownik

    :return: Słownik z zawartością pliku 'model_config.yaml'
    """
    model_config_path: Path = CONFIG_DIR / 'model_config.yaml'
    with open(model_config_path, 'r') as f:
        model_config = yaml.safe_load(f)
    return model_config


def load_process_config() -> dict:
    """
    Funkcja wczytuje plik 'process_config.yaml' i zwraca jego zawartośc jako słownik

    :return: Słownik z zawartością pliku 'model_config.yaml'
    """
    process_config_path: Path = CONFIG_DIR / 'process_config.yaml'
    with open(process_config_path, 'r') as f:
        process_config = yaml.safe_load(f)
    return process_config


def get_all_file_types() -> list[str]:
    """
    Funkcja sprawdza modalności wszystkich plików w folderze 'raw'

    :return: Lista ze wszystkimi modalnościami
    """
    config = load_dataset_config()
    data_path: str = config['data']['raw']['raw_dir']

    file_types: list[str] = []

    for root, dirs, files in os.walk(data_path):
        for file in files:
            if file.lower().endswith(('.nii.gz', '.nii')):
                filename_lower = file.lower()
                ending = filename_lower.split('-')[-1]
                file_type = ending.split('.')[0]
                if file_type not in file_types:
                    file_types.append(file_type)
    return file_types


def load_image_to_numpy(dir_path: str) -> dict[str, np.ndarray]:
    """
    Funkcja otwiera wszystkie zdjęcia z podanego folderu (pacjent)
    :param dir_path: Kompletna ścieżka do folderu
    :return: dict: {'t1': ..., 't1ce': ..., 't2': ..., 'flair': ..., 'seg': ...} jako tablica numpy
    """

    keys: list['str'] = get_all_file_types()
    mapping: dict[str, np.ndarray] = {}

    for file in os.listdir(dir_path):
        file_lower = file.lower()
        ending = file_lower.split('-')[-1]
        file_type = ending.split('.')[0]

        if file_type not in keys:
            print("ERROR: File type not supported")
            continue

        mapping[file_type] = sitk.GetArrayFromImage(sitk.ReadImage(os.path.join(dir_path, file)))

    return mapping
