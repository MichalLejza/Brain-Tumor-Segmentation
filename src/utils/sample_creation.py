import os
import shutil

from pathlib import Path
from tqdm import tqdm

from src.utils.image_utils import load_dataset_config
from src.utils.process_data import process_patient


def create_samples() -> None:
    """

    """
    dataset_config: dict = load_dataset_config()

    try:
        sample_raw: Path = Path(dataset_config["data"]["sample"]["raw_dir"])
        raw_train_dir: Path = Path(dataset_config["data"]["raw"]["train_dir"])
    except KeyError as e:
        raise KeyError(f"[ERROR] Missing config key {e}. Expected structure:\ndata.raw.train_dir and data.sample.raw_dir")

    if not raw_train_dir.exists():
        raise FileNotFoundError(f"[ERROR] Training directory does not exist: {raw_train_dir}")

    if not raw_train_dir.is_dir():
        raise NotADirectoryError(f"[ERROR] Expected directory but got file: {raw_train_dir}")

    try:
        os.makedirs(sample_raw, exist_ok=True)
    except Exception as e:
        raise RuntimeError(f"[ERROR] Cannot create sample directory '{sample_raw}'.\n{e}")

    all_dirs: list[str] = [d for d in os.listdir(raw_train_dir) if (raw_train_dir / d).is_dir()]

    if not all_dirs:
        raise ValueError(f"[ERROR] No patient directories found in training split: {raw_train_dir}")

    all_dirs.sort()

    dirs_to_copy: list[str] = all_dirs[:15]

    print(f"Selected directories for sample dataset: {dirs_to_copy}")

    for folder in dirs_to_copy:
        src: Path = raw_train_dir / folder
        dst: Path = sample_raw / folder

        if dst.exists():
            print(f"Warning: destination already exists, skipping: {dst}")
            continue

        try:
            shutil.copytree(src, dst)
        except Exception as e:
            raise RuntimeError(f"[ERROR] Failed to copy '{src}' to '{dst}'.\n{e}")

    print(f"Successfully copied {len(dirs_to_copy)} directories to {sample_raw}")


def process_samples() -> None:
    """

    """
    dataset_config = load_dataset_config()

    try:
        sample_raw: Path = Path(dataset_config["data"]["sample"]["raw_dir"])
        processed_dir: Path = Path(dataset_config["data"]["sample"]["processed_dir"])
    except KeyError as e:
        raise KeyError(f"[ERROR] Missing key {e} in dataset_config.yaml. Expected keys:\ndata.sample.raw_dir and data.sample.processed_dir"
        )

    if not sample_raw.exists():
        raise FileNotFoundError(f"[ERROR] Sample raw directory does not exist: {sample_raw}")

    if not sample_raw.is_dir():
        raise NotADirectoryError(f"[ERROR] Expected directory but got file: {sample_raw}")

    try:
        os.makedirs(processed_dir, exist_ok=True)
    except Exception as e:
        raise RuntimeError(f"[ERROR] Cannot create processed sample directory '{processed_dir}'.\n{e}")

    patient_dirs: list[Path] = [d for d in sample_raw.iterdir() if d.is_dir()]

    if not patient_dirs:
        raise ValueError(f"[ERROR] No patient directories found in sample dataset: {sample_raw}")

    for patient_path in tqdm(patient_dirs, total=len(patient_dirs), desc="Processing samples"):
        try:
            process_patient(patient_path, processed_dir)
        except Exception as e:
            raise RuntimeError(f"[ERROR] Failed to process sample patient '{patient_path.name}'.\n{e}")

    print(f"Processed {len(patient_dirs)} sample patients and saved to {processed_dir}")
