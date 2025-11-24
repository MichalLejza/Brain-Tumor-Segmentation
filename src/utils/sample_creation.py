from pathlib import Path
from typing import List
import os
import shutil

from tqdm import tqdm

from .image_utils import load_dataset_config
from .process_data import process_patient


def create_samples():
    dataset_config = load_dataset_config()
    sample_raw: Path = Path(dataset_config['data']['sample']['raw_dir'])
    os.makedirs(sample_raw, exist_ok=True)

    raw_train_dir: Path = Path(dataset_config['data']['raw']['train_dir'])
    all_dirs = [d for d in os.listdir(raw_train_dir) if os.path.isdir(os.path.join(raw_train_dir, d))]
    all_dirs.sort()

    dirs_to_copy: List[str] = all_dirs[:15]
    print(dirs_to_copy)

    for dirs in dirs_to_copy:
        src_path = str(raw_train_dir / dirs)
        dst_path = str(sample_raw / dirs)
        shutil.copytree(src_path, dst_path)

    print(f"Copied {len(dirs_to_copy)} directories to {sample_raw}")


def process_samples():
    dataset_config = load_dataset_config()
    sample_raw: Path = Path(dataset_config['data']['sample']['raw_dir'])
    processed_dir: Path = Path(dataset_config['data']['sample']['processed_dir'])
    os.makedirs(processed_dir, exist_ok=True)

    for dirs in tqdm(os.listdir(sample_raw), total=len(os.listdir(sample_raw)), desc="Processing samples: "):
        src_path = sample_raw / dirs
        dst_path = processed_dir
        process_patient(src_path, dst_path)

    print(f"Processed {len(os.listdir(processed_dir))} directories and saved to {processed_dir}")




