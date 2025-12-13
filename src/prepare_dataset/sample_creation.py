import os
import shutil
import random

from pathlib import Path


def create_samples(split_path: str, number_of_samples: int, sample_path: str) -> None:
    """


    :return: None
    """
    os.makedirs(sample_path, exist_ok=True)
    all_dirs: list[str] = [d for d in os.listdir(split_path) if Path(os.path.join(split_path, d)).is_dir()]
    dirs_to_copy: list[str] = random.sample(all_dirs, number_of_samples)

    for folder in dirs_to_copy:
        src: Path = Path(os.path.join(split_path, folder))
        dst: Path = Path(os.path.join(sample_path, folder))

        if dst.exists():
            print(f"Warning: destination already exists, skipping: {dst}")
            continue

        try:
            shutil.copytree(src, dst)
        except Exception as e:
            raise RuntimeError(f"[ERROR] Failed to copy '{src}' to '{dst}'.\n{e}")

    print(f"Successfully copied {len(dirs_to_copy)} directories to {sample_path}")

