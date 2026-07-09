import os
import shutil
import random

from pathlib import Path


def create_samples(split_path: str, number_of_samples: int, sample_path: str) -> None:
    """
    Create a smaller subset of a dataset split by copying randomly selected directories.

    The function assumes `split_path` contains many subdirectories (e.g., patients/cases).
    It randomly selects `number_of_samples` directory names and copies each chosen directory
    into `sample_path` using shutil.copytree.

    Notes:
      - Selection uses `random.sample` (no seed is set here).
      - If a destination directory already exists, it is skipped (a warning is printed).
      - Any copy failure raises a RuntimeError with additional context.

    :param split_path: Path to a split directory containing case subdirectories.
    :param number_of_samples: Number of directories to randomly select and copy.
    :param sample_path: Destination directory where sampled folders will be copied.
    :return: None
    """
    os.makedirs(sample_path, exist_ok=True)

    # Collect only subdirectories from the split directory
    all_dirs: list[str] = [
        d for d in os.listdir(split_path)
        if Path(os.path.join(split_path, d)).is_dir()
    ]

    # Randomly choose a subset of directory names
    dirs_to_copy: list[str] = random.sample(all_dirs, number_of_samples)

    for folder in dirs_to_copy:
        src: Path = Path(os.path.join(split_path, folder))
        dst: Path = Path(os.path.join(sample_path, folder))

        # Avoid copytree errors if destination exists
        if dst.exists():
            print(f"Warning: destination already exists, skipping: {dst}")
            continue

        try:
            shutil.copytree(src, dst)
        except Exception as e:
            raise RuntimeError(f"[ERROR] Failed to copy '{src}' to '{dst}'.\n{e}")

    print(f"Successfully copied {len(dirs_to_copy)} directories to {sample_path}")
