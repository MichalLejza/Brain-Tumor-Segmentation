import random
import shutil
from pathlib import Path


def create_samples(split_path: str, number_of_samples: int, sample_path: str) -> None:
    """
    Copy `number_of_samples` randomly chosen patient folders from a split into `sample_path`,
    to get a small dataset for quick experiments. Folders that already exist in the
    destination are skipped.

    :param split_path: Split directory with one subfolder per patient.
    :param number_of_samples: How many patient folders to copy.
    :param sample_path: Destination directory (created if missing).
    :raises RuntimeError: If copying a folder fails.
    """
    destination_root: Path = Path(sample_path)
    destination_root.mkdir(parents=True, exist_ok=True)
    patient_dirs: list[Path] = [path for path in Path(split_path).iterdir() if path.is_dir()]

    chosen_dirs: list[Path] = random.sample(patient_dirs, number_of_samples)
    for source in chosen_dirs:
        destination: Path = destination_root / source.name
        if destination.exists():
            print(f"Warning: destination already exists, skipping: {destination}")
            continue
        try:
            shutil.copytree(source, destination)
        except OSError as error:
            raise RuntimeError(f"Failed to copy '{source}' to '{destination}'.") from error

    print(f"Successfully copied {len(chosen_dirs)} directories to {sample_path}")
