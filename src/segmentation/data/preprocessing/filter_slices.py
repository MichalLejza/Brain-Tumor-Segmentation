from collections.abc import Callable
from pathlib import Path

import numpy as np


def list_slice_files(patient_dir: Path) -> list[str]:
    """Sorted names of the slice_*.npy files of one patient."""
    return sorted(path.name for path in patient_dir.iterdir() if path.name.startswith("slice_"))


def remove_slice_pair(patient_dir: Path, slice_name: str) -> None:
    """Delete a slice file and its matching mask file (slice_012.npy -> mask_012.npy), if present."""
    (patient_dir / slice_name).unlink(missing_ok=True)
    (patient_dir / slice_name.replace("slice_", "mask_")).unlink(missing_ok=True)


def filter_all_black_photos(patient_dir: Path) -> int:
    """
    Remove all but the first completely black (all-zero) slice of one patient, together
    with their masks. Volumes have many empty slices at both ends; one is enough.

    :param patient_dir: Processed folder of one patient.
    :return: Number of slice/mask pairs removed.
    :raises FileNotFoundError: If `patient_dir` is not an existing directory.
    """
    if not patient_dir.is_dir():
        raise FileNotFoundError(f"Patient directory not found: {patient_dir}")

    black_slices: list[str] = [
        slice_name for slice_name in list_slice_files(patient_dir)
        if np.count_nonzero(np.load(patient_dir / slice_name)) == 0
    ]
    extra_black_slices: list[str] = black_slices[1:]
    for slice_name in extra_black_slices:
        remove_slice_pair(patient_dir, slice_name)
    return len(extra_black_slices)


def filter_photos_without_tumor_by_percentage(patient_dir: Path, thresholds: dict[tuple[int, int], float]) -> int:
    """
    Thin out tumor-free slices of one patient, grouped by how much of the slice is brain.

    Each tumor-free slice goes to the first interval (low, high] that contains its brain
    percentage (share of non-zero pixels over all channels). Per interval, a random
    ``int(count * keep_ratio)`` slices are kept and the rest removed with their masks.
    Randomness comes from ``np.random`` (seed it for reproducible results).

    :param patient_dir: Processed folder of one patient.
    :param thresholds: {(low, high): keep_ratio in [0, 1]}.
    :return: Number of slice/mask pairs removed.
    """
    slices_by_interval: dict[tuple[int, int], list[str]] = {interval: [] for interval in thresholds}
    for slice_name in list_slice_files(patient_dir):
        mask: np.ndarray = np.load(patient_dir / slice_name.replace("slice_", "mask_"))
        if np.isin(mask, [1, 2, 3, 4]).any():
            continue
        image: np.ndarray = np.load(patient_dir / slice_name)
        brain_percent: float = np.count_nonzero(image > 0) / image.size * 100
        for low, high in thresholds:
            if low < brain_percent <= high:
                slices_by_interval[(low, high)].append(slice_name)
                break

    removed_count: int = 0
    for interval, slice_names in slices_by_interval.items():
        np.random.shuffle(slice_names)
        for slice_name in slice_names[int(len(slice_names) * thresholds[interval]):]:
            remove_slice_pair(patient_dir, slice_name)
            removed_count += 1
    return removed_count


def apply_to_patients(split_path: Path, patient_filter: Callable[[Path], int]) -> int:
    """Run `patient_filter` on every patient folder of a split and sum the removed counts."""
    return sum(patient_filter(patient_dir) for patient_dir in split_path.iterdir() if patient_dir.is_dir())


def filter_data_black(split_path: Path) -> None:
    """Apply :func:`filter_all_black_photos` to every patient of a split."""
    removed_count: int = apply_to_patients(split_path, filter_all_black_photos)
    print(f"Removed {removed_count} black photos")


def filter_no_tumor_photos(split_path: Path, thresholds: dict[tuple[int, int], float]) -> None:
    """Apply :func:`filter_photos_without_tumor_by_percentage` to every patient of a split."""
    removed_count: int = apply_to_patients(
        split_path, lambda patient_dir: filter_photos_without_tumor_by_percentage(patient_dir, thresholds)
    )
    print(f"Removed {removed_count} tumor-free photos")
