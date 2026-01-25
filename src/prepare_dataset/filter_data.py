import os
from pathlib import Path

import numpy as np


def filter_all_black_photos(patient_dir: Path) -> int:
    """
    Remove fully-black slice/mask pairs from a single patient's processed directory.

    A "black" slice is defined as a slice array where all values are zero
    (`np.count_nonzero(slice_arr) == 0`).

    Behavior:
      - If 0 or 1 black slices are found, nothing is removed and the function returns 0.
        (This preserves one black slice if it exists; the code removes only duplicates.)
      - If more than 1 black slice is found, all but the first black slice are removed,
        together with their corresponding mask files.

    File naming convention:
      - slice files: "slice_*.npy"
      - mask files:  "mask_*.npy"
      - mapping: mask filename is created by replacing "slice_" with "mask_"

    :param patient_dir: Directory containing per-slice NumPy files for one patient.
    :return: Number of (slice, mask) pairs removed.
    :raises FileNotFoundError: If the provided patient directory does not exist or is not a directory.
    """
    if not patient_dir.is_dir() or not patient_dir.exists():
        raise FileNotFoundError(f"Patient directory not found: {patient_dir}")

    # Collect all slice files for this patient in deterministic order
    slice_files: list[str] = sorted([f for f in os.listdir(patient_dir) if f.startswith("slice_")])
    black_slices: list[str] = []

    # Identify all-black slices
    for sf in slice_files:
        slice_arr: np.ndarray = np.load(patient_dir / sf)
        if np.count_nonzero(slice_arr) == 0:
            black_slices.append(sf)

    # Keep at most one black slice (remove the rest)
    if len(black_slices) <= 1:
        return 0

    remove: list[str] = black_slices[1:]

    for sf in remove:
        mf: str = sf.replace("slice_", "mask_")

        slice_path: Path = patient_dir / sf
        mask_path: Path = patient_dir / mf

        # Remove slice and its corresponding mask if they exist
        if slice_path.exists():
            os.remove(slice_path)
        if mask_path.exists():
            os.remove(mask_path)

    return len(remove)


def filter_photos_without_tumor_by_percentage(patient_dir: Path, thresholds: dict[tuple[int, int], float]) -> int:
    """
    Remove a portion of non-tumor slices based on the percentage of non-zero (brain) pixels.

    The function scans all slice/mask pairs and identifies slices where the mask contains
    no tumor labels (classes 1, 2, 3, 4). For those non-tumor slices, it computes:

        perc = (number_of_pixels_where_slice_arr > 0) / (total_pixels) * 100

    Then it assigns each slice to the first matching interval (low, high> from `thresholds`
    and removes a fraction of files in that interval determined by `keep_ratio`.

    Thresholds format:
        thresholds = {
            (low, high): keep_ratio,
            ...
        }

    Meaning:
      - For each interval, the function keeps `int(total * keep_ratio)` slices
        and removes the remainder (randomly chosen after shuffling).

    Notes:
      - The interval check is: low < perc <= high
      - Randomness comes from `np.random.shuffle` (no seed is set here).
      - Both slice and mask files are removed for selected slices.

    :param patient_dir: Directory containing per-slice NumPy files for one patient.
    :param thresholds: Mapping from (low, high) percentage intervals to keep ratios in [0, 1].
    :return: Number of (slice, mask) pairs removed.
    """
    slice_files: list[str] = sorted([f for f in os.listdir(patient_dir) if f.startswith("slice_")])

    # Prepare bins for each interval so we can apply keep/remove per group
    bins: dict[tuple[int, int], list[str]] = {interval: [] for interval in thresholds.keys()}

    for sf in slice_files:
        mf: str = sf.replace("slice_", "mask_")

        slice_arr: np.ndarray = np.load(patient_dir / sf)
        mask_arr: np.ndarray = np.load(patient_dir / mf)

        # Skip slices that contain any tumor class
        uniques: np.ndarray = np.unique(mask_arr)
        has_tumor: bool = any(cls in uniques for cls in {1, 2, 3, 4})
        if has_tumor:
            continue

        # Compute percentage of non-zero pixels (proxy for how much brain is visible)
        brain_pixels: int = int(np.count_nonzero(slice_arr > 0))
        total_pixels: int = int(slice_arr.size)
        perc: float = (brain_pixels / total_pixels) * 100

        # Assign slice to the first matching interval
        for (low, high), keep_ratio in thresholds.items():
            if low < perc <= high:
                bins[(low, high)].append(sf)
                break

    files_removed: int = 0

    # For each interval, keep a subset and remove the rest
    for interval, files in bins.items():
        keep_ratio: float = thresholds[interval]
        total: int = len(files)

        if total == 0:
            continue

        keep_count: int = int(total * keep_ratio)

        # Shuffle in-place to randomize which files get removed
        np.random.shuffle(files)
        to_remove: list[str] = files[keep_count:]

        for sf in to_remove:
            mf = sf.replace("slice_", "mask_")

            slice_path: Path = patient_dir / sf
            mask_path: Path = patient_dir / mf

            files_removed += 1

            if slice_path.exists():
                os.remove(slice_path)
            if mask_path.exists():
                os.remove(mask_path)

    return files_removed


def filter_data_black(split_path: Path) -> None:
    """
    Apply `filter_all_black_photos` to every patient directory inside a split.

    :param split_path: Path to a split directory containing patient subdirectories.
    :return: None
    """
    black_removed: int = 0

    for patient_dir in split_path.iterdir():
        if patient_dir.is_dir():
            files_removed: int = filter_all_black_photos(patient_dir)
            black_removed += files_removed

    print(f"Removed {black_removed} black photos")


def filter_no_tumor_photos(split_path: Path, thresholds: dict[tuple[int, int], float]) -> None:
    """
    Apply `filter_photos_without_tumor_by_percentage` to every patient directory inside a split.

    :param split_path: Path to a split directory containing patient subdirectories.
    :param thresholds: Mapping from (low, high) percentage intervals to keep ratios in [0, 1].
    :return: None
    """
    photos_removed: int = 0

    for patient_dir in split_path.iterdir():
        if patient_dir.is_dir():
            files_removed: int = filter_photos_without_tumor_by_percentage(patient_dir, thresholds)
            photos_removed += files_removed

    print(f"Removed {photos_removed} tumor photos")
