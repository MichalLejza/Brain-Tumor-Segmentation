import os
from pathlib import Path

import numpy as np


def filter_all_black_photos(patient_dir: Path):
    if not patient_dir.is_dir() or not patient_dir.exists():
        raise FileNotFoundError(f"Patient directory not found: {patient_dir}")

    slice_files = sorted([f for f in os.listdir(patient_dir) if f.startswith("slice_")])
    black_slices = []

    for sf in slice_files:
        slice_arr = np.load(patient_dir / sf)

        if np.count_nonzero(slice_arr) == 0:
            black_slices.append(sf)

    if len(black_slices) <= 1:
        return 0

    remove = black_slices[1:]

    for sf in remove:
        mf = sf.replace("slice_", "mask_")

        slice_path = patient_dir / sf
        mask_path = patient_dir / mf

        if slice_path.exists():
            os.remove(slice_path)
        if mask_path.exists():
            os.remove(mask_path)

    return len(remove)


def filter_photos_without_tumor_by_percentage(patient_dir: Path, thresholds: dict[tuple[int, int], float]):
    slice_files = sorted([f for f in os.listdir(patient_dir) if f.startswith("slice_")])

    bins = {interval: [] for interval in thresholds.keys()}

    for sf in slice_files:
        mf = sf.replace("slice_", "mask_")

        slice_arr = np.load(patient_dir / sf)
        mask_arr = np.load(patient_dir / mf)

        uniques = np.unique(mask_arr)
        has_tumor = any(cls in uniques for cls in {1, 2, 3, 4})

        if has_tumor:
            continue

        brain_pixels = np.count_nonzero(slice_arr > 0)
        total_pixels = slice_arr.size
        perc = (brain_pixels / total_pixels) * 100

        for (low, high), keep_ratio in thresholds.items():
            if low < perc <= high:
                bins[(low, high)].append(sf)
                break

    files_removed: int = 0

    for interval, files in bins.items():
        keep_ratio = thresholds[interval]
        total = len(files)

        if total == 0:
            continue

        keep_count = int(total * keep_ratio)

        np.random.shuffle(files)
        to_remove = files[keep_count:]

        # Usuwanie
        for sf in to_remove:
            mf = sf.replace("slice_", "mask_")

            slice_path = patient_dir / sf
            mask_path = patient_dir / mf

            files_removed += 1

            if slice_path.exists():
                os.remove(slice_path)
            if mask_path.exists():
                os.remove(mask_path)

    return files_removed


def filter_data_black(split_path: Path):
    black_removed: int = 0
    for patient_dir in split_path.iterdir():
        if patient_dir.is_dir():
            files_removed = filter_all_black_photos(patient_dir)
            black_removed += files_removed

    print(f"Removed {black_removed} black photos")


def filter_no_tumor_photos(split_path: Path, thresholds: dict[tuple[int, int], float]):
    photos_removed: int = 0
    for patient_dir in split_path.iterdir():
        if patient_dir.is_dir():
            files_removed = filter_photos_without_tumor_by_percentage(patient_dir, thresholds)
            photos_removed += files_removed
    print(f"Removed {photos_removed} tumor photos")

