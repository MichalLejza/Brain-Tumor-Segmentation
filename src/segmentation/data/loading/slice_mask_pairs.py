from pathlib import Path

import numpy as np


def list_slice_files(patient_dir: Path) -> list[Path]:
    """Sorted slice_XXX.npy files of one patient."""
    return sorted(patient_dir.glob("slice_*.npy"))


def get_mask_path(slice_path: Path) -> Path:
    """Path of the mask belonging to a slice (slice_012.npy -> mask_012.npy); the file may not exist."""
    return slice_path.with_name(slice_path.name.replace("slice_", "mask_", 1))


def load_slice_pair(patient_path: Path, slice_number: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Load slice_XXX.npy and mask_XXX.npy of one patient.

    :raises FileNotFoundError: If either file is missing.
    """
    slice_path: Path = patient_path / f"slice_{slice_number:03d}.npy"
    mask_path: Path = patient_path / f"mask_{slice_number:03d}.npy"
    if not slice_path.exists() or not mask_path.exists():
        raise FileNotFoundError(f'Slice "{slice_path}" or its mask does not exist')
    return np.load(slice_path), np.load(mask_path)


def load_patient_slices(patient_dir: Path) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Load all (slice, mask) pairs of a patient directory in slice order.

    Masks are matched to slices by their index (slice_012.npy <-> mask_012.npy), so a
    removed slice cannot shift the pairing. Slices without a mask are skipped.

    :param patient_dir: Directory with slice_XXX.npy / mask_XXX.npy files.
    :return: List of (image (C, H, W), mask (1, H, W)) arrays.
    """
    return [
        (np.load(slice_path), np.load(get_mask_path(slice_path)))
        for slice_path in list_slice_files(patient_dir) if get_mask_path(slice_path).exists()
    ]
