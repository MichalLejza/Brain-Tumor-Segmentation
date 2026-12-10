import os
import shutil
from typing import Any

import numpy as np
import SimpleITK as sitk
from tqdm import tqdm


def volume_intensity_stats(volume_path: str) -> dict[str, Any]:
    """Min, max, median, 95th and 99th percentile of all voxels of one NIfTI volume."""
    voxels: np.ndarray = sitk.GetArrayFromImage(sitk.ReadImage(volume_path)).ravel()
    return {
        "path": volume_path,
        "min": float(np.min(voxels)),
        "max": float(np.max(voxels)),
        "median": float(np.median(voxels)),
        "p95": float(np.percentile(voxels, 95)),
        "p99": float(np.percentile(voxels, 99)),
    }


def find_suspicious_volumes(raw_dir: str, threshold_p99: float) -> list[dict[str, Any]]:
    """
    Scan raw_dir/<split>/<patient>/*.nii[.gz] for volumes whose 99th percentile intensity
    exceeds `threshold_p99`. Files that cannot be read are reported and skipped.

    :return: Stats (see :func:`volume_intensity_stats`) of every flagged volume, plus its "patient_path".
    """
    flagged: list[dict[str, Any]] = []
    for split in os.listdir(raw_dir):
        split_path: str = os.path.join(raw_dir, split)
        for patient in tqdm(os.listdir(split_path), leave=False):
            patient_path: str = os.path.join(split_path, patient)
            for file_name in os.listdir(patient_path):
                if not file_name.endswith((".nii.gz", ".nii")):
                    continue
                volume_path: str = os.path.join(patient_path, file_name)
                try:
                    stats: dict[str, Any] = volume_intensity_stats(volume_path)
                except Exception as error:
                    # A broken file should not stop the scan of the whole dataset.
                    print(f"[ERROR] Cannot open {volume_path}: {error}")
                    continue
                if stats["p99"] > threshold_p99:
                    flagged.append({**stats, "patient_path": patient_path})
    return flagged


def filter_damaged_photos(raw_dir: str, threshold_p99: int = 15000, dry_run: bool = True) -> None:
    """
    Report, and unless `dry_run` delete, patient folders containing a volume with abnormally
    high intensities (99th percentile above `threshold_p99`), which indicates a damaged scan.

    :param raw_dir: Root with raw_dir/<split>/<patient>/*.nii.gz.
    :param threshold_p99: 99th percentile intensity above which a volume is flagged.
    :param dry_run: Only print the report when True; remove the folders when False.
    """
    flagged: list[dict[str, Any]] = find_suspicious_volumes(raw_dir, threshold_p99)
    suspicious_folders: set[str] = {stats["patient_path"] for stats in flagged}

    print(f"\n============================================\n"
          f"  FOUND {len(suspicious_folders)} SUSPICIOUS FOLDERS\n"
          f"============================================\n")
    for folder in suspicious_folders:
        print(f"Folder to remove: {folder}")
    for stats in flagged:
        print(f"{stats['path']}\n    min={stats['min']:.3f}, max={stats['max']:.3f}, "
              f"median={stats['median']:.3f}, p95={stats['p95']:.3f}, p99={stats['p99']:.3f}\n")

    if dry_run:
        return
    for folder in suspicious_folders:
        try:
            shutil.rmtree(folder)
            print("Removed folder: ", folder)
        except OSError as error:
            print(f"[ERROR] Cannot remove folder {folder}: {error}")
