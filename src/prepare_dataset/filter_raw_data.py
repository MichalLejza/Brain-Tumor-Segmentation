import os
import shutil
import numpy as np
import SimpleITK as sitk
from tqdm import tqdm


def filter_damaged_photos(raw_dir: str, threshold_p99: int = 15000, dry_run: bool = True) -> None:
    """
    Identify (and optionally remove) patient folders that contain suspicious NIfTI volumes.

    A folder is considered "suspicious" if at least one `.nii` / `.nii.gz` file inside it has
    an unusually high 99th percentile intensity value (p99) above `threshold_p99`.

    For each suspicious file, the function collects basic statistics:
      - min, max, median, p95, p99

    At the end:
      - It prints a list of suspicious folders to remove.
      - It prints per-file stats for all detected suspicious files.
      - If `dry_run` is False, it removes suspicious folders using shutil.rmtree.

    Notes:
      - The function assumes a directory layout like:
            raw_dir/
              train/
                patient_001/
                  *.nii.gz
              val/
              test/
      - No validation of split directories is performed to preserve the original behavior.
      - The name "photos" is kept as-is (the code operates on volumetric medical images).

    :param raw_dir: Root directory containing split subdirectories with patient folders.
    :param threshold_p99: Threshold for the 99th percentile intensity above which a file is flagged.
    :param dry_run: If True, only report suspicious folders. If False, delete them.
    :return: None
    """
    suspicious_folders: set[str] = set()
    results: list[dict] = []

    # Iterate over splits and patient folders
    for split in os.listdir(raw_dir):
        split_path: str = os.path.join(raw_dir, split)

        for patient in tqdm(os.listdir(split_path), leave=False):
            patient_path: str = os.path.join(split_path, patient)

            # Scan all NIfTI files within a patient directory
            for file in os.listdir(patient_path):
                if file.endswith(".nii.gz") or file.endswith(".nii"):
                    file_path: str = os.path.join(patient_path, file)

                    try:
                        # Load image volume and compute statistics over all voxels
                        img = sitk.ReadImage(file_path)
                        arr: np.ndarray = sitk.GetArrayFromImage(img)

                        flat: np.ndarray = arr.ravel()
                        p99: float = float(np.percentile(flat, 99))

                        # Flag the file/folder if p99 exceeds the threshold
                        if p99 > threshold_p99:
                            mn: float = float(np.min(flat))
                            mx: float = float(np.max(flat))
                            med: float = float(np.median(flat))
                            p95: float = float(np.percentile(flat, 95))

                            info: dict = {
                                "path": file_path,
                                "min": mn,
                                "max": mx,
                                "median": med,
                                "p95": p95,
                                "p99": p99,
                            }
                            results.append(info)
                            suspicious_folders.add(patient_path)

                    except Exception as e:
                        # Keep behavior: print error and continue scanning
                        print(f"[ERROR] Cannot open {file_path}: {e}")

    # Report suspicious folders and per-file details
    print("\n============================================")
    print(f"  FOUND {len(suspicious_folders)} SUSPICIOUS FOLDERS")
    print("============================================\n")

    for folder in suspicious_folders:
        print(f"Folder to remove: {folder}")

    for result in results:
        print(result["path"])
        print(
            f"    min={result['min']:.3f}, max={result['max']:.3f}, median={result['median']:.3f}, "
            f"p95={result['p95']:.3f}, p99={result['p99']:.3f}"
        )
        print()

    # Optionally delete suspicious folders
    if not dry_run:
        for folder in suspicious_folders:
            try:
                shutil.rmtree(folder)
                print("Removed folder: ", folder)
            except Exception as e:
                print(f"[ERROR] Cannot remove folder {folder}: {e}")
