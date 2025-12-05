import os
import shutil
import numpy as np
import SimpleITK as sitk
from tqdm import tqdm


def filter_damaged_photos(raw_dir: str, threshold_p99: int=15000, dry_run: bool=True) -> None:
    suspicious_folders = set()
    results: list[dict] = []
    for split in os.listdir(raw_dir):
        split_path = os.path.join(raw_dir, split)
        for patient in tqdm(os.listdir(split_path), leave=False):
            patient_path = os.path.join(split_path, patient)
            for file in os.listdir(patient_path):
                if file.endswith(".nii.gz") or file.endswith(".nii"):
                    file_path = os.path.join(patient_path, file)
                    try:
                        img = sitk.ReadImage(file_path)
                        arr = sitk.GetArrayFromImage(img)
                        flat = arr.ravel()
                        p99 = float(np.percentile(flat, 99))
                        if p99> threshold_p99:
                            mn = float(np.min(flat))
                            mx = float(np.max(flat))
                            med = float(np.median(flat))
                            p95 = float(np.percentile(flat, 95))
                            info = {
                                "path": file_path,
                                "min": mn,
                                "max": mx,
                                "median": med,
                                "p95": p95,
                                "p99": p99
                            }
                            results.append(info)
                            suspicious_folders.add(patient_path)
                    except Exception as e:
                        print(f"[ERROR] Cannot open {file_path}: {e}")
    print("\n============================================")
    print(f"  FOUND {len(suspicious_folders)} SUSPICIOUS FOLDERS")
    print("============================================\n")
    for folder in suspicious_folders:
        print(f"Folder to remove: {folder}")
    for result in results:
        print(result["path"])
        print(f"    min={result['min']:.3f}, max={result['max']:.3f}, median={result['median']:.3f}, p95={result['p95']:.3f}, p99={result['p99']:.3f}")
        print()

    if not dry_run:
        for folder in suspicious_folders:
            try:
                shutil.rmtree(folder)
                print("Removed folder: ", folder)
            except Exception as e:
                print(f"[ERROR] Cannot remove folder {folder}: {e}")
